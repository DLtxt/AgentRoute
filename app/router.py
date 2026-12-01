"""The request path: exact repeat, then similar, then new.

    1. Exact repeat -- the same prompt from the same caller, ignoring case,
       spacing and end punctuation: return the cached answer. No embedding and
       no model call.
    2. Otherwise embed the prompt and find the most similar prompt this caller
       asked before. At or above the medium cutoff the cheap model answers,
       shown that prompt and its answer, and may reuse the answer as it
       stands (app.reuse).
    3. Anything less similar -- or too long to embed faithfully -- goes to the
       main model.
    4. Whichever model writes an answer also labels how long it stays correct
       (app.freshness). The label line is removed before the answer is
       returned. Lasting and dated answers are cached, with their vector, for
       as long as the label allows; live and personal answers, and answers
       with no label, are not cached at all.

Capabilities decide who answers, not whether the request is answered. If the
cheap model is not allowed a capability the caller asked for, the main model
answers instead, and only a request no model may serve is refused. A cached
answer -- an exact repeat or a reuse -- is checked against the model that
wrote it: that model's limits are what the answer was produced under.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

import numpy as np
from redis.exceptions import RedisError

from app.cache import Neighbour, SemanticCache
from app.embedding import Embedder
from app.freshness import Freshness, describe_seconds, instruction, split_label
from app.guardrails import Guardrails
from app.models import QueryResponse
from app.reuse import build_request, is_reuse
from app.routing import Band, BandDecision, choose_band
from app.stats import Stats
from app.tiers.base import TierName, TierRefused, TierResponse, estimate_cost, estimate_tokens
from app.tiers.registry import TierRegistry

log = logging.getLogger("router")

# The main model's whole system prompt: answer as usual, then label it.
MAIN_SYSTEM = instruction()

# How much of the matched prompt goes in the log line.
_LOGGED_PROMPT_CHARS = 200


@dataclass(frozen=True)
class RouterConfig:
    cheap: TierName
    main: TierName
    medium_cutoff: float


@dataclass
class _Request:
    prompt: str
    capabilities: list[str]
    tenant: str
    request_id: str
    started: float
    calls: list[TierResponse] = field(default_factory=list)
    # The cached prompt this one was compared with. Logged, never returned.
    matched: str | None = None


class Router:
    def __init__(
        self,
        *,
        cache: SemanticCache,
        embedder: Embedder,
        tiers: TierRegistry,
        guardrails: Guardrails,
        stats: Stats,
        config: RouterConfig,
    ) -> None:
        self._cache = cache
        self._embedder = embedder
        self._tiers = tiers
        self._guardrails = guardrails
        self._stats = stats
        self.config = config

    async def answer(
        self, prompt: str, capabilities: list[str], *, tenant: str, request_id: str
    ) -> QueryResponse:
        req = _Request(prompt, capabilities, tenant, request_id, time.perf_counter())

        hit = await self._cache.exact(prompt, tenant=tenant)
        if hit is not None:
            if self._guardrails.allows(hit.tier, capabilities):
                reason = (
                    f"asked before word for word; cached {hit.freshness.value} answer "
                    f"from {hit.tier.value}"
                )
                return self._respond(
                    req,
                    Band.HIGH,
                    hit.answer,
                    hit.tier,
                    reason,
                    cached=True,
                    reused=False,
                    freshness=hit.freshness,
                )
            # The model that wrote the cached answer lacks a capability this
            # caller asked for. Answer afresh rather than refuse.
            log.info(
                "query.exact_repeat_not_authorized",
                extra={"request_id": request_id, "cached_tier": hit.tier.value},
            )

        vector, tokens = await asyncio.to_thread(self._embed, prompt)
        neighbour: Neighbour | None = None
        if vector is None:
            self._stats.record_too_long()
            decision = BandDecision(
                Band.LOW,
                f"too long to compare: {tokens} tokens, and the embedding model reads "
                f"{self._embedder.max_tokens}",
            )
        else:
            neighbour = await self._cache.nearest(vector, tenant=tenant)
            if neighbour is not None:
                req.matched = neighbour.entry.prompt
            decision = choose_band(
                neighbour.similarity if neighbour else None,
                prompt,
                neighbour.entry.prompt if neighbour else None,
                self.config.medium_cutoff,
            )

        if decision.band is Band.MEDIUM and neighbour is not None:
            cheap = self.config.cheap
            if self._guardrails.allows(cheap, capabilities):
                return await self._medium(req, decision, neighbour, vector)
            self._stats.record_escalation("capability")
            return await self._main(
                req,
                decision,
                f"{decision.reason}; {cheap.value} lacks a requested capability",
                vector,
            )
        return await self._main(req, decision, decision.reason, vector)

    # --- bands -----------------------------------------------------------

    async def _medium(
        self,
        req: _Request,
        decision: BandDecision,
        neighbour: Neighbour,
        vector: np.ndarray | None,
    ) -> QueryResponse:
        cheap = self.config.cheap
        cached = neighbour.entry
        if decision.guard is not None:
            self._stats.record_reuse_withheld(decision.guard)
        # Reusing serves an answer another model wrote, so that model must be
        # allowed what this caller asked for -- the same rule as an exact repeat.
        offer = decision.guard is None and self._guardrails.allows(cached.tier, req.capabilities)
        request = build_request(
            req.prompt, cached.prompt, cached.answer, offer_reuse=offer, guard=decision.guard
        )
        try:
            result = await self._tiers.get(cheap).complete(
                request.prompt,
                system=request.system,
                reuse_word=request.reuse_word,
                label_freshness=True,
            )
        except TierRefused as exc:
            self._stats.record_escalation("refusal")
            log.warning(
                "query.cheap_tier_refused", extra={"request_id": req.request_id, "error": str(exc)}
            )
            return await self._main(
                req, decision, f"{decision.reason}; {cheap.value} declined", vector
            )
        self._record_call(req, result)

        if is_reuse(result.text):
            if offer:
                self._stats.record_reuse_offer(reused=True)
                # Cache the rewording too, under its own text: if this exact
                # prompt comes back, it is an exact repeat and costs nothing.
                # It keeps the original's label and age, so it expires with
                # the original.
                await self._store(
                    req,
                    cached.answer,
                    cached.tier,
                    cached.freshness,
                    vector,
                    created_at=cached.created_at,
                )
                return self._respond(
                    req,
                    Band.MEDIUM,
                    cached.answer,
                    cached.tier,
                    f"{decision.reason}; {cheap.value} judged the cached answer to fit",
                    cached=True,
                    reused=True,
                    similarity=decision.similarity,
                    freshness=cached.freshness,
                )
            # The reuse word, when reuse was not on offer: there is no answer
            # to return, so the main model writes one.
            self._stats.record_escalation("unoffered_reuse")
            return await self._main(
                req, decision, f"{decision.reason}; {cheap.value} gave no answer", vector
            )

        if offer:
            self._stats.record_reuse_offer(reused=False)
        return await self._fresh(
            req, decision, f"{decision.reason}; {cheap.value} wrote a new answer", result, vector
        )

    async def _main(
        self, req: _Request, decision: BandDecision, reason: str, vector: np.ndarray | None
    ) -> QueryResponse:
        main = self.config.main
        # The one place a request is refused: no cheaper model was allowed to
        # take it, and neither is this one.
        self._guardrails.enforce(main, req.capabilities, request_id=req.request_id)
        result = await self._tiers.get(main).complete(
            req.prompt, system=MAIN_SYSTEM, label_freshness=True
        )
        self._record_call(req, result)
        return await self._fresh(req, decision, reason, result, vector)

    async def _fresh(
        self,
        req: _Request,
        decision: BandDecision,
        reason: str,
        result: TierResponse,
        vector: np.ndarray | None,
    ) -> QueryResponse:
        """A model wrote this answer: strip its label, and cache it if the label allows."""
        answer, freshness = split_label(result.text)
        self._stats.record_label(freshness)
        if result.truncated:
            # Cut off by max_tokens: incomplete, and the label never arrived.
            reason += "; cut off at max_tokens: not cached"
        elif not answer:
            reason += "; empty answer: not cached"
        elif freshness is None:
            reason += "; no freshness label: not cached"
        else:
            ttl = await self._store(req, answer, result.tier, freshness, vector)
            kept = f"cached for {describe_seconds(ttl)}" if ttl else "not cached"
            reason += f"; labelled {freshness.value}: {kept}"
        return self._respond(
            req,
            decision.band,
            answer,
            result.tier,
            reason,
            cached=False,
            reused=False,
            similarity=decision.similarity,
            freshness=freshness,
        )

    # --- helpers ---------------------------------------------------------

    async def _store(
        self,
        req: _Request,
        answer: str,
        tier: TierName,
        freshness: Freshness,
        vector: np.ndarray | None,
        *,
        created_at: float | None = None,
    ) -> int | None:
        """Cache an answer. Returns its lifetime in seconds, or None if not stored.

        Best effort: the answer exists either way, and failing to cache it must
        not fail the request. At its memory cap with nothing left to evict,
        Redis refuses writes, and that lands here.
        """
        try:
            ttl = await self._cache.put(
                req.prompt,
                answer,
                tier,
                tenant=req.tenant,
                vector=vector,
                freshness=freshness,
                created_at=created_at,
            )
        except RedisError as exc:
            self._stats.record_cache_write_error()
            log.warning(
                "cache.write_failed", extra={"request_id": req.request_id, "error": str(exc)}
            )
            return None
        if ttl:
            self._stats.record_stored()
        return ttl

    def _embed(self, prompt: str) -> tuple[np.ndarray | None, int]:
        """The prompt's vector, or None when it is longer than the model reads.

        Runs in a worker thread: embedding is CPU work, and on the event loop
        it would stall every other request on this replica for its duration.
        """
        tokens = self._embedder.token_count(prompt)
        if tokens > self._embedder.max_tokens:
            return None, tokens
        return self._embedder.embed([prompt])[0], tokens

    def _record_call(self, req: _Request, result: TierResponse) -> None:
        req.calls.append(result)
        self._stats.record_call(result)

    def _respond(
        self,
        req: _Request,
        band: Band,
        text: str,
        tier: TierName,
        reason: str,
        *,
        cached: bool,
        reused: bool,
        freshness: Freshness | None,
        similarity: float | None = None,
    ) -> QueryResponse:
        cost = sum(c.cost_usd for c in req.calls)
        last = req.calls[-1] if req.calls else None
        if last is not None and last.tier is self.config.main and not cached:
            main_model_cost = last.cost_usd
        else:
            # As the main model would have been asked: with its system prompt.
            main_model_cost = estimate_cost(
                self.config.main, estimate_tokens(MAIN_SYSTEM + req.prompt), estimate_tokens(text)
            )
        self._stats.record_request(
            band, from_cache=cached, actual_usd=cost, main_model_usd=main_model_cost
        )
        latency_ms = round((time.perf_counter() - req.started) * 1000, 2)
        response = QueryResponse(
            request_id=req.request_id,
            response=text,
            band=band,
            tier=tier,
            called_tier=last.tier if last else None,
            cached=cached,
            reused=reused,
            similarity=round(similarity, 4) if similarity is not None else None,
            freshness=freshness,
            reason=reason,
            latency_ms=latency_ms,
            input_tokens=sum(c.input_tokens for c in req.calls),
            output_tokens=sum(c.output_tokens for c in req.calls),
            cost_usd=round(cost, 6),
            main_model_cost_usd=round(main_model_cost, 6),
            mocked=self._tiers.mocked,
        )
        log.info(
            "query.answered",
            extra={
                "request_id": req.request_id,
                "identity": req.tenant,
                "band": band.value,
                "similarity": response.similarity,
                "matched": req.matched[:_LOGGED_PROMPT_CHARS] if req.matched else None,
                "tier": tier.value,
                "called": [c.tier.value for c in req.calls],
                "served_by": [c.model for c in req.calls],
                "cached": cached,
                "reused": reused,
                "freshness": freshness.value if freshness else None,
                "reason": reason,
                "latency_ms": latency_ms,
                "cost_usd": response.cost_usd,
                "mocked": any(c.mocked for c in req.calls),
            },
        )
        return response
