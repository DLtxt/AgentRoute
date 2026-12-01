"""The request path, end to end, with no Redis and no embedding model.

An in-memory cache stands in for Redis -- the Redis implementation has its own
tests in test_cache.py -- and a fake embedder places prompts at exactly the
similarity a test needs, so every band and every way out of the medium band
can be reached on purpose. Scripted models reply exactly as told, freshness
label and all.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pytest
from redis.exceptions import ResponseError

from app.cache import CachedAnswer, Neighbour, prompt_digest
from app.freshness import Freshness
from app.guardrails import CapabilityDenied, Guardrails, Manifest, load_manifests
from app.reuse import REUSE_WORD
from app.router import MAIN_SYSTEM, Router, RouterConfig
from app.routing import Band
from app.stats import Stats
from app.tiers.base import Tier, TierName, TierRefused, TierResponse, estimate_cost
from app.tiers.registry import TierRegistry

CUTOFF = 0.81
TTLS = {Freshness.LASTING: 30 * 86_400, Freshness.DATED: 86_400}


def labelled(text: str, label: str = "lasting") -> str:
    """A reply the way a model is asked to write one."""
    return f"{text}\n\nfreshness: {label}"


class FakeEmbedder:
    """Unrelated prompts are orthogonal; place() puts one at a chosen similarity."""

    model_id = "fake"
    dim = 64
    max_tokens = 40

    def __init__(self) -> None:
        self.vectors: dict[str, np.ndarray] = {}
        self._axes = 0
        self.embedded: list[str] = []

    def _fresh_axis(self) -> np.ndarray:
        axis = np.zeros(self.dim, dtype=np.float32)
        axis[self._axes] = 1.0
        self._axes += 1
        return axis

    def place(self, text: str, like: str, similarity: float) -> None:
        base = self._vector(like)
        self.vectors[text] = similarity * base + np.sqrt(1 - similarity**2) * self._fresh_axis()

    def _vector(self, text: str) -> np.ndarray:
        if text not in self.vectors:
            self.vectors[text] = self._fresh_axis()
        return self.vectors[text]

    def embed(self, texts):
        self.embedded.extend(texts)
        return np.stack([self._vector(t) for t in texts])

    def token_count(self, text: str) -> int:
        return len(text.split())


@dataclass
class Stored:
    entry: CachedAnswer
    vector: np.ndarray | None
    ttl: int


class MemoryCache:
    """The SemanticCache protocol over a dict, searched exhaustively."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], Stored] = {}
        self.fail_writes = False

    def get(self, prompt: str, tenant: str = "alice") -> Stored | None:
        return self.entries.get((tenant, prompt_digest(prompt)))

    def seed(self, prompt, answer, tier, freshness=Freshness.LASTING, vector=None, tenant="alice"):
        entry = CachedAnswer(prompt, answer, tier, time.time(), freshness)
        self.entries[(tenant, prompt_digest(prompt))] = Stored(entry, vector, TTLS[freshness])

    async def ensure_index(self) -> None:
        pass

    async def exact(self, prompt: str, *, tenant: str) -> CachedAnswer | None:
        found = self.get(prompt, tenant)
        return found.entry if found else None

    async def nearest(self, vector: np.ndarray, *, tenant: str) -> Neighbour | None:
        best: Neighbour | None = None
        for (owner, _), stored in self.entries.items():
            if owner != tenant or stored.vector is None:
                continue
            score = float(np.dot(stored.vector, vector))
            if best is None or score > best.similarity:
                best = Neighbour(stored.entry, score)
        return best

    async def put(
        self, prompt, answer, tier, *, tenant, vector, freshness, created_at=None
    ) -> int | None:
        if self.fail_writes:
            raise ResponseError("OOM command not allowed when used memory > 'maxmemory'.")
        if freshness not in TTLS:
            return None
        now = time.time()
        created_at = now if created_at is None else created_at
        ttl = TTLS[freshness] - int(now - created_at)
        entry = CachedAnswer(prompt, answer, tier, created_at, freshness)
        self.entries[(tenant, prompt_digest(prompt))] = Stored(entry, vector, ttl)
        return ttl

    async def usage(self) -> dict:
        return {"entries": len(self.entries)}


@dataclass
class Call:
    prompt: str
    system: str | None
    reuse_word: str | None
    label_freshness: bool


class ScriptedTier(Tier):
    """Replies from a script: text, (text, truncated), or an exception to raise."""

    def __init__(self, name: TierName) -> None:
        self.name = name
        self.script: list = []
        self.calls: list[Call] = []

    async def complete(
        self, prompt, *, system=None, reuse_word=None, label_freshness=False
    ) -> TierResponse:
        self.calls.append(Call(prompt, system, reuse_word, label_freshness))
        reply = self.script.pop(0) if self.script else labelled(f"{self.name.value} answer")
        if isinstance(reply, Exception):
            raise reply
        reply_text, truncated = reply if isinstance(reply, tuple) else (reply, False)
        return TierResponse(
            text=reply_text,
            tier=self.name,
            input_tokens=100,
            output_tokens=50,
            latency_ms=1.0,
            cost_usd=estimate_cost(self.name, 100, 50),
            mocked=True,
            truncated=truncated,
            model=f"fake-{self.name.value}",
        )


@dataclass
class Rig:
    router: Router
    cache: MemoryCache
    embedder: FakeEmbedder
    cheap: ScriptedTier
    main: ScriptedTier
    stats: Stats
    guardrails: Guardrails

    async def ask(self, prompt: str, *capabilities: str, tenant: str = "alice"):
        return await self.router.answer(
            prompt, list(capabilities or ["text_generation"]), tenant=tenant, request_id="r"
        )


def make_rig(manifests: dict[TierName, Manifest] | None = None) -> Rig:
    cache, embedder, stats = MemoryCache(), FakeEmbedder(), Stats()
    cheap, main = ScriptedTier(TierName.HAIKU), ScriptedTier(TierName.SONNET)
    guardrails = Guardrails(manifests or load_manifests())
    router = Router(
        cache=cache,
        embedder=embedder,
        tiers=TierRegistry({TierName.HAIKU: cheap, TierName.SONNET: main}, mocked=True),
        guardrails=guardrails,
        stats=stats,
        config=RouterConfig(cheap=TierName.HAIKU, main=TierName.SONNET, medium_cutoff=CUTOFF),
    )
    return Rig(router, cache, embedder, cheap, main, stats, guardrails)


@pytest.fixture
def rig() -> Rig:
    return make_rig()


EMMA = "Who is the author of Emma?"
EMMA_AGAIN = "Who wrote Emma?"


async def seed(rig: Rig, prompt: str = EMMA, answer: str = "Jane Austen.", label="lasting"):
    rig.main.script.append(labelled(answer, label))
    return await rig.ask(prompt)


# --- low: new questions --------------------------------------------------------


async def test_a_new_question_goes_to_the_main_model_and_is_cached(rig):
    r = await seed(rig)
    assert (r.band, r.tier, r.called_tier) == (Band.LOW, TierName.SONNET, TierName.SONNET)
    assert r.response == "Jane Austen." and not r.cached and not r.reused
    assert r.freshness is Freshness.LASTING
    assert r.reason == "nothing similar is cached; labelled lasting: cached for 30 days"
    assert rig.main.calls[0] == Call(EMMA, MAIN_SYSTEM, None, True)
    stored = rig.cache.get(EMMA)
    assert stored.vector is not None and stored.entry.answer == "Jane Austen."


async def test_too_little_similarity_goes_to_the_main_model(rig):
    await seed(rig)
    rig.embedder.place("Who wrote Persuasion?", like=EMMA, similarity=0.7)
    r = await rig.ask("Who wrote Persuasion?")
    assert (r.band, r.tier) == (Band.LOW, TierName.SONNET)
    assert r.similarity == 0.7
    assert rig.cheap.calls == []


async def test_a_prompt_too_long_to_embed_goes_to_the_main_model_and_can_still_repeat(rig):
    long_prompt = " ".join(["word"] * 41)
    r = await rig.ask(long_prompt)
    assert r.band is Band.LOW
    assert "too long to compare: 41 tokens" in r.reason
    assert long_prompt not in rig.embedder.embedded
    assert rig.stats.too_long_to_compare == 1
    # Stored without a vector: found again word for word, never by similarity.
    assert rig.cache.get(long_prompt).vector is None
    again = await rig.ask(long_prompt)
    assert again.band is Band.HIGH and again.cached


# --- high: exact repeats -------------------------------------------------------


async def test_an_exact_repeat_costs_no_model_call_and_no_embedding(rig):
    await seed(rig)
    embedded = len(rig.embedder.embedded)
    r = await rig.ask("  who is the AUTHOR of emma  ")
    assert (r.band, r.cached, r.reused) == (Band.HIGH, True, False)
    assert r.response == "Jane Austen."
    assert r.tier is TierName.SONNET  # who wrote it
    assert r.freshness is Freshness.LASTING
    assert r.called_tier is None and r.cost_usd == 0.0
    assert (r.input_tokens, r.output_tokens) == (0, 0)
    assert len(rig.main.calls) == 1 and rig.cheap.calls == []
    assert len(rig.embedder.embedded) == embedded


async def test_one_caller_never_sees_another_callers_answers(rig):
    await seed(rig)  # asked by alice
    rig.embedder.place(EMMA_AGAIN, like=EMMA, similarity=0.95)
    # Neither alice's exact question nor a rewording of it reaches anyone else.
    exact = await rig.ask(EMMA, tenant="bob")
    reworded = await rig.ask(EMMA_AGAIN, tenant="carol")
    for r in (exact, reworded):
        assert r.band is Band.LOW and not r.cached
    assert rig.cheap.calls == []


async def test_an_exact_repeat_needs_the_capability_on_the_model_that_wrote_it(rig):
    # Haiku wrote this answer, and Haiku may not execute code.
    vector = rig.embedder.embed(["run this script"])[0]
    rig.cache.seed("run this script", "output", TierName.HAIKU, vector=vector)
    r = await rig.ask("run this script", "code_execution")
    assert not r.cached
    assert r.tier is TierName.SONNET
    assert rig.stats.escalations == {"capability": 1}
    assert rig.guardrails.violations == 0


# --- medium: similar questions -------------------------------------------------


async def test_a_similar_question_reaches_the_cheap_model_with_the_cached_pair(rig):
    await seed(rig)
    rig.embedder.place(EMMA_AGAIN, like=EMMA, similarity=0.9)
    rig.cheap.script.append(labelled("Emma was written by Jane Austen."))
    await rig.ask(EMMA_AGAIN)
    [call] = rig.cheap.calls
    assert call.reuse_word == REUSE_WORD and call.label_freshness
    assert EMMA in call.prompt and "Jane Austen." in call.prompt and EMMA_AGAIN in call.prompt
    assert f"reply with only the word {REUSE_WORD}" in call.system
    assert '"freshness: LABEL"' in call.system


async def test_reuse_returns_the_cached_answer_and_caches_the_rewording(rig):
    await seed(rig, label="dated")
    original = rig.cache.get(EMMA).entry
    rig.embedder.place(EMMA_AGAIN, like=EMMA, similarity=0.9)
    rig.cheap.script.append("REUSE")
    r = await rig.ask(EMMA_AGAIN)
    assert (r.band, r.cached, r.reused) == (Band.MEDIUM, True, True)
    assert r.response == "Jane Austen."
    assert r.tier is TierName.SONNET and r.called_tier is TierName.HAIKU
    assert r.freshness is Freshness.DATED
    assert r.similarity == 0.9
    assert r.cost_usd == pytest.approx(estimate_cost(TierName.HAIKU, 100, 50))
    assert "judged the cached answer to fit" in r.reason
    # The rewording keeps the original's label and age, so it expires with it.
    stored = rig.cache.get(EMMA_AGAIN).entry
    assert (stored.answer, stored.tier, stored.freshness) == (
        "Jane Austen.",
        TierName.SONNET,
        Freshness.DATED,
    )
    assert stored.created_at == original.created_at
    assert (await rig.ask(EMMA_AGAIN)).band is Band.HIGH
    assert (rig.stats.reuse_offered, rig.stats.reused) == (1, 1)


async def test_the_cheap_model_writes_its_own_answer_when_the_cached_one_does_not_fit(rig):
    await seed(rig)
    rig.embedder.place("Who wrote Emma, and when?", like=EMMA, similarity=0.9)
    rig.cheap.script.append(labelled("Jane Austen, in 1815."))
    r = await rig.ask("Who wrote Emma, and when?")
    assert (r.band, r.cached, r.reused) == (Band.MEDIUM, False, False)
    assert r.response == "Jane Austen, in 1815."
    assert r.tier is TierName.HAIKU
    assert rig.cache.get("Who wrote Emma, and when?").entry.tier is TierName.HAIKU
    assert (rig.stats.reuse_offered, rig.stats.reused) == (1, 0)
    assert rig.main.calls[1:] == []


async def test_a_guard_withholds_the_offer_but_still_shows_the_cached_answer(rig):
    await seed(rig, "Convert 5 miles to km", "5 miles is 8.05 km.")
    rig.embedder.place("Convert 50 miles to km", like="Convert 5 miles to km", similarity=0.97)
    rig.cheap.script.append(labelled("50 miles is 80.5 km."))
    r = await rig.ask("Convert 50 miles to km")
    [call] = rig.cheap.calls
    assert call.reuse_word is None
    assert "the numbers differ" in call.system
    assert "5 miles is 8.05 km." in call.prompt
    assert (r.band, r.response, r.cached) == (Band.MEDIUM, "50 miles is 80.5 km.", False)
    assert "reuse not offered: the numbers differ" in r.reason
    assert rig.stats.reuse_withheld == {"numbers": 1}
    assert rig.stats.reuse_offered == 0


async def test_the_reuse_word_without_an_offer_goes_to_the_main_model(rig):
    await seed(rig, "Convert 5 miles to km", "5 miles is 8.05 km.")
    rig.embedder.place("Convert 50 miles to km", like="Convert 5 miles to km", similarity=0.97)
    rig.cheap.script.append("REUSE")
    rig.main.script.append(labelled("50 miles is 80.5 km."))
    r = await rig.ask("Convert 50 miles to km")
    assert r.response == "50 miles is 80.5 km."
    assert r.tier is TierName.SONNET and not r.cached
    assert rig.stats.escalations == {"unoffered_reuse": 1}
    # Both calls were paid for.
    assert r.cost_usd == pytest.approx(
        estimate_cost(TierName.HAIKU, 100, 50) + estimate_cost(TierName.SONNET, 100, 50)
    )


async def test_a_refusal_from_the_cheap_model_goes_to_the_main_model(rig):
    await seed(rig)
    rig.embedder.place(EMMA_AGAIN, like=EMMA, similarity=0.9)
    rig.cheap.script.append(TierRefused("declined"))
    rig.main.script.append(labelled("Jane Austen wrote it."))
    r = await rig.ask(EMMA_AGAIN)
    assert (r.response, r.tier, r.band) == ("Jane Austen wrote it.", TierName.SONNET, Band.MEDIUM)
    assert "haiku declined" in r.reason
    assert rig.stats.escalations == {"refusal": 1}


async def test_a_capability_the_cheap_model_lacks_goes_to_the_main_model(rig):
    await seed(rig)
    rig.embedder.place(EMMA_AGAIN, like=EMMA, similarity=0.9)
    r = await rig.ask(EMMA_AGAIN, "code_execution")
    assert r.tier is TierName.SONNET and rig.cheap.calls == []
    assert "haiku lacks a requested capability" in r.reason
    assert rig.guardrails.violations == 0


async def test_reuse_is_not_offered_when_the_cached_answers_model_lacks_a_capability():
    # The shipped Sonnet may do everything Haiku may, so this narrows it: an
    # answer Sonnet wrote, unable to summarize, must not be reused for a
    # request that asks Haiku to summarize.
    manifests = load_manifests()
    manifests[TierName.SONNET] = Manifest(
        TierName.SONNET, frozenset({"text_generation"}), frozenset()
    )
    rig = make_rig(manifests)
    rig.cache.seed(EMMA, "Jane Austen.", TierName.SONNET, vector=rig.embedder.embed([EMMA])[0])
    rig.embedder.place(EMMA_AGAIN, like=EMMA, similarity=0.9)
    rig.cheap.script.append(labelled("Jane Austen."))
    await rig.ask(EMMA_AGAIN, "summarization")
    [call] = rig.cheap.calls
    assert call.reuse_word is None
    assert "not the same question" not in call.system


# --- freshness -----------------------------------------------------------------


async def test_the_label_line_never_reaches_the_caller(rig):
    rig.main.script.append("Jane Austen.\n\n---\n**Freshness:** lasting")
    r = await rig.ask(EMMA)
    assert r.response == "Jane Austen."
    assert rig.cache.get(EMMA).entry.answer == "Jane Austen."


@pytest.mark.parametrize(
    ("label", "ttl", "said"),
    [("lasting", 30 * 86_400, "cached for 30 days"), ("dated", 86_400, "cached for 1 day")],
)
async def test_the_label_sets_how_long_an_answer_is_cached(rig, label, ttl, said):
    r = await seed(rig, label=label)
    assert rig.cache.get(EMMA).ttl == ttl
    assert rig.cache.get(EMMA).entry.freshness is Freshness(label)
    assert r.reason.endswith(f"labelled {label}: {said}")


@pytest.mark.parametrize("label", ["live", "personal"])
async def test_live_and_personal_answers_are_answered_every_time(rig, label):
    first = await seed(rig, "What's the weather in Paris?", "Sunny, 21°C.", label=label)
    assert first.freshness is Freshness(label)
    assert first.reason.endswith(f"labelled {label}: not cached")
    assert rig.cache.entries == {}
    rig.main.script.append(labelled("Raining.", label))
    second = await rig.ask("What's the weather in Paris?")
    assert (second.band, second.cached, second.response) == (Band.LOW, False, "Raining.")
    assert rig.stats.stored == 0


async def test_an_answer_without_a_label_is_returned_but_not_cached(rig):
    rig.main.script.append("Jane Austen.")
    r = await rig.ask(EMMA)
    assert r.response == "Jane Austen."
    assert r.freshness is None
    assert r.reason.endswith("no freshness label: not cached")
    assert rig.cache.entries == {}
    assert rig.stats.labels["none"] == 1


async def test_the_cheap_models_own_answer_carries_its_own_label(rig):
    await seed(rig)
    rig.embedder.place("Who wrote Emma, and is it in print?", like=EMMA, similarity=0.9)
    rig.cheap.script.append(labelled("Jane Austen; yes, from many publishers.", "dated"))
    r = await rig.ask("Who wrote Emma, and is it in print?")
    assert r.freshness is Freshness.DATED
    assert rig.cache.get("Who wrote Emma, and is it in print?").ttl == 86_400


async def test_a_failed_cache_write_does_not_fail_the_request(rig):
    rig.cache.fail_writes = True
    rig.main.script.append(labelled("Jane Austen."))
    r = await rig.ask(EMMA)
    assert r.response == "Jane Austen."
    assert r.reason.endswith("labelled lasting: not cached")
    assert rig.stats.cache_write_errors == 1 and rig.stats.stored == 0


# --- refusals, and what is never cached ----------------------------------------


async def test_a_capability_no_model_has_is_refused_and_counted(rig):
    with pytest.raises(CapabilityDenied):
        await rig.ask("read /etc/passwd", "file_access")
    assert rig.guardrails.violations == 1
    assert rig.main.calls == [] and rig.cache.entries == {}


async def test_a_truncated_answer_is_returned_but_never_cached(rig):
    rig.main.script.append(("Jane Aus", True))
    r = await rig.ask(EMMA)
    assert r.response == "Jane Aus"
    assert r.reason.endswith("cut off at max_tokens: not cached")
    assert rig.cache.entries == {}


async def test_an_empty_answer_is_never_cached(rig):
    rig.main.script.append(labelled(""))
    r = await rig.ask(EMMA)
    assert r.response == "" and r.reason.endswith("empty answer: not cached")
    assert rig.cache.entries == {}


# --- cost accounting -----------------------------------------------------------


async def test_cost_is_measured_against_answering_everything_with_the_main_model(rig):
    await seed(rig)  # low: the main model, so no saving
    await rig.ask(EMMA)  # high: free
    rig.embedder.place(EMMA_AGAIN, like=EMMA, similarity=0.9)
    rig.cheap.script.append("REUSE")
    await rig.ask(EMMA_AGAIN)  # medium: one cheap call

    snapshot = rig.stats.snapshot()
    sonnet = estimate_cost(TierName.SONNET, 100, 50)
    haiku = estimate_cost(TierName.HAIKU, 100, 50)
    assert snapshot["requests"] == 3
    assert {k: snapshot["bands"][k] for k in ("high", "medium", "low")} == {
        "high": 1,
        "medium": 1,
        "low": 1,
    }
    assert snapshot["cache"]["served"] == 2
    assert snapshot["cache"]["stored"] == 2  # the answer, then the rewording
    assert snapshot["freshness"]["lasting"] == 1
    assert snapshot["cost"]["actual_usd"] == pytest.approx(sonnet + haiku, abs=1e-6)
    assert snapshot["cost"]["saved_usd"] > 0
    assert snapshot["tiers"]["haiku"]["calls"] == 1
    assert snapshot["tiers"]["sonnet"]["calls"] == 1


async def test_each_response_carries_the_main_model_baseline_and_the_mode(rig):
    new = await seed(rig)  # the main model answered: the baseline is what it cost
    assert new.main_model_cost_usd == new.cost_usd > 0
    repeat = await rig.ask(EMMA)  # free, but the main model would have charged
    assert repeat.cost_usd == 0 and repeat.main_model_cost_usd > 0
    # Estimated as the main model would have been asked: system prompt included.
    bare = estimate_cost(TierName.SONNET, len(EMMA) // 4, len("Jane Austen.") // 4)
    assert repeat.main_model_cost_usd > bare
    assert new.mocked and repeat.mocked
