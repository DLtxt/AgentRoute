"""Haiku 5.5 and Sonnet 5.5, via the official Anthropic SDK.

Both paid tiers share one implementation. Besides model and price, they differ
in details each model's API enforces:

  - Thinking is on by default on both, and effort sets how much of it there
    is. "low" suits this gateway's short, chat-style answers and is the
    default here. Turning thinking off entirely is spelled differently per
    model -- Haiku 5.5 takes {"type": "disabled"}, Sonnet 5.5 rejects that
    with a 400 and takes {"type": "between_tools"} -- and neither form is
    accepted above "high" effort.
  - Sonnet 5.5 requests opt into server-side fallback: when a safety
    classifier declines (the cyber and frontier-LLM categories), the API
    re-runs the request on a substitute model within the same call instead of
    returning the refusal. Haiku 5.5 has no fallback and rejects the field.

Token counts come from the API's own usage report, so costs on these tiers
are exact rather than estimated. Thinking tokens are billed as output and are
included in them.
"""

from __future__ import annotations

import time

from anthropic import (
    APIConnectionError,
    APIStatusError,
    AsyncAnthropic,
    NotFoundError,
    RateLimitError,
)

from app.tiers.base import (
    Tier,
    TierName,
    TierRefused,
    TierResponse,
    TierUpstreamError,
    estimate_cost,
)

# Model ids are complete as written -- no date suffixes.
MODEL_IDS: dict[TierName, str] = {
    TierName.HAIKU: "claude-haiku-5-5",
    TierName.SONNET: "claude-sonnet-5-5",
}

# How each model spells "do not think".
THINKING_OFF: dict[TierName, dict] = {
    TierName.HAIKU: {"type": "disabled"},
    TierName.SONNET: {"type": "between_tools"},
}

# Models that accept server-side fallback, and the beta that enables it.
SERVER_FALLBACK: frozenset[TierName] = frozenset({TierName.SONNET})
FALLBACK_BETA = "server-side-fallback-2026-07-01"

EFFORTS = ("low", "medium", "high", "xhigh", "max")
THINKING_MODES = ("adaptive", "off")


class AnthropicError(TierUpstreamError):
    """The Anthropic API call failed."""


class AnthropicTier(Tier):
    def __init__(
        self,
        name: TierName,
        client: AsyncAnthropic,
        *,
        max_tokens: int = 2048,
        effort: str = "low",
        thinking: str = "adaptive",
    ) -> None:
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}, got {effort!r}")
        if thinking not in THINKING_MODES:
            raise ValueError(f"thinking must be one of {THINKING_MODES}, got {thinking!r}")
        if thinking == "off" and effort in ("xhigh", "max"):
            raise ValueError(
                f"{MODEL_IDS[name]} cannot run with thinking off at {effort!r} effort; "
                "use 'high' or below, or adaptive thinking"
            )
        self.name = name
        self._client = client
        self._model = MODEL_IDS[name]
        self._max_tokens = max_tokens
        self._effort = effort
        self._thinking = thinking

    def _request_kwargs(self, prompt: str, system: str | None) -> dict:
        kwargs: dict = {
            "model": self._model,
            # Thinking counts toward this cap as well as the visible answer.
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": self._effort},
        }
        if system:
            kwargs["system"] = system
        if self._thinking == "off":
            kwargs["thinking"] = THINKING_OFF[self.name]
        if self.name in SERVER_FALLBACK:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        reuse_word: str | None = None,
        label_freshness: bool = False,
    ) -> TierResponse:
        kwargs = self._request_kwargs(prompt, system)
        # Server-side fallback is a beta feature, so those requests go through
        # the beta namespace; everything else uses the stable one.
        messages = self._client.beta.messages if "betas" in kwargs else self._client.messages
        started = time.perf_counter()
        try:
            message = await messages.create(**kwargs)
        except NotFoundError as exc:
            raise AnthropicError(f"Model {self._model!r} not found: {exc}") from exc
        except RateLimitError as exc:
            raise AnthropicError(f"Rate limited on {self._model}: {exc}") from exc
        except APIStatusError as exc:
            raise AnthropicError(
                f"Anthropic API error {exc.status_code} on {self._model}: {exc}"
            ) from exc
        except APIConnectionError as exc:
            raise AnthropicError(f"Could not reach the Anthropic API: {exc}") from exc

        # Safety classifiers decline with HTTP 200 and stop_reason "refusal",
        # so check before reading content. With fallback on, this means the
        # substitute model declined as well.
        if getattr(message, "stop_reason", None) == "refusal":
            detail = getattr(message, "stop_details", None)
            raise TierRefused(f"{self._model} declined the request: {detail}")

        # Responses can begin with thinking blocks (and, after a fallback,
        # carry fallback blocks); the answer is the text blocks.
        text = "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        )
        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        return TierResponse(
            text=text,
            tier=self.name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=(time.perf_counter() - started) * 1000,
            cost_usd=estimate_cost(self.name, input_tokens, output_tokens),
            mocked=False,
            truncated=getattr(message, "stop_reason", None) == "max_tokens",
            model=getattr(message, "model", None) or self._model,
        )
