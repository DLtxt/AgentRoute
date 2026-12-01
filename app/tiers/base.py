"""Model tier interface, plus the single point where mock mode is implemented.

Mock mode lives here, at the interface, rather than in each tier. That is what
lets the whole system run with no credentials and makes load tests free.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from app.freshness import Freshness, label_line


class TierName(StrEnum):
    LOCAL = "local"
    HAIKU = "haiku"
    SONNET = "sonnet"


# USD per 1M tokens, input and output: Haiku 5.5 and Sonnet 5.5.
PRICING: dict[TierName, tuple[float, float]] = {
    TierName.LOCAL: (0.0, 0.0),
    TierName.HAIKU: (0.10, 0.50),
    TierName.SONNET: (2.00, 10.00),
}

# Haiku 5.5 bills the whole request at a second, higher rate card once its
# prompt passes 100K tokens.
LONG_PROMPT_TOKENS = 100_000
LONG_PROMPT_PRICING: dict[TierName, tuple[float, float]] = {
    TierName.HAIKU: (0.50, 2.50),
}

# Plausible per-tier latency for mock mode, so the tier gradient is visible in
# a demo and load tests exercise realistic timing.
MOCK_LATENCY_MS: dict[TierName, int] = {
    TierName.LOCAL: 120,
    TierName.HAIKU: 300,
    TierName.SONNET: 800,
}


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token."""
    return max(1, len(text) // 4)


def estimate_cost(tier: TierName, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICING[tier]
    if input_tokens > LONG_PROMPT_TOKENS and tier in LONG_PROMPT_PRICING:
        price_in, price_out = LONG_PROMPT_PRICING[tier]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


@dataclass(frozen=True)
class TierResponse:
    text: str
    tier: TierName
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    mocked: bool = False
    # True when the model was cut off by max_tokens rather than finishing.
    # A truncated answer ends mid-sentence and reads as wrong to anything
    # grading it, so this must be visible rather than silent.
    truncated: bool = False
    # The model that actually answered. It differs from the tier's own model
    # when the API's server-side fallback re-ran a declined request elsewhere.
    model: str = ""


class Tier(ABC):
    name: TierName

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        reuse_word: str | None = None,
        label_freshness: bool = False,
    ) -> TierResponse:
        """Generate a completion for `prompt`.

        The last two arguments restate what the system prompt asks for, for
        the mock's sake; a real model reads the system prompt and ignores them.
        `reuse_word` is set when the model is offered a cached answer: replying
        with exactly that word means the cached answer already answers the
        prompt. `label_freshness` means the reply should end with a freshness
        label line (app.freshness).
        """


# Mock mode imitates the freshness label from a few keywords, so every path --
# cached for a month, cached for a day, never cached -- runs without a key. It
# stands in for a model's judgment; it is not a classifier.
_MOCK_LABELS: tuple[tuple[Freshness, re.Pattern[str]], ...] = (
    (
        Freshness.LIVE,
        re.compile(r"\b(right now|today|tonight|currently|at the moment|weather)\b", re.I),
    ),
    (
        Freshness.PERSONAL,
        re.compile(r"\b(my (account|order|balance|appointment|password|name)|about me)\b", re.I),
    ),
    (Freshness.DATED, re.compile(r"\b(latest|newest|this year|current version)\b", re.I)),
)


def mock_freshness(prompt: str) -> Freshness:
    for label, pattern in _MOCK_LABELS:
        if pattern.search(prompt):
            return label
    return Freshness.LASTING


class MockTier(Tier):
    """Canned responses with per-tier delay. No network, no credentials."""

    def __init__(self, name: TierName, *, latency_ms: float | None = None) -> None:
        self.name = name
        self._latency_ms = MOCK_LATENCY_MS[name] if latency_ms is None else latency_ms

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        reuse_word: str | None = None,
        label_freshness: bool = False,
    ) -> TierResponse:
        started = time.perf_counter()
        await asyncio.sleep(self._latency_ms / 1000)
        if reuse_word is not None:
            # A real model judges whether the cached answer fits; the mock
            # accepts every offer. Mock mode therefore exercises the reuse
            # path, but says nothing about how well a model would judge it.
            text = reuse_word
        else:
            digest = hashlib.sha256(prompt.encode()).hexdigest()[:8]
            text = f"[mock:{self.name.value}] response to prompt {digest} ({len(prompt)} chars)"
            if label_freshness:
                text += "\n" + label_line(mock_freshness(prompt))
        input_tokens = estimate_tokens((system or "") + prompt)
        output_tokens = estimate_tokens(text)
        return TierResponse(
            text=text,
            tier=self.name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=(time.perf_counter() - started) * 1000,
            cost_usd=estimate_cost(self.name, input_tokens, output_tokens),
            mocked=True,
            model=f"mock-{self.name.value}",
        )


class TierNotAvailable(RuntimeError):
    """Raised when a tier is requested but not configured or available."""


class TierUpstreamError(RuntimeError):
    """Raised when a live tier's upstream provider fails."""


class TierRefused(TierUpstreamError):
    """The model declined the request (stop_reason "refusal")."""
