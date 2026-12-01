"""Tier construction and lifetime.

Tiers are built once at startup, not per request. The live tiers hold HTTP
connection pools; constructing them per request would open a new pool for every
query and throw away connection reuse.
"""

from __future__ import annotations

import logging

from app.config import Settings
from app.tiers.base import MockTier, Tier, TierName, TierNotAvailable

log = logging.getLogger("tiers")


class TierRegistry:
    def __init__(self, tiers: dict[TierName, Tier], *, mocked: bool) -> None:
        self._tiers = tiers
        self.mocked = mocked

    def get(self, name: TierName) -> Tier:
        try:
            return self._tiers[name]
        except KeyError as exc:
            raise TierNotAvailable(
                f"Tier {name.value!r} is not available: ANTHROPIC_API_KEY is not set. "
                "Set it in .env, or set MOCK_TIERS=true to run without credentials."
            ) from exc

    async def aclose(self) -> None:
        for tier in self._tiers.values():
            closer = getattr(tier, "aclose", None)
            if closer is not None:
                await closer()


def build_registry(settings: Settings) -> TierRegistry:
    if settings.mock_tiers:
        log.info("tiers.built", extra={"mode": "mock", "tiers": [t.value for t in TierName]})
        return TierRegistry({name: MockTier(name) for name in TierName}, mocked=True)

    # Without a key the gateway still starts, so its health checks and logs
    # can say what is wrong; each request then fails at dispatch with a
    # message naming the missing key.
    tiers: dict[TierName, Tier] = {}

    if settings.anthropic_api_key:
        # Imported lazily so mock mode never needs the SDK or an API key.
        from anthropic import AsyncAnthropic

        from app.tiers.anthropic_tier import AnthropicTier

        client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        tiers[TierName.HAIKU] = AnthropicTier(
            TierName.HAIKU,
            client,
            max_tokens=settings.max_tokens,
            effort=settings.haiku_effort,
            thinking=settings.haiku_thinking,
        )
        tiers[TierName.SONNET] = AnthropicTier(
            TierName.SONNET,
            client,
            max_tokens=settings.max_tokens,
            effort=settings.sonnet_effort,
            thinking=settings.sonnet_thinking,
        )
    else:
        log.warning(
            "tiers.paid_unavailable",
            extra={"reason": "ANTHROPIC_API_KEY is not set; Haiku and Sonnet are unavailable"},
        )

    log.info(
        "tiers.built",
        extra={
            "mode": "live",
            "available": sorted(t.value for t in tiers),
            "max_tokens": settings.max_tokens,
            "haiku": {"effort": settings.haiku_effort, "thinking": settings.haiku_thinking},
            "sonnet": {"effort": settings.sonnet_effort, "thinking": settings.sonnet_thinking},
        },
    )
    return TierRegistry(tiers, mocked=False)
