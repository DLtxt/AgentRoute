"""In-process counters backing GET /stats and GET /scale-metric.

Deliberately per-process, not shared in Redis. Once the load balancer fronts
several replicas, per-replica stats are exactly what is wanted -- the demo is
"watch the request distribution across replicas", which a shared counter would
erase.

`in_flight` feeds the autoscaler: each replica publishes it to Redis (see
main._publish_inflight), and KEDA reads the total from there.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from app.freshness import Freshness
from app.routing import Band, Guard
from app.tiers.base import PRICING, TierName, TierResponse


@dataclass
class TierStats:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms_total: float = 0.0


def _rate(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


@dataclass
class Stats:
    started_at: float = 0.0
    in_flight: int = 0
    peak_in_flight: int = 0
    requests: int = 0
    bands: dict[str, int] = field(default_factory=lambda: {b.value: 0 for b in Band})
    # Answers that came out of the cache: exact repeats plus reuses.
    served_from_cache: int = 0
    reuse_offered: int = 0
    reused: int = 0
    reuse_withheld: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    # Requests the cheap model was meant to answer but the main model did,
    # by reason: a missing capability, a refusal, or a reuse that was not offered.
    escalations: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    too_long_to_compare: int = 0
    # The labels on answers the models wrote; "none" when there was no label.
    labels: dict[str, int] = field(
        default_factory=lambda: {**{f.value: 0 for f in Freshness}, "none": 0}
    )
    # Answers written to the cache, and writes Redis refused.
    stored: int = 0
    cache_write_errors: int = 0
    actual_usd: float = 0.0
    # The same requests, all answered by the main model. Exact where the main
    # model did answer; estimated from text length where it did not.
    main_model_usd: float = 0.0
    tiers: dict[str, TierStats] = field(
        default_factory=lambda: {t.value: TierStats() for t in TierName}
    )

    # --- in-flight -------------------------------------------------------
    def inflight_inc(self) -> None:
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)

    def inflight_dec(self) -> None:
        self.in_flight = max(0, self.in_flight - 1)

    # --- recording -------------------------------------------------------
    def record_call(self, response: TierResponse) -> None:
        """One model call. A request can make two: the cheap model, then the main one."""
        s = self.tiers[response.tier.value]
        s.requests += 1
        s.input_tokens += response.input_tokens
        s.output_tokens += response.output_tokens
        s.cost_usd += response.cost_usd
        s.latency_ms_total += response.latency_ms

    def record_request(
        self, band: Band, *, from_cache: bool, actual_usd: float, main_model_usd: float
    ) -> None:
        self.requests += 1
        self.bands[band.value] += 1
        self.served_from_cache += from_cache
        self.actual_usd += actual_usd
        self.main_model_usd += main_model_usd

    def record_reuse_offer(self, *, reused: bool) -> None:
        self.reuse_offered += 1
        self.reused += reused

    def record_reuse_withheld(self, guard: Guard) -> None:
        self.reuse_withheld[guard.name.lower()] += 1

    def record_escalation(self, reason: str) -> None:
        self.escalations[reason] += 1

    def record_too_long(self) -> None:
        self.too_long_to_compare += 1

    def record_label(self, freshness: Freshness | None) -> None:
        self.labels[freshness.value if freshness else "none"] += 1

    def record_stored(self) -> None:
        self.stored += 1

    def record_cache_write_error(self) -> None:
        self.cache_write_errors += 1

    # --- derived ---------------------------------------------------------
    def snapshot(self) -> dict:
        saved = self.main_model_usd - self.actual_usd
        return {
            "in_flight": self.in_flight,
            "peak_in_flight": self.peak_in_flight,
            "requests": self.requests,
            "bands": {
                **self.bands,
                "share": {band: _rate(n, self.requests) for band, n in self.bands.items()},
            },
            "cache": {
                "served": self.served_from_cache,
                "served_rate": _rate(self.served_from_cache, self.requests),
                "exact_repeats": self.bands[Band.HIGH.value],
                "reused": self.reused,
                "stored": self.stored,
                "write_errors": self.cache_write_errors,
            },
            "freshness": dict(self.labels),
            "reuse": {
                "offered": self.reuse_offered,
                "accepted": self.reused,
                "acceptance_rate": _rate(self.reused, self.reuse_offered),
                "withheld_by_guard": dict(self.reuse_withheld),
            },
            "escalations": dict(self.escalations),
            "too_long_to_compare": self.too_long_to_compare,
            "tiers": {
                name: {
                    "calls": t.requests,
                    "input_tokens": t.input_tokens,
                    "output_tokens": t.output_tokens,
                    "cost_usd": round(t.cost_usd, 6),
                    "avg_latency_ms": (
                        round(t.latency_ms_total / t.requests, 2) if t.requests else 0.0
                    ),
                    "price_per_1m": {
                        "input": PRICING[TierName(name)][0],
                        "output": PRICING[TierName(name)][1],
                    },
                }
                for name, t in self.tiers.items()
            },
            "cost": {
                "actual_usd": round(self.actual_usd, 6),
                "all_main_model_usd": round(self.main_model_usd, 6),
                "saved_usd": round(saved, 6),
                "saved_pct": (
                    round(100 * saved / self.main_model_usd, 2) if self.main_model_usd else 0.0
                ),
            },
        }
