"""How often the cheap model reuses a cached answer it should not.

    python -m app.reuse_eval                          # mock models: free; shows the plan and cost
    python -m app.reuse_eval --live --budget-usd 2    # real models; never spends past $2

The gateway offers the cheap model a cached answer when a prompt is similar
enough to a cached one and no guard withholds it. For every calibration pair
it would make that offer on, this asks what the gateway would ask, through
the gateway's own code:

  1. The main model answers `a`, as it did when `a` was first asked: the same
     system prompt, freshness label and all. An answer the gateway would not
     cache -- labelled live or personal, unlabelled, or cut off -- means `a`
     is never in the cache, and its pairs are set aside.
  2. The cheap model gets `b`, with `a` and that answer on offer exactly as
     app.reuse builds the request, and either reuses the answer or writes
     its own.

Reusing on a 'different' pair is a wrong cache hit: the caller gets the
answer to another question. Reusing on a 'same' pair is the saving the medium
band exists for. The report gives both rates with 95% intervals and by kind,
lists every wrong hit, and a live run records every call in data/measurements.

With mock models the cheap model accepts every offer, so the wrong hits are
just the offers on 'different' pairs: the most it could get wrong. Only
--live measures what a real model does. Models, effort and thinking come from
the same settings the gateway reads.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

from app.calibrate import DEFAULT_PAIRS_DIR, KINDS, PairsError, ScoredPair, load_pairs, score_pairs
from app.freshness import CACHEABLE, split_label
from app.reuse import build_request, is_reuse
from app.router import MAIN_SYSTEM
from app.routing import Band, choose_band
from app.tiers.base import (
    MockTier,
    Tier,
    TierName,
    TierRefused,
    TierUpstreamError,
    estimate_cost,
    estimate_tokens,
)

MEASUREMENTS_DIR = Path("data/measurements")
# The label recorded for an answer whose call failed, so a rerun retries it.
FAILED = "call failed"
# Rough output sizes for the estimate printed before a run: an answer with a
# little thinking, and a cheap-model reply that is often one word.
TYPICAL_MAIN_OUTPUT = 400
TYPICAL_CHEAP_OUTPUT = 150


@dataclass
class Answer:
    """The main model's answer to a cached prompt `a`."""

    prompt: str
    text: str
    label: str | None
    truncated: bool
    cost_usd: float
    model: str

    @property
    def cached(self) -> bool:
        """Whether the gateway would have cached it, so a later `b` could find it."""
        return bool(self.text) and not self.truncated and self.label in CACHEABLE


@dataclass
class Judgment:
    """What the cheap model did with one offer."""

    pair: ScoredPair
    reused: bool
    refused: bool
    text: str
    label: str | None
    cost_usd: float
    model: str


@dataclass
class Spend:
    """Money spent, money promised to calls in flight, and the limit."""

    limit: float | None
    spent: float = 0.0
    reserved: float = 0.0
    calls: Counter = field(default_factory=Counter)
    by_tier: Counter = field(default_factory=Counter)
    skipped: int = 0

    def reserve(self, worst_case: float) -> bool:
        if self.limit is not None and self.spent + self.reserved + worst_case > self.limit:
            self.skipped += 1
            return False
        self.reserved += worst_case
        return True

    def settle(self, worst_case: float, tier: TierName, cost: float) -> None:
        self.reserved -= worst_case
        self.spent += cost
        self.calls[tier.value] += 1
        self.by_tier[tier.value] += cost


@dataclass
class Evaluation:
    offered: list[ScoredPair]
    answers: dict[str, Answer]
    judgments: list[Judgment]
    set_aside: Counter  # why an offered pair was not judged
    spend: Spend
    errors: list[str] = field(default_factory=list)  # calls that failed, after the SDK's retries


def offered_pairs(
    scored: Sequence[ScoredPair], medium: float, fits: Callable[[str], bool] = lambda _: True
) -> list[ScoredPair]:
    """The pairs on which the gateway would offer the cheap model `a`'s cached answer."""
    chosen = []
    for s in scored:
        if not (fits(s.pair.a) and fits(s.pair.b)):
            continue  # too long to embed: never compared by similarity
        decision = choose_band(s.score, s.pair.b, s.pair.a, medium)
        if decision.band is Band.MEDIUM and decision.guard is None:
            chosen.append(s)
    return chosen


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """A 95% interval for a rate of k in n that behaves at 0 and at small n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _worst_case(tier: TierName, system: str, prompt: str, max_tokens: int) -> float:
    return estimate_cost(tier, estimate_tokens(system + prompt), max_tokens)


async def evaluate(
    offered: Sequence[ScoredPair],
    *,
    cheap: Tier,
    main: Tier,
    max_tokens: int,
    spend: Spend,
    concurrency: int = 4,
    known: dict[str, Answer] | None = None,
) -> Evaluation:
    gate = asyncio.Semaphore(concurrency)
    answers: dict[str, Answer] = dict(known or {})
    errors: list[str] = []

    async def answer(prompt: str) -> None:
        worst = _worst_case(main.name, MAIN_SYSTEM, prompt, max_tokens)
        async with gate:
            if not spend.reserve(worst):
                return
            try:
                result = await main.complete(prompt, system=MAIN_SYSTEM, label_freshness=True)
            except TierRefused:
                spend.settle(worst, main.name, 0.0)
                answers[prompt] = Answer(prompt, "", "refused", False, 0.0, "")
                return
            except TierUpstreamError as exc:
                spend.settle(worst, main.name, 0.0)
                answers[prompt] = Answer(prompt, "", FAILED, False, 0.0, "")
                errors.append(f"{main.name.value}: {exc}")
                return
            spend.settle(worst, main.name, result.cost_usd)
        text, label = split_label(result.text)
        answers[prompt] = Answer(
            prompt,
            text,
            label.value if label else None,
            result.truncated,
            result.cost_usd,
            result.model,
        )

    await asyncio.gather(
        *(answer(a) for a in dict.fromkeys(s.pair.a for s in offered) if a not in answers)
    )

    set_aside: Counter = Counter()
    judgments: list[Judgment] = []

    async def judge(s: ScoredPair) -> None:
        cached = answers[s.pair.a]
        request = build_request(s.pair.b, s.pair.a, cached.text, offer_reuse=True)
        worst = _worst_case(cheap.name, request.system, request.prompt, max_tokens)
        async with gate:
            if not spend.reserve(worst):
                set_aside["over budget"] += 1
                return
            try:
                result = await cheap.complete(
                    request.prompt,
                    system=request.system,
                    reuse_word=request.reuse_word,
                    label_freshness=True,
                )
            except TierRefused:
                spend.settle(worst, cheap.name, 0.0)
                judgments.append(Judgment(s, False, True, "", None, 0.0, ""))
                return
            except TierUpstreamError as exc:
                spend.settle(worst, cheap.name, 0.0)
                set_aside["the cheap model's call failed"] += 1
                errors.append(f"{cheap.name.value}: {exc}")
                return
            spend.settle(worst, cheap.name, result.cost_usd)
        reused = is_reuse(result.text)
        text, label = (result.text.strip(), None) if reused else split_label(result.text)
        judgments.append(
            Judgment(
                s,
                reused,
                False,
                text,
                label.value if label else None,
                result.cost_usd,
                result.model,
            )
        )

    runnable = []
    for s in offered:
        cached = answers.get(s.pair.a)
        if cached is None:
            set_aside["over budget"] += 1
        elif cached.label == FAILED:
            set_aside["the main model's call failed"] += 1
        elif not cached.cached:
            reason = "cut off" if cached.truncated else (cached.label or "no label")
            set_aside[f"`a` not cached: {reason}"] += 1
        else:
            runnable.append(s)
    await asyncio.gather(*(judge(s) for s in runnable))
    order = {id(s): i for i, s in enumerate(offered)}
    judgments.sort(key=lambda j: order[id(j.pair)])
    return Evaluation(list(offered), answers, judgments, set_aside, spend, errors)


# --- report --------------------------------------------------------------------


def _clip(text: str, width: int = 55) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _rate(k: int, n: int) -> str:
    if not n:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k / n:.1%} (95% interval {lo:.1%}-{hi:.1%})"


def print_estimate(
    offered: Sequence[ScoredPair], max_tokens: int, cheap: TierName, main: TierName
) -> None:
    prompts = list(dict.fromkeys(s.pair.a for s in offered))
    typical = sum(
        estimate_cost(main, estimate_tokens(MAIN_SYSTEM + a), TYPICAL_MAIN_OUTPUT) for a in prompts
    )
    worst = sum(_worst_case(main, MAIN_SYSTEM, a, max_tokens) for a in prompts)
    for s in offered:
        request = build_request(s.pair.b, s.pair.a, "x" * 4 * TYPICAL_MAIN_OUTPUT, offer_reuse=True)
        tokens_in = estimate_tokens(request.system + request.prompt)
        typical += estimate_cost(cheap, tokens_in, TYPICAL_CHEAP_OUTPUT)
        worst += estimate_cost(cheap, tokens_in, max_tokens)
    print(
        f"a live run: {len(prompts)} {main.value} calls and up to {len(offered)} {cheap.value} "
        f"calls, about ${typical:.2f}; at most ${worst:.2f} if every reply ran to "
        f"{max_tokens} tokens"
    )


def print_report(ev: Evaluation, *, mocked: bool) -> None:
    judged = [j for j in ev.judgments if not j.refused]
    by_label = {
        label: [j for j in judged if j.pair.pair.label == label] for label in ("same", "different")
    }
    offered = Counter(s.pair.label for s in ev.offered)
    print(
        f"offered the cached answer: {len(ev.offered)} pairs "
        f"({offered['same']} same, {offered['different']} different)"
    )
    for reason, n in sorted(ev.set_aside.items()):
        print(f"  set aside, {reason}: {n}")
    refused = sum(1 for j in ev.judgments if j.refused)
    if refused:
        print(f"  the cheap model declined to answer: {refused} (the main model answers those)")
    print()
    different = by_label["different"]
    wrong = [j for j in different if j.reused]
    print(f"'different' pairs judged: {len(different)}")
    print(f"  reused -- wrong cache hits: {len(wrong)}, {_rate(len(wrong), len(different))}")
    same = by_label["same"]
    saved = [j for j in same if j.reused]
    print(f"'same' pairs judged: {len(same)}")
    print(f"  reused -- answered from the cache: {len(saved)}, {_rate(len(saved), len(same))}")
    if mocked:
        print("  (mock models: the cheap model reuses every offer, so these are upper bounds)")

    print()
    print(f"  {'kind':<27}{'label':<10}{'judged':>7}{'reused':>8}")
    kinds = Counter((j.pair.pair.kind, j.pair.pair.label) for j in judged)
    reused = Counter((j.pair.pair.kind, j.pair.pair.label) for j in judged if j.reused)
    order = {k: i for i, k in enumerate(KINDS)}
    for kind, label in sorted(kinds, key=lambda k: (order.get(k[0], len(order)), k)):
        print(f"  {kind:<27}{label:<10}{kinds[kind, label]:>7}{reused[kind, label]:>8}")

    if wrong:
        print()
        print("wrong cache hits")
        for j in sorted(wrong, key=lambda j: -j.pair.score):
            p = j.pair.pair
            print(f"  {j.pair.score:.3f} [{p.kind}] {_clip(p.a)} -> {_clip(p.b)}")

    labels = Counter(a.label or "none" for a in ev.answers.values())
    own = Counter(j.label or "none" for j in judged if not j.reused)
    print()
    print(
        "labels on the main model's answers: "
        + ", ".join(f"{k} {v}" for k, v in labels.most_common())
    )
    if own:
        print(
            "labels on the cheap model's own answers: "
            + ", ".join(f"{k} {v}" for k, v in own.most_common())
        )
    spend = ev.spend
    tiers = ", ".join(
        f"{t} {spend.calls[t]} calls ${spend.by_tier[t]:.4f}" for t in sorted(spend.calls)
    )
    limit = f" of ${spend.limit:.2f}" if spend.limit is not None else ""
    spent = (
        f"mock costs ${spend.spent:.4f}, nothing spent" if mocked else f"spent ${spend.spent:.4f}"
    )
    print(f"{spent}{limit}" + (f": {tiers}" if tiers else ""))
    if ev.errors:
        print(f"  {len(ev.errors)} calls failed; the first: {_clip(ev.errors[0], 120)}")
    if spend.skipped:
        print(f"  {spend.skipped} calls not made: they could have passed the budget")


def write_record(path: Path, ev: Evaluation, settings: dict) -> None:
    def pair_row(s: ScoredPair) -> dict:
        return {
            "a": s.pair.a,
            "b": s.pair.b,
            "label": s.pair.label,
            "kind": s.pair.kind,
            "similarity": round(s.score, 4),
        }

    record = {
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": settings,
        "answers": [asdict(a) for a in ev.answers.values()],
        "judgments": [
            pair_row(j.pair)
            | {
                "reused": j.reused,
                "refused": j.refused,
                "reply": j.text,
                "label": j.label,
                "cost_usd": j.cost_usd,
                "model": j.model,
            }
            for j in ev.judgments
        ],
        "set_aside": dict(ev.set_aside),
        "errors": ev.errors,
        "spent_usd": round(ev.spend.spent, 6),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"recorded {path}")


def load_answers(path: Path) -> dict[str, Answer]:
    """Answers from an earlier record, so a rerun does not pay for them again.

    Calls that failed are left out, so the rerun makes them again.
    """
    rows = json.loads(path.read_text())["answers"]
    return {row["prompt"]: Answer(**row) for row in rows if row["label"] != FAILED}


# --- entry point ---------------------------------------------------------------


def _live_tiers(settings):
    """The cheap and main tiers as the gateway builds them, and their client."""
    if not settings.anthropic_api_key:
        raise SystemExit("error: --live needs ANTHROPIC_API_KEY")
    from anthropic import AsyncAnthropic

    from app.tiers.anthropic_tier import AnthropicTier

    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    knobs = {
        TierName.HAIKU: (settings.haiku_effort, settings.haiku_thinking),
        TierName.SONNET: (settings.sonnet_effort, settings.sonnet_thinking),
    }

    def tier(name: TierName) -> Tier:
        if name not in knobs:
            raise SystemExit(f"error: --live measures Haiku and Sonnet, not {name.value}")
        effort, thinking = knobs[name]
        return AnthropicTier(
            name, client, max_tokens=settings.max_tokens, effort=effort, thinking=thinking
        )

    return tier(settings.cheap_tier), tier(settings.main_tier), client


async def run(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.reuse_eval",
        description="Measure how often the cheap model reuses a cached answer it should not.",
    )
    parser.add_argument("--pairs", nargs="+", type=Path, help="default: data/calibration/*.yaml")
    parser.add_argument("--medium", type=float, help="the medium cutoff (default: the gateway's)")
    parser.add_argument("--live", action="store_true", help="call the real models (paid)")
    parser.add_argument("--budget-usd", type=float, help="never spend more than this; needs --live")
    parser.add_argument("--limit", type=int, help="judge a random sample of this many offers")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--reuse-answers", type=Path, metavar="RECORD", help="answers already paid for"
    )
    parser.add_argument("--out", type=Path, help="where to record every call")
    parser.add_argument("--random-seed", type=int, default=1)
    args = parser.parse_args(argv)
    if args.live and not args.budget_usd:
        parser.error("--live needs --budget-usd")

    from app.config import get_settings
    from app.embedding import FastEmbedEmbedder

    settings = get_settings()
    medium = args.medium if args.medium is not None else settings.medium_cutoff
    try:
        pairs = load_pairs(args.pairs or sorted(DEFAULT_PAIRS_DIR.glob("*.yaml")))
    except (PairsError, OSError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    embedder = FastEmbedEmbedder(settings.embedding_model, cache_dir=settings.embedding_cache_dir)
    scored = score_pairs(pairs, embedder)
    offered = offered_pairs(
        scored, medium, lambda p: embedder.token_count(p) <= embedder.max_tokens
    )
    if args.limit is not None and args.limit < len(offered):
        keep = set(map(id, random.Random(args.random_seed).sample(offered, args.limit)))
        offered = [s for s in offered if id(s) in keep]

    if args.live:
        cheap, main, client = _live_tiers(settings)
    else:
        client = None
        cheap, main = (
            MockTier(settings.cheap_tier, latency_ms=0),
            MockTier(settings.main_tier, latency_ms=0),
        )
    print(
        f"{len(pairs)} pairs at medium cutoff {medium:.2f}; "
        + (f"{main.name.value} answers, {cheap.name.value} judges" if args.live else "mock models")
    )
    print_estimate(offered, settings.max_tokens, cheap.name, main.name)
    print()

    known = load_answers(args.reuse_answers) if args.reuse_answers else None
    spend = Spend(args.budget_usd if args.live else None)
    ev = await evaluate(
        offered,
        cheap=cheap,
        main=main,
        max_tokens=settings.max_tokens,
        spend=spend,
        concurrency=args.concurrency,
        known=known,
    )
    print_report(ev, mocked=not args.live)

    out = args.out
    if out is None and args.live:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = MEASUREMENTS_DIR / f"reuse-eval-{stamp}.json"
    if out is not None:
        write_record(
            out,
            ev,
            {
                "mode": "live" if args.live else "mock",
                "medium_cutoff": medium,
                "pairs": len(pairs),
                "cheap": cheap.name.value,
                "main": main.name.value,
                "max_tokens": settings.max_tokens,
                "haiku": [settings.haiku_effort, settings.haiku_thinking],
                "sonnet": [settings.sonnet_effort, settings.sonnet_thinking],
                "embedding_model": settings.embedding_model,
            },
        )
    if client is not None:
        await client.close()
    return 0


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
