"""Score labelled prompt pairs with the embedding model, and suggest the medium cutoff.

    python -m app.calibrate                        # every pair in data/calibration/*.yaml
    python -m app.calibrate --pair "a" "b"         # your own pair, against that cutoff
    python -m app.calibrate --medium 0.85          # see what a different cutoff would do
    python -m app.calibrate --serve-at 0.97 0.99   # what serving on similarity would serve
    python -m app.calibrate --bench                # also time one-prompt embeddings

A pair (a, b) reads as "a is cached, b just arrived". Its label says whether
the cached answer to a would be a correct, complete answer to b ('same') or
not ('different').

Similarity sets one cutoff, the medium one. At or above it, the cheap model
answers b with a and its answer in front of it, and may return that answer as
it stands; below it, the main model answers. A mistake here costs money or
some quality, not correctness -- the cheap model still decides whether the
cached answer fits -- so the cutoff sits under the lowest-scoring 'same' pair,
minus a margin, and every rewording in the set reaches the cheap model.

Serving a cached answer on similarity alone would be the cheaper design, and
this script also shows why it is not the one used: on these pairs, some
questions that need a different answer score as high as any rewording, so
every cutoff that serves rewordings also serves wrong answers. The high band
is therefore an exact repeat, which needs no score at all.

The set is small and hand-written. What it suggests is a starting point to
read alongside the table, not a measured error rate.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.cache import normalize
from app.embedding import DEFAULT_MODEL, Embedder, similarity
from app.routing import Band, Guard, blocking_guard, choose_band

DEFAULT_PAIRS_DIR = Path("data/calibration")
DEFAULT_CACHE_DIR = os.getenv("EMBEDDING_CACHE_DIR", "models/fastembed")
DEFAULT_MARGIN = 0.02
# Cutoffs for the "serving on similarity alone" comparison, unless --serve-at.
DEFAULT_SERVE_AT = (0.90, 0.95, 0.97, 0.99)
LABELS = ("same", "different")

# What each kind of pair tests. Pairs may use other kinds; these are the ones
# the shipped set uses, in the order the report lists them.
KINDS: dict[str, str] = {
    "paraphrase": "same question, different wording",
    "paraphrase_reordered": "same question, same words in another order",
    "paraphrase_digits": "same question, a number in digits on one side only",
    "shared_context_paraphrase": "same pasted context, same question reworded",
    "entity_swap": "same question about a different thing",
    "number_swap": "same question with a different number",
    "direction_swap": "same question the other way round",
    "antonym": "one word flipped to its opposite",
    "intent_shift": "same subject, different question",
    "constraint_change": "same request with a requirement added or changed",
    "shared_context": "same pasted context, different question",
    "unrelated": "nothing in common",
}


class PairsError(ValueError):
    """A pairs file is malformed."""


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    label: str
    kind: str
    where: str = ""  # file and position, for error messages


@dataclass(frozen=True)
class ScoredPair:
    pair: Pair
    score: float
    # The guard that keeps the cheap model from being offered a's answer as
    # b's, if any.
    guard: Guard | None


@dataclass(frozen=True)
class Suggestion:
    # None when the set has no 'same' pairs to set it from.
    medium: float | None
    medium_set_by: ScoredPair | None
    # The lowest cutoff at which serving cached answers on similarity alone,
    # with the guards, would have served no wrong answer on this set. None when
    # no cutoff up to 1 would, or when no 'different' pair gets past the guards
    # to bound it -- serve_set_by tells the two apart.
    serve_at: float | None
    serve_set_by: ScoredPair | None
    margin: float


def load_pairs(paths: Iterable[Path]) -> list[Pair]:
    pairs: list[Pair] = []
    seen: dict[frozenset[str], str] = {}
    for path in paths:
        entries = yaml.safe_load(Path(path).read_text()) or []
        if not isinstance(entries, list):
            raise PairsError(f"{path}: expected a list of pairs")
        for i, entry in enumerate(entries, start=1):
            where = f"{path} pair {i}"
            if not isinstance(entry, dict):
                raise PairsError(f"{where}: expected a mapping with a, b, label and kind")
            missing = [key for key in ("a", "b", "label", "kind") if not entry.get(key)]
            if missing:
                raise PairsError(f"{where}: missing {', '.join(missing)}")
            a, b, label, kind = (str(entry[key]).strip() for key in ("a", "b", "label", "kind"))
            if label not in LABELS:
                raise PairsError(f"{where}: label must be one of {LABELS}, got {label!r}")
            # The gateway's own rule for an exact repeat, so a pair this file
            # accepts is one the gateway would actually compare by similarity.
            if normalize(a) == normalize(b):
                raise PairsError(
                    f"{where}: a and b are the same prompt -- an exact repeat is served "
                    "from the cache without a similarity score"
                )
            key = frozenset({normalize(a), normalize(b)})
            if key in seen:
                raise PairsError(f"{where}: repeats {seen[key]}")
            seen[key] = where
            pairs.append(Pair(a=a, b=b, label=label, kind=kind, where=where))
    return pairs


def score_pairs(pairs: Sequence[Pair], embedder: Embedder) -> list[ScoredPair]:
    texts = sorted({p.a for p in pairs} | {p.b for p in pairs})
    vectors = dict(zip(texts, embedder.embed(texts), strict=True))
    return [
        ScoredPair(p, similarity(vectors[p.a], vectors[p.b]), blocking_guard(p.b, p.a))
        for p in pairs
    ]


# Rounded outward to two places, after shaving float noise: 0.97 * 100 is
# 96.99999999999999, which must not floor to 0.96.
def _ceil2(x: float) -> float:
    return math.ceil(round(x * 100, 6)) / 100


def _floor2(x: float) -> float:
    return math.floor(round(x * 100, 6)) / 100


def suggest(scored: Sequence[ScoredPair], margin: float = DEFAULT_MARGIN) -> Suggestion:
    same = [s for s in scored if s.pair.label == "same"]
    unguarded = [s for s in scored if s.pair.label == "different" and s.guard is None]

    medium_set_by = min(same, key=lambda s: s.score, default=None)
    medium = None
    if medium_set_by is not None:
        medium = max(0.0, _floor2(medium_set_by.score - margin))

    serve_set_by = max(unguarded, key=lambda s: s.score, default=None)
    serve_at = None
    if serve_set_by is not None:
        candidate = _ceil2(serve_set_by.score + margin)
        serve_at = candidate if candidate <= 1.0 else None

    return Suggestion(medium, medium_set_by, serve_at, serve_set_by, margin)


def band_of(s: ScoredPair, medium: float) -> Band:
    return choose_band(s.score, s.pair.b, s.pair.a, medium).band


@dataclass(frozen=True)
class Served:
    """What serving cached answers on similarity alone would serve at one cutoff."""

    cutoff: float
    right: list[ScoredPair]
    wrong: list[ScoredPair]


def served_at(scored: Sequence[ScoredPair], cutoff: float) -> Served:
    # With the guards: the strongest form of the similarity-only design.
    served = [s for s in scored if s.score >= cutoff and s.guard is None]
    return Served(
        cutoff,
        right=[s for s in served if s.pair.label == "same"],
        wrong=[s for s in served if s.pair.label == "different"],
    )


# --- report ------------------------------------------------------------------


def _clip(text: str, width: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _describe(s: ScoredPair, width: int = 60) -> str:
    return f"[{s.pair.kind}] {_clip(s.pair.a, width)} -> {_clip(s.pair.b, width)}"


def _outcome(s: ScoredPair, medium: float) -> str:
    """What the gateway does with b, given a is cached."""
    if band_of(s, medium) is Band.LOW:
        return "main"
    return "answer" if s.guard else "offer"


def print_table(scored: Sequence[ScoredPair], medium: float) -> None:
    fixed = 6 + 2 + 9 + 2 + 25 + 2 + 10 + 2 + 6 + 2 + 4
    width = max(24, (shutil.get_terminal_size((160, 24)).columns - fixed) // 2)
    print(f"{'score':>6}  {'label':<9}  {'kind':<25}  {'guard':<10}  {'route':<6}  cached -> new")
    for s in sorted(scored, key=lambda s: s.score, reverse=True):
        guard = s.guard.name.lower() if s.guard else ""
        print(
            f"{s.score:6.3f}  {s.pair.label:<9}  {s.pair.kind:<25}  {guard:<10}  "
            f"{_outcome(s, medium):<6}  "
            f"{_clip(s.pair.a, width)} -> {_clip(s.pair.b, width)}"
        )
    print()
    print(
        "  route: offer   cheap model, offered the cached answer: it returns it or writes its own"
    )
    print("         answer  cheap model, writes its own: a guard withheld the cached answer")
    print("         main    below the medium cutoff: the main model answers")


def print_summary(
    scored: Sequence[ScoredPair], suggestion: Suggestion, medium: float, overridden: bool
) -> None:
    same = [s for s in scored if s.pair.label == "same"]
    different = [s for s in scored if s.pair.label == "different"]
    outcomes = {id(s): _outcome(s, medium) for s in scored}

    def count(group: Sequence[ScoredPair], outcome: str) -> int:
        return sum(1 for s in group if outcomes[id(s)] == outcome)

    print()
    print(
        f"Medium cutoff (margin {suggestion.margin:.2f}, from {len(scored)} pairs: "
        f"{len(same)} same, {len(different)} different)"
    )
    if overridden:
        print(f"  using {medium:.2f}; the set suggests {suggestion.medium}")
    print()
    print(f"  medium  {medium:<6.2f} cheap model at or above this, main model below")
    low = suggestion.medium_set_by
    if low is not None:
        print(f"          lowest-scoring 'same' pair: {low.score:.3f}")
        print(f"            {_describe(low)}")
    print(
        f"          rewordings that reach the cheap model: {len(same) - count(same, 'main')} "
        f"of {len(same)} (offered the cached answer: {count(same, 'offer')})"
    )
    print(f"          rewordings that fall to the main model: {count(same, 'main')}")
    print(
        f"          'different' pairs that reach the cheap model: "
        f"{len(different) - count(different, 'main')} of {len(different)}"
    )
    offered_wrong = [s for s in different if outcomes[id(s)] == "offer"]
    print(
        f"            offered the cached answer, which the cheap model must turn down: "
        f"{len(offered_wrong)}"
    )
    print(f"            cached answer withheld by a guard: {count(different, 'answer')}")


def print_similarity_only(
    scored: Sequence[ScoredPair], suggestion: Suggestion, cutoffs: Sequence[float]
) -> None:
    same = [s for s in scored if s.pair.label == "same"]
    different = [s for s in scored if s.pair.label == "different"]

    print()
    print("Serving cached answers on similarity alone, with the guards (not what the gateway does)")
    top = suggestion.serve_set_by
    if top is None:
        print("  no 'different' pair gets past the guards, so nothing here bounds a cutoff")
    elif suggestion.serve_at is None:
        print(
            f"  no cutoff serves rewordings without wrong answers: the highest 'different' "
            f"pair the guards miss scores {top.score:.3f}"
        )
        print(f"    {_describe(top)}")
    else:
        print(
            f"  the lowest cutoff with no wrong answer on this set is {suggestion.serve_at:.2f}, "
            f"set by {top.score:.3f}"
        )
        print(f"    {_describe(top)}")
    print()
    print(f"  {'cutoff':>6}  {'rewordings served':>18}  {'wrong answers served':>21}")
    for cutoff in cutoffs:
        result = served_at(scored, cutoff)
        print(
            f"  {cutoff:>6.2f}  {len(result.right):>11} of {len(same):<4}  "
            f"{len(result.wrong):>14} of {len(different)}"
        )
    worst = served_at(scored, min(cutoffs)).wrong if cutoffs else []
    if worst:
        print()
        print(f"  wrong answers served at {min(cutoffs):.2f}:")
        for s in sorted(worst, key=lambda s: s.score, reverse=True):
            print(f"    {s.score:.3f} {_describe(s, 50)}")
    print()
    print("  So the high band is an exact repeat, and whether a cached answer fits a")
    print("  reworded question is the cheap model's call.")


def print_kinds(scored: Sequence[ScoredPair], medium: float) -> None:
    by_kind: dict[str, list[ScoredPair]] = {}
    for s in scored:
        by_kind.setdefault(s.pair.kind, []).append(s)
    order = [k for k in KINDS if k in by_kind] + sorted(k for k in by_kind if k not in KINDS)

    print()
    print("Where each kind lands")
    print(f"  {'kind':<26}{'label':<10}{'pairs':>5}{'offer':>7}{'answer':>8}{'main':>6}   scores")
    for kind in order:
        group = by_kind[kind]
        counts = Counter(_outcome(s, medium) for s in group)
        labels = "/".join(sorted({s.pair.label for s in group}))
        lo = min(s.score for s in group)
        hi = max(s.score for s in group)
        print(
            f"  {kind:<26}{labels:<10}{len(group):>5}{counts['offer']:>7}"
            f"{counts['answer']:>8}{counts['main']:>6}   {lo:.3f}-{hi:.3f}"
        )
    print()
    for kind in order:
        if kind in KINDS:
            print(f"  {kind:<26}{KINDS[kind]}")


def print_bench(embedder: Embedder, texts: Sequence[str], threads: int | None) -> None:
    for text in texts[:5]:  # warm-up: the first calls pay for lazy allocation
        embedder.embed([text])
    timings = []
    for text in texts:
        started = time.perf_counter()
        embedder.embed([text])
        timings.append((time.perf_counter() - started) * 1000)
    timings.sort()
    p95 = timings[int(0.95 * (len(timings) - 1))]
    print()
    print(
        f"Embedding one prompt at a time ({len(timings)} prompts, "
        f"threads={threads if threads is not None else 'onnxruntime default'}): "
        f"p50 {statistics.median(timings):.1f} ms, p95 {p95:.1f} ms, max {timings[-1]:.1f} ms"
    )


def print_adhoc(pairs: Sequence[tuple[str, str]], embedder: Embedder, medium: float) -> None:
    print(f"Medium cutoff: {medium:.2f}")
    for cached, new in pairs:
        print()
        print(f"  cached: {_clip(cached, 100)}")
        print(f"  new:    {_clip(new, 100)}")
        if normalize(cached) == normalize(new):
            print("  exact repeat -> high: the cached answer, with no model call")
            continue
        tokens = max(embedder.token_count(cached), embedder.token_count(new))
        if tokens > embedder.max_tokens:
            print(
                f"  {tokens} tokens, over the model's {embedder.max_tokens}: the gateway does "
                "not compare a prompt this long, and the main model answers it"
            )
            continue
        va, vb = embedder.embed([cached, new])
        decision = choose_band(similarity(va, vb), new, cached, medium)
        print(f"  score {decision.similarity:.3f} -> {decision.band.value}: {decision.reason}")
        if decision.band is Band.MEDIUM and decision.guard is None:
            print("  the cheap model is offered the cached answer, and decides whether it fits")


# --- entry point -------------------------------------------------------------


def _similarity_arg(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {value}")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.calibrate",
        description="Score labelled prompt pairs and suggest the semantic cache's medium cutoff.",
    )
    parser.add_argument(
        "--pairs", nargs="+", type=Path, help="pair files (default: data/calibration/*.yaml)"
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        default=[],
        metavar=("CACHED", "NEW"),
        help="score your own pair instead of printing the table; repeatable",
    )
    parser.add_argument("--medium", type=_similarity_arg, help="use this medium cutoff instead")
    parser.add_argument(
        "--serve-at",
        nargs="+",
        type=_similarity_arg,
        metavar="CUTOFF",
        help="cutoffs for the serving-on-similarity comparison "
        f"(default: {' '.join(f'{c:.2f}' for c in DEFAULT_SERVE_AT)})",
    )
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--bench", action="store_true", help="also time one-prompt embeddings")
    parser.add_argument("--threads", type=int, help="onnxruntime threads (default: all cores)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="where the model is kept")
    args = parser.parse_args(argv)

    paths = args.pairs or sorted(DEFAULT_PAIRS_DIR.glob("*.yaml"))
    if not paths:
        print(f"error: no pair files in {DEFAULT_PAIRS_DIR}", file=sys.stderr)
        return 2
    try:
        pairs = load_pairs(paths)
    except (PairsError, OSError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    from app.embedding import FastEmbedEmbedder

    started = time.perf_counter()
    embedder = FastEmbedEmbedder(args.model, cache_dir=args.cache_dir, threads=args.threads)
    print(
        f"{embedder.model_id}: {embedder.dim} dimensions, {embedder.max_tokens}-token window, "
        f"loaded in {time.perf_counter() - started:.1f}s"
    )

    scored = score_pairs(pairs, embedder)
    suggestion = suggest(scored, args.margin)
    medium = args.medium if args.medium is not None else suggestion.medium
    if medium is None:
        print("error: no 'same' pairs, so there is no medium cutoff to suggest", file=sys.stderr)
        return 2

    if args.pair:
        print_adhoc(args.pair, embedder, medium)
    else:
        print()
        print_table(scored, medium)
        print_summary(scored, suggestion, medium, overridden=args.medium is not None)
        print_similarity_only(scored, suggestion, sorted(args.serve_at or DEFAULT_SERVE_AT))
        print_kinds(scored, medium)
    if args.bench:
        print_bench(embedder, sorted({p.a for p in pairs} | {p.b for p in pairs}), args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
