"""Build a replay workload from the calibration pairs.

    python -m app.workload                   # every pair file -> data/replay/workload.jsonl
    python -m app.workload --sample 40       # 40 cached questions, for a cheaper live replay

The load driver replays it through the gateway and scores every answer:

    python load/driver.py --replay data/replay/workload.jsonl

Each line is one request:

    {"prompt": "Who is the author of Emma?", "question": "q7", "group": "g5",
     "role": "rewording", "kind": "paraphrase", "after": 12}

`question` is the ground truth: two requests share one exactly when the same
answer is right for both. A cached answer served to a request is a wrong
cache hit when it was written for a request with a different question.
`after` is the line the driver must see answered before it sends this one,
so the answer this request is meant to find is in the cache even when the
driver sends several requests at once. `group` is the first ask a request
belongs with: the pairs say how prompts in one group relate, and nothing
about prompts in different groups -- two cached questions may be the same
question in other words without any pair saying so. The driver judges an
answer served across groups by hand, not by question.

What goes in, from the pairs (a is cached, b arrives):
  first      each distinct `a`, the first time it is asked
  repeat     an `a` asked again, word for word or differing only in case and
             end punctuation: the gateway's exact-repeat band
  rewording  a `b` labelled same: it shares its `a`'s question
  trap       a `b` labelled different: a question of its own
  timely     a few built-in questions about the present or the asker, each
             asked twice; `expect` is the right freshness label. A live or
             personal answer must never come back from the cache; a dated
             one may.

The pairs over-represent near-misses on purpose -- they exist to test the
cache -- so this workload is a stress test of wrong cache hits, and the band
mix and savings a replay reports describe this mix of traffic, not anyone's
real traffic. To measure real traffic, replay a log of it: one JSON object
per line with at least `prompt` and `question`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.cache import normalize
from app.calibrate import DEFAULT_PAIRS_DIR, Pair, PairsError, load_pairs

DEFAULT_OUT = Path("data/replay/workload.jsonl")
DEFAULT_RANDOM_SEED = 1
# Followers of a first ask become eligible this many requests later, give or
# take, so a stream reads like traffic rather than a list of pairs.
DEFAULT_GAP = 8
# How many times a cached question is asked again word for word: 0 to 3,
# mostly 0 or 1.
REPEAT_WEIGHTS = (0.5, 0.3, 0.15, 0.05)

# Questions whose right answer depends on when, or who, asks. The mock
# imitates a model's label from keywords, and every one of these contains
# one, so mock mode labels them as a model should.
TIMELY: tuple[tuple[str, str], ...] = (
    ("What's the weather in Paris right now?", "live"),
    ("What is the price of Bitcoin today?", "live"),
    ("What time is it in Tokyo right now?", "live"),
    ("What are today's top news headlines?", "live"),
    ("What's the balance on my account?", "personal"),
    ("Where is my order?", "personal"),
    ("When is my appointment with the dentist?", "personal"),
    ("What is the latest version of Python?", "dated"),
    ("What is the newest iPhone model?", "dated"),
    ("What is the current version of Node.js?", "dated"),
)
TIMELY_ASKS = 2


@dataclass(frozen=True)
class Item:
    prompt: str
    role: str
    kind: str = ""
    expect: str | None = None

    @property
    def key(self) -> str:
        return normalize(self.prompt)


@dataclass
class Group:
    """A first ask, and the requests that come after it and depend on it."""

    first: Item
    followers: list[Item] = field(default_factory=list)


class _Questions:
    """Union-find over normalized prompts: a 'same' pair joins two prompts."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self._parent.setdefault(key, key)
        while self._parent[key] != key:
            self._parent[key] = self._parent[self._parent[key]]
            key = self._parent[key]
        return key

    def join(self, a: str, b: str) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self._parent[root_b] = root_a


def _repeat_text(prompt: str, n: int) -> str:
    """The prompt asked again, as people repeat themselves: an exact repeat to the gateway."""
    variants = (prompt, prompt.lower(), prompt.rstrip("?.! "))
    return variants[n % len(variants)]


def build_groups(
    pairs: Sequence[Pair], rng: random.Random, *, sample: int | None = None, timely: bool = True
) -> tuple[list[Group], _Questions]:
    by_a: dict[str, list[Pair]] = {}
    for pair in pairs:
        by_a.setdefault(normalize(pair.a), []).append(pair)
    keys = list(by_a)
    if sample is not None and sample < len(keys):
        chosen = set(rng.sample(keys, sample))
        keys = [k for k in keys if k in chosen]

    kept = [p for k in keys for p in by_a[k]]
    questions = _Questions()
    for pair in kept:
        questions.find(normalize(pair.a))
        questions.find(normalize(pair.b))
        if pair.label == "same":
            questions.join(normalize(pair.a), normalize(pair.b))
    for pair in kept:
        if pair.label == "different" and questions.find(normalize(pair.a)) == questions.find(
            normalize(pair.b)
        ):
            raise PairsError(
                f"{pair.where}: labelled different, but 'same' pairs join "
                f"{pair.a!r} and {pair.b!r} into one question"
            )

    # Each distinct prompt is asked once as itself; a `b` that is also some
    # pair's `a` is asked as that first ask.
    seen = set(keys)
    groups: list[Group] = []
    for key in keys:
        group = Group(Item(by_a[key][0].a, "first"))
        for pair in by_a[key]:
            b = normalize(pair.b)
            if b in seen:
                continue
            seen.add(b)
            role = "rewording" if pair.label == "same" else "trap"
            group.followers.append(Item(pair.b, role, pair.kind))
        repeats = rng.choices(range(len(REPEAT_WEIGHTS)), weights=REPEAT_WEIGHTS)[0]
        group.followers += [
            Item(_repeat_text(group.first.prompt, n), "repeat") for n in range(repeats)
        ]
        groups.append(group)

    if timely:
        for prompt, label in TIMELY:
            if normalize(prompt) in seen:
                continue
            seen.add(normalize(prompt))
            questions.find(normalize(prompt))
            item = Item(prompt, "timely", label, expect=label)
            groups.append(Group(item, [item] * (TIMELY_ASKS - 1)))
    return groups, questions


def layout(
    groups: Sequence[Group], rng: random.Random, gap: int = DEFAULT_GAP
) -> list[tuple[Item, int | None]]:
    """Interleave first asks and their followers; each follower names its first ask's line."""
    pending = list(groups)
    rng.shuffle(pending)
    waiting: list[tuple[int, int, Item, int]] = []  # (eligible at, tiebreak, item, first's line)
    followers_left = sum(len(g.followers) for g in groups)
    out: list[tuple[Item, int | None]] = []
    tiebreak = 0
    while pending or waiting:
        line = len(out)
        ready = [w for w in waiting if w[0] <= line]
        follow = bool(ready) and (
            not pending or rng.random() < followers_left / (followers_left + len(pending))
        )
        if follow:
            chosen = rng.choice(ready)
        elif pending:
            group = pending.pop(0)
            out.append((group.first, None))
            for item in group.followers:
                waiting.append((line + gap + rng.randint(0, 3 * gap), tiebreak, item, line))
                tiebreak += 1
            continue
        else:
            chosen = min(waiting)
        waiting.remove(chosen)
        followers_left -= 1
        out.append((chosen[2], chosen[3]))
    return out


def build(
    pairs: Sequence[Pair],
    *,
    random_seed: int = DEFAULT_RANDOM_SEED,
    sample: int | None = None,
    gap: int = DEFAULT_GAP,
    timely: bool = True,
) -> list[dict]:
    rng = random.Random(random_seed)
    groups, questions = build_groups(pairs, rng, sample=sample, timely=timely)
    names: dict[str, str] = {}
    group_of: dict[int, str] = {}
    lines = []
    for item, after in layout(groups, rng, gap):
        root = questions.find(item.key)
        names.setdefault(root, f"q{len(names) + 1}")
        first = len(lines) if after is None else after
        group = group_of.setdefault(first, f"g{len(group_of) + 1}")
        line: dict = {
            "prompt": item.prompt,
            "question": names[root],
            "group": group,
            "role": item.role,
        }
        if item.kind:
            line["kind"] = item.kind
        if item.expect:
            line["expect"] = item.expect
        if after is not None:
            line["after"] = after
        lines.append(line)
    return lines


def write(lines: Sequence[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def describe(lines: Sequence[dict]) -> str:
    roles = Counter(line["role"] for line in lines)
    order = ("first", "repeat", "rewording", "trap", "timely")
    parts = ", ".join(f"{roles[r]} {r}" for r in order if roles[r])
    return f"{len(lines)} requests, {len({line['question'] for line in lines})} questions: {parts}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.workload", description="Build a replay workload from the pair files."
    )
    parser.add_argument("--pairs", nargs="+", type=Path, help="default: data/calibration/*.yaml")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sample", type=int, help="use this many cached questions, at random")
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--gap", type=int, default=DEFAULT_GAP)
    parser.add_argument("--no-timely", action="store_true", help="leave out the timely questions")
    args = parser.parse_args(argv)

    paths = args.pairs or sorted(DEFAULT_PAIRS_DIR.glob("*.yaml"))
    try:
        pairs = load_pairs(paths)
        lines = build(
            pairs,
            random_seed=args.random_seed,
            sample=args.sample,
            gap=args.gap,
            timely=not args.no_timely,
        )
    except (PairsError, OSError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write(lines, args.out)
    print(f"{args.out}: {describe(lines)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
