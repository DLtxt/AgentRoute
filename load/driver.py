"""Load driver and replay benchmark for the gateway. Needs nothing but httpx.

    python load/driver.py --duration 20 --concurrency 12             # load: new questions
    python load/driver.py --duration 20 --concurrency 12 --shape mix
    python load/driver.py --replay data/replay/workload.jsonl        # measure the cache

Load sends synthetic prompts for a fixed time and reports throughput, latency
and failures: what autoscaling, the balancer comparison and the replica-kill
check need. While it runs, stop a replica (`docker stop ai-router-gateway-2`)
and watch the failure count stay at zero. Shapes, by where the gateway sends
them:

  new      a new question every time: the main model (default)
  similar  one question with a new number each time: the cheap model
  repeat   a fixed set asked over and over: the cache, after the first pass
  mix      60% repeat, 25% similar, 15% new: a spread of request durations,
           which is what tells least-connections from round-robin

The band each request actually took is counted from the responses and
printed with the results. `new` holds for long runs, not forever: with 3,000
earlier prompts cached, 2-4% of new ones land close enough to one of them to
go to the cheap model.

Replay sends a workload in order -- app.workload builds one from the
calibration pairs, and any JSONL with `prompt` and `question` works -- then
scores the answers against the workload's ground truth:

  bands             how many requests each band took
  wrong cache hits  answers served from the cache that were written for a
                    different question, or that answer a live or personal
                    question, which the cache should never answer at all.
                    When the workload groups its requests, an answer served
                    across groups is listed to check by hand instead: the
                    ground truth only relates requests within a group
  cost              what the gateway spent, against the main model answering
                    everything (each response carries both)

A replay needs a cache with nothing from earlier runs in it -- `make down`,
then `MOCK_TIERS=true make up` -- or answers cached before it started cannot
be traced to a question.

Money: before sending anything, the driver asks the gateway (or the
balancer) whether it calls real models. If it does, the driver refuses to
start without --allow-live and --budget-usd, and stops sending once the
responses' costs reach the budget.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

SHAPES = ("new", "similar", "repeat", "mix")
MIX_WEIGHTS = {"repeat": 0.6, "similar": 0.25, "new": 0.15}
BANDS = ("high", "medium", "low")
REPLAY_ROLES = ("first", "repeat", "rewording", "trap", "timely")
NEVER_CACHED = ("live", "personal")

# Asked over and over by the `repeat` shape. None mentions the present or the
# asker, so the mock labels every answer lasting and the cache keeps it.
REPEATED = (
    "What is the capital of Japan?",
    "How many ounces are in a pound?",
    "What does HTTP status 404 mean?",
    "How do I reverse a list in Python?",
    "Who painted the Mona Lisa?",
    "What is the boiling point of water in Fahrenheit?",
    "How many continents are there?",
    "What is photosynthesis?",
    "How do I center a div in CSS?",
    "What is the speed of light?",
    "Who wrote Pride and Prejudice?",
    "What is the square root of 144?",
)
# The `similar` shape: one question, a new number each time. Measured with
# the gateway's embedding model, every one is similar enough to the others to
# go to the cheap model, and the number check withholds the cached answer.
SIMILAR = "Convert {n} miles to kilometers, and show the formula you used."
# The `new` shape: three made-up words. Real words, even at random, look
# alike to the embedding model; made-up ones do not.
_CONSONANTS, _VOWELS = "bdfgklmnprstvz", "aeiou"


def made_up_word(rng: random.Random) -> str:
    return "".join(rng.choice(_CONSONANTS) + rng.choice(_VOWELS) for _ in range(rng.randint(2, 4)))


def prompt_for(shape: str, rng: random.Random) -> tuple[str, str]:
    """A prompt of this shape, and the shape it is (mix picks one)."""
    if shape == "mix":
        shape = rng.choices(list(MIX_WEIGHTS), weights=list(MIX_WEIGHTS.values()))[0]
    if shape == "repeat":
        return shape, rng.choice(REPEATED)
    if shape == "similar":
        return shape, SIMILAR.format(n=rng.randint(1, 99_999))
    return "new", " ".join(made_up_word(rng) for _ in range(3))


# --- money ---------------------------------------------------------------------


@dataclass
class Budget:
    """Stops the sending when real money would be spent unasked, or past the limit."""

    limit: float | None
    allow_live: bool
    spent: float = 0.0
    stopped: str | None = None

    @property
    def go(self) -> bool:
        return self.stopped is None

    def charge(self, body: dict) -> None:
        if body.get("mocked") is False and not self.allow_live and self.go:
            self.stopped = "the gateway answered with a real model; rerun with --allow-live"
        self.spent += float(body.get("cost_usd") or 0.0)
        if self.limit is not None and self.spent >= self.limit and self.go:
            self.stopped = f"the budget: ${self.spent:.4f} spent of ${self.limit:.2f}"


async def gateway_modes(client: httpx.AsyncClient, host: str) -> list[str] | None:
    """What /readyz says: ["mock"], ["live"], both from a mixed set of replicas, or None."""
    try:
        body = (await client.get(f"{host}/readyz", timeout=5.0)).json()
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(body, dict):
        return None
    if isinstance(body.get("modes"), list) and body["modes"]:  # the balancer
        return sorted(m for m in body["modes"] if m in ("mock", "live"))
    if body.get("mode") in ("mock", "live"):  # one gateway
        return [body["mode"]]
    return None


# --- sending -------------------------------------------------------------------


@dataclass
class Outcome:
    latency_ms: float
    body: dict | None = None  # the response, when it was a 200
    status: int | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.body is not None


async def send(client: httpx.AsyncClient, url: str, prompt: str, timeout: float) -> Outcome:
    started = time.perf_counter()
    try:
        r = await client.post(url, json={"prompt": prompt}, timeout=timeout)
    except httpx.HTTPError as exc:
        return Outcome((time.perf_counter() - started) * 1000, error=type(exc).__name__)
    elapsed = (time.perf_counter() - started) * 1000
    if r.status_code != 200:
        return Outcome(elapsed, status=r.status_code)
    try:
        return Outcome(elapsed, body=r.json(), status=200)
    except ValueError:
        return Outcome(elapsed, status=r.status_code, error="invalid JSON")


@dataclass
class LoadResult:
    outcomes: list[Outcome] = field(default_factory=list)
    shapes: Counter = field(default_factory=Counter)
    bands: dict[str, Counter] = field(default_factory=dict)  # by shape
    elapsed: float = 0.0


async def run_load(
    client: httpx.AsyncClient,
    host: str,
    *,
    duration: float,
    concurrency: int,
    shape: str,
    budget: Budget,
    rng: random.Random,
) -> LoadResult:
    result = LoadResult()
    deadline = time.monotonic() + duration
    started = time.monotonic()

    async def worker() -> None:
        while time.monotonic() < deadline and budget.go:
            used, prompt = prompt_for(shape, rng)
            outcome = await send(client, f"{host}/query", prompt, timeout=30.0)
            result.outcomes.append(outcome)
            result.shapes[used] += 1
            if outcome.ok:
                result.bands.setdefault(used, Counter())[outcome.body.get("band")] += 1
                budget.charge(outcome.body)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    result.elapsed = time.monotonic() - started
    return result


def read_workload(path: Path) -> list[dict]:
    lines = []
    for n, raw in enumerate(path.read_text().splitlines(), start=1):
        if not raw.strip():
            continue
        line = json.loads(raw)
        if not isinstance(line, dict) or not line.get("prompt") or not line.get("question"):
            raise ValueError(f"{path} line {n}: needs a prompt and a question")
        after = line.get("after")
        if after is not None and not (isinstance(after, int) and 0 <= after < len(lines)):
            raise ValueError(f"{path} line {n}: `after` must name an earlier request")
        lines.append(line)
    return lines


async def run_replay(
    client: httpx.AsyncClient,
    host: str,
    lines: Sequence[dict],
    *,
    concurrency: int,
    budget: Budget,
) -> tuple[list[Outcome | None], float]:
    """Send every line in order, each after the line it depends on is answered."""
    outcomes: list[Outcome | None] = [None] * len(lines)
    answered = [asyncio.Event() for _ in lines]
    upcoming = iter(range(len(lines)))
    started = time.monotonic()

    async def worker() -> None:
        for i in upcoming:
            after = lines[i].get("after")
            if after is not None:
                await answered[after].wait()
            if budget.go:
                outcomes[i] = await send(client, f"{host}/query", lines[i]["prompt"], 120.0)
                if outcomes[i].ok:
                    budget.charge(outcomes[i].body)
            answered[i].set()

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return outcomes, time.monotonic() - started


# --- scoring -------------------------------------------------------------------


@dataclass
class Wrong:
    line: dict
    why: str


@dataclass
class Score:
    sent: int = 0
    ok: int = 0
    bands: Counter = field(default_factory=Counter)
    from_cache: int = 0
    exact_repeats: int = 0
    reused: int = 0
    wrong: list[Wrong] = field(default_factory=list)
    unjudged: list[Wrong] = field(default_factory=list)  # served across groups
    untraced: int = 0
    by_role: dict[str, Counter] = field(default_factory=dict)
    labels: Counter = field(default_factory=Counter)  # on answers written for this request
    timely: list[tuple[dict, str | None]] = field(default_factory=list)  # (line, label given)
    latency: dict[str, list[float]] = field(default_factory=dict)  # by band
    cost: float = 0.0
    baseline: float | None = 0.0
    mocked: set = field(default_factory=set)


def score(lines: Sequence[dict], outcomes: Sequence[Outcome | None]) -> Score:
    s = Score()
    # Who each answer was written for. Identical answers to different
    # questions are each right for all of them.
    written_for: dict[str, list[dict]] = {}
    for line, outcome in zip(lines, outcomes, strict=True):
        if outcome is not None and outcome.ok and not outcome.body.get("cached"):
            written_for.setdefault(outcome.body.get("response", ""), []).append(line)

    for line, outcome in zip(lines, outcomes, strict=True):
        if outcome is None:
            continue
        s.sent += 1
        role = s.by_role.setdefault(line.get("role", "other"), Counter())
        role["requests"] += 1
        if not outcome.ok:
            role["failed"] += 1
            continue
        body = outcome.body
        s.ok += 1
        s.mocked.add(body.get("mocked"))
        band = body.get("band", "?")
        s.bands[band] += 1
        role[band] += 1
        s.latency.setdefault(band, []).append(outcome.latency_ms)
        s.cost += float(body.get("cost_usd") or 0.0)
        if s.baseline is not None and "main_model_cost_usd" in body:
            s.baseline += float(body["main_model_cost_usd"])
        else:
            s.baseline = None
        if not body.get("cached"):
            s.labels[body.get("freshness") or "none"] += 1
            if line.get("expect"):
                s.timely.append((line, body.get("freshness")))
            continue

        s.from_cache += 1
        role["from cache"] += 1
        if band == "high":
            s.exact_repeats += 1
        if body.get("reused"):
            s.reused += 1
        sources = written_for.get(body.get("response", ""))
        if line.get("expect") in NEVER_CACHED:
            why = f"a {line['expect']} question, answered from the cache"
        elif not sources:
            s.untraced += 1
            continue
        elif line["question"] in {src["question"] for src in sources}:
            continue
        elif "group" in line and all(
            src.get("group") not in (None, line["group"]) for src in sources
        ):
            s.unjudged.append(Wrong(line, f"got the answer to: {sources[0]['prompt']}"))
            role["unjudged"] += 1
            continue
        else:
            why = f"got the answer to: {sources[0]['prompt']}"
        s.wrong.append(Wrong(line, why))
        role["wrong"] += 1
    return s


# --- reports -------------------------------------------------------------------


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(int(len(ordered) * p / 100), len(ordered) - 1)]


def _pct(part: float, whole: float) -> str:
    return f"{part / whole:.1%}" if whole else "-"


def _clip(text: str, width: int = 70) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def describe_mode(mocked: set) -> str:
    if mocked == {True}:
        return "mock models: costs are estimates, and the cheap model reuses every offer"
    if mocked == {False}:
        return "real models: costs are charges"
    return "mode not reported" if mocked <= {None} else "a mix of mock and real models"


def print_common(outcomes: Sequence[Outcome], elapsed: float) -> None:
    done = [o for o in outcomes if o is not None]
    failed = [o for o in done if not o.ok]
    print(f"requests    {len(done)}  ({len(done) / elapsed:.1f}/s over {elapsed:.1f}s)")
    print(f"ok          {len(done) - len(failed)}")
    print(f"failed      {len(failed)}")
    statuses = Counter(o.status for o in failed if o.status)
    errors = Counter(o.error for o in failed if o.error)
    if statuses:
        print(f"  statuses  {dict(statuses)}")
    if errors:
        print(f"  errors    {dict(errors)}")
    latencies = [o.latency_ms for o in done if o.ok]
    print(
        f"latency     p50 {percentile(latencies, 50):.0f}ms  "
        f"p95 {percentile(latencies, 95):.0f}ms  p99 {percentile(latencies, 99):.0f}ms"
    )


def print_load(result: LoadResult, shape: str, budget: Budget) -> None:
    bodies = [o.body for o in result.outcomes if o.ok]
    print(f"shape       {shape}; {describe_mode({b.get('mocked') for b in bodies})}")
    print_common(result.outcomes, result.elapsed)
    bands = Counter(b.get("band") for b in bodies)
    print("bands       " + "  ".join(f"{band} {bands[band]}" for band in BANDS))
    if shape == "mix":
        for s in MIX_WEIGHTS:
            got = result.bands.get(s, Counter())
            print(
                f"  {s:<9} {result.shapes[s]:>5} sent: "
                + "  ".join(f"{band} {got[band]}" for band in BANDS)
            )
    if budget.stopped:
        print(f"stopped     {budget.stopped}")


def print_replay(path: str, lines: Sequence[dict], outcomes, elapsed: float, budget) -> Score:
    s = score(lines, outcomes)
    questions = len({line["question"] for line in lines})
    print(f"replay      {path}: {len(lines)} requests, {questions} questions")
    print(f"mode        {describe_mode(s.mocked)}")
    print_common([o for o in outcomes if o is not None], elapsed)
    if s.sent < len(lines):
        print(f"stopped     after {s.sent} of {len(lines)}: {budget.stopped}")
    print()
    print("bands       " + "  ".join(f"{b} {s.bands[b]} ({_pct(s.bands[b], s.ok)})" for b in BANDS))
    print(
        "latency     "
        + "  ".join(
            f"{b} p50 {percentile(s.latency[b], 50):.0f}ms p95 {percentile(s.latency[b], 95):.0f}ms"
            for b in BANDS
            if s.latency.get(b)
        )
    )
    print(
        f"from cache  {s.from_cache} ({_pct(s.from_cache, s.ok)}): {s.exact_repeats} exact "
        f"repeats, {s.reused} reused by the cheap model"
    )
    print(f"wrong hits  {len(s.wrong)} of {s.from_cache} answers from the cache")
    if s.unjudged:
        print(
            f"  unjudged  {len(s.unjudged)} answered with another group's answer: listed below "
            "to check by hand"
        )
    if s.untraced:
        print(
            f"  untraced  {s.untraced} cached before this replay: start from an empty cache "
            "to score them"
        )
    if s.baseline is None:
        print(f"cost        ${s.cost:.4f} (this gateway does not report the main-model baseline)")
    elif s.baseline > 0:
        print(
            f"cost        ${s.cost:.4f}, against ${s.baseline:.4f} for the main model alone: "
            f"{1 - s.cost / s.baseline:.0%} saved"
        )
    else:
        print(f"cost        ${s.cost:.4f}")
    written = sum(s.labels.values())
    if written:
        labelled = written - s.labels["none"]
        print(
            f"labels      {labelled} of {written} answers written ({_pct(labelled, written)}): "
            + ", ".join(f"{k} {v}" for k, v in s.labels.most_common())
        )
    if s.timely:
        right = [(line, got) for line, got in s.timely if got == line["expect"]]
        print(f"timely      {len(right)} of {len(s.timely)} answers written labelled as expected")
        for line, got in s.timely:
            if got != line["expect"]:
                print(f"  expected {line['expect']}, got {got}: {_clip(line['prompt'])}")

    print()
    print(
        f"{'role':<11}{'requests':>9}{'failed':>8}{'high':>6}{'medium':>8}{'low':>5}"
        f"{'cached':>8}{'wrong':>7}{'unjudged':>10}"
    )
    roles = [r for r in REPLAY_ROLES if r in s.by_role] + sorted(
        r for r in s.by_role if r not in REPLAY_ROLES
    )
    for role in roles:
        c = s.by_role[role]
        print(
            f"{role:<11}{c['requests']:>9}{c['failed']:>8}{c['high']:>6}{c['medium']:>8}"
            f"{c['low']:>5}{c['from cache']:>8}{c['wrong']:>7}{c['unjudged']:>10}"
        )
    for title, listed in (("wrong cache hits", s.wrong), ("unjudged: same question?", s.unjudged)):
        if not listed:
            continue
        print()
        print(title)
        for w in listed:
            kind = f"/{w.line['kind']}" if w.line.get("kind") else ""
            print(f"  [{w.line.get('role', '?')}{kind}] {_clip(w.line['prompt'])}")
            print(f"      {_clip(w.why, 90)}")
    return s


def record(path: Path, workload: str, lines, outcomes, s: Score, elapsed: float) -> None:
    rows = []
    for line, outcome in zip(lines, outcomes, strict=True):
        row = dict(line)
        if outcome is not None:
            row["latency_ms"] = round(outcome.latency_ms, 1)
            row["status"] = outcome.status
            if outcome.ok:
                row["answer"] = outcome.body
        rows.append(row)
    summary = {
        "workload": workload,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed, 1),
        "mode": describe_mode(s.mocked),
        "sent": s.sent,
        "ok": s.ok,
        "bands": dict(s.bands),
        "from_cache": s.from_cache,
        "wrong_cache_hits": len(s.wrong),
        "unjudged": len(s.unjudged),
        "untraced": s.untraced,
        "cost_usd": round(s.cost, 6),
        "main_model_cost_usd": round(s.baseline, 6) if s.baseline is not None else None,
        "labels": dict(s.labels),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": summary, "requests": rows}, indent=1) + "\n")
    print(f"\nrecorded    {path}")


# --- entry point ---------------------------------------------------------------


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="load/driver.py", description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="http://localhost:8000")
    parser.add_argument("--concurrency", type=int, help="default: 12 for load, 4 for a replay")
    parser.add_argument("--duration", type=float, default=20.0, help="seconds of load")
    parser.add_argument("--shape", choices=SHAPES, default="new")
    parser.add_argument("--mix", action="store_true", help="the same as --shape mix")
    parser.add_argument("--reuse-prompts", action="store_true", help="the same as --shape repeat")
    parser.add_argument("--replay", type=Path, metavar="WORKLOAD", help="replay and score this")
    parser.add_argument("--out", type=Path, help="replay: write every request and answer here")
    parser.add_argument("--allow-live", action="store_true", help="allow real, paid models")
    parser.add_argument("--budget-usd", type=float, help="stop sending once this much is spent")
    parser.add_argument(
        "--random-seed",
        type=int,
        help="send the same prompts each run; runs that share a seed repeat each other's",
    )
    args = parser.parse_args(argv)
    if args.mix:
        args.shape = "mix"
    if args.reuse_prompts:
        args.shape = "repeat"
    if args.allow_live and not args.budget_usd:
        parser.error("--allow-live needs --budget-usd")
    if args.concurrency is None:
        args.concurrency = 4 if args.replay else 12
    return args


async def run(argv: Sequence[str], client: httpx.AsyncClient | None = None) -> int:
    args = parse_args(argv)
    lines: list[dict] = []
    if args.replay:
        try:
            lines = read_workload(args.replay)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    owned = client is None
    if client is None:
        client = httpx.AsyncClient(limits=httpx.Limits(max_connections=args.concurrency * 2))
    try:
        modes = await gateway_modes(client, args.host)
        if modes and "live" in modes and not args.allow_live:
            print(
                f"refusing: {args.host} calls real models ({', '.join(modes)}), so this run "
                "would be paid. Rerun with --allow-live and --budget-usd once the cost is "
                "approved, or start the stack with MOCK_TIERS=true.",
                file=sys.stderr,
            )
            return 3
        if modes is None:
            print("note: the gateway did not say whether it calls real models; stopping at the")
            print("      first answer from one unless --allow-live is given")
        budget = Budget(args.budget_usd, args.allow_live)

        if args.replay:
            outcomes, elapsed = await run_replay(
                client, args.host, lines, concurrency=args.concurrency, budget=budget
            )
            s = print_replay(str(args.replay), lines, outcomes, elapsed, budget)
            if args.out:
                record(args.out, str(args.replay), lines, outcomes, s, elapsed)
        else:
            rng = random.Random(args.random_seed)
            result = await run_load(
                client,
                args.host,
                duration=args.duration,
                concurrency=args.concurrency,
                shape=args.shape,
                budget=budget,
                rng=rng,
            )
            print_load(result, args.shape, budget)
        return 0
    finally:
        if owned:
            await client.aclose()


if __name__ == "__main__":
    sys.exit(asyncio.run(run(sys.argv[1:])))
