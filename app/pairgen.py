"""Generate calibration pairs with Claude, for the full pair set.

    python -m app.pairgen                       # the plan and its cost; calls nothing
    python -m app.pairgen --budget-usd 3        # generate; never spends past $3

For each subject area, one call asks for questions people put to an AI
assistant, each with five variants: two rewordings that ask exactly the same
thing, and three near-misses that keep most of the words but need a different
answer -- another thing, number or direction, the opposite word, another
question about the same subject, or a changed requirement. One area holds
questions about pasted text, whose variants keep the text and change only the
question.

The kind decides the label -- rewordings are 'same', near-misses 'different'
-- so the model never labels a pair directly, and each variant carries a note
on what changed, for the person reviewing it. Generated pairs are not trusted
as written: the file records the review that corrected or removed them.

Writes data/calibration/generated.yaml, which `python -m app.calibrate`,
`python -m app.reuse_eval` and `python -m app.workload` read with the
hand-written pairs. It will not overwrite that file without --force.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml
from anthropic import APIError

from app.cache import normalize
from app.calibrate import DEFAULT_PAIRS_DIR, PairsError, load_pairs
from app.tiers.base import estimate_tokens

DEFAULT_OUT = DEFAULT_PAIRS_DIR / "generated.yaml"
# Every reply as it came back, kept apart from the reviewed pairs.
MEASUREMENTS_DIR = Path("data/measurements")
DEFAULT_MODEL = "claude-opus-5-5"
PROMPT_VERSION = 1
# USD per 1M tokens, input and output. Thinking is billed as output.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Output a call usually takes: ten questions with five noted variants each,
# plus some thinking. Used for the estimate only; the budget uses the cap.
TYPICAL_OUTPUT = 6_000

PASTED = "questions about a text pasted into the prompt"
DOMAINS = (
    "geography, history and general knowledge",
    "programming in Python, JavaScript and SQL",
    "using phones, computers and everyday apps",
    "customer support: orders, refunds, accounts and subscriptions",
    "math, units and conversions",
    "health, nutrition and fitness",
    "personal finance and money",
    "travel and transport",
    "cooking and recipes",
    "science and nature",
    "writing, grammar and translation",
    "work, careers and productivity",
    PASTED,
)

SAME_KINDS = ("paraphrase", "shared_context_paraphrase")
NEAR_MISS_KINDS = {
    "entity_swap": "the same question about a different thing -- another city, language, "
    "product or person",
    "number_swap": "the same question with a different number (only if it has one)",
    "antonym": "one word flipped to its opposite -- on/off, buy/sell, before/after, high/low",
    "direction_swap": "the same question the other way round: A to B becomes B to A",
    "intent_shift": "the same subject, a different question about it",
    "constraint_change": "the same request with a requirement added or changed -- shorter, "
    "for a beginner, another format or language, with or without some feature",
}
PASTED_NEAR_MISS = {"shared_context": "a different question about the same pasted text"}
KIND_LABEL = {
    **dict.fromkeys(SAME_KINDS, "same"),
    **dict.fromkeys([*NEAR_MISS_KINDS, *PASTED_NEAR_MISS], "different"),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "variants": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "enum": sorted(KIND_LABEL)},
                                "text": {"type": "string"},
                                "note": {"type": "string"},
                            },
                            "required": ["kind", "text", "note"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["question", "variants"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["questions"],
    "additionalProperties": False,
}

_PROMPT = """\
Write {count} different questions or requests that people send to an AI assistant about \
{domain}. Make them realistic and varied: short and long, casual and formal, a few with typos \
or no punctuation.{pasted}

For each one, write exactly five variants.

Two variants ask for exactly the same thing in other words (kind "{same}"): an answer to the \
original would be a complete, correct answer to the variant. Reword them substantially -- \
different words and sentence structure -- but do not add, drop or change anything the answer \
depends on.

Three variants keep as many of the original's words as possible but need a different answer, \
so that giving the original's answer would be wrong. For each, choose the kind that fits the \
question best:
{near_misses}
Make these near-misses hard: change only what it takes to need a different answer.

For every variant, add a short note saying what changed and why the answer stays the same or \
must change."""

_PASTED_RULE = (
    " Each one starts with a short pasted text -- two to five sentences of a policy, an email "
    "or notes, or a few lines of code -- followed by a question about it. Every variant repeats "
    "the pasted text word for word and changes only the question."
)


def prompt_for(domain: str, count: int) -> str:
    pasted = domain == PASTED
    kinds = PASTED_NEAR_MISS if pasted else NEAR_MISS_KINDS
    return _PROMPT.format(
        count=count,
        domain=domain,
        pasted=_PASTED_RULE if pasted else "",
        same=SAME_KINDS[1] if pasted else SAME_KINDS[0],
        near_misses="\n".join(f'- "{kind}": {what}' for kind, what in kinds.items()),
    )


def allowed_kinds(domain: str) -> set[str]:
    if domain == PASTED:
        return {SAME_KINDS[1], *PASTED_NEAR_MISS}
    return {SAME_KINDS[0], *NEAR_MISS_KINDS}


def call_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


@dataclass
class Generated:
    pairs: list[dict] = field(default_factory=list)
    dropped: Counter = field(default_factory=Counter)
    questions: int = 0
    spent: float = 0.0
    calls: int = 0
    failed: list[str] = field(default_factory=list)  # domains with no usable reply
    replies: dict[str, dict] = field(default_factory=dict)  # by domain, as parsed


def take(domain: str, reply: dict, seen: set[frozenset[str]], out: Generated) -> None:
    """Turn one reply into pairs: labelled by kind, checked, and new to the set."""
    allowed = allowed_kinds(domain)
    for item in reply.get("questions", []):
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        out.questions += 1
        for variant in item.get("variants", []):
            text, kind = str(variant.get("text", "")).strip(), variant.get("kind")
            if kind not in allowed:
                out.dropped[f"kind {kind} in this area"] += 1
            elif not text or normalize(text) == normalize(question):
                out.dropped["the same prompt as its question"] += 1
            elif (key := frozenset({normalize(question), normalize(text)})) in seen:
                out.dropped["already in the set"] += 1
            else:
                seen.add(key)
                out.pairs.append(
                    {
                        "kind": kind,
                        "label": KIND_LABEL[kind],
                        "a": question,
                        "b": text,
                        "note": str(variant.get("note", "")).strip(),
                        "area": domain,
                    }
                )


async def generate(
    client,
    domains: Sequence[str],
    *,
    model: str,
    effort: str,
    per_domain: int,
    max_tokens: int,
    budget: float,
    seen: set[frozenset[str]],
    concurrency: int = 4,
) -> Generated:
    out = Generated()
    gate = asyncio.Semaphore(concurrency)
    reserved = 0.0

    async def one(domain: str) -> None:
        nonlocal reserved
        prompt = prompt_for(domain, per_domain)
        worst = call_cost(model, estimate_tokens(prompt) + 100, max_tokens)
        async with gate:
            if out.spent + reserved + worst > budget:
                out.failed.append(f"{domain}: not called, it could have passed the budget")
                return
            reserved += worst
            try:
                async with client.messages.stream(
                    model=model,
                    max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                    output_config={
                        "effort": effort,
                        "format": {"type": "json_schema", "schema": SCHEMA},
                    },
                ) as stream:
                    message = await stream.get_final_message()
            except APIError as exc:  # after the SDK's own retries
                out.failed.append(f"{domain}: {type(exc).__name__}: {exc}")
                return
            finally:
                reserved -= worst
        out.calls += 1
        out.spent += call_cost(model, message.usage.input_tokens, message.usage.output_tokens)
        if message.stop_reason != "end_turn":
            out.failed.append(f"{domain}: stopped early ({message.stop_reason})")
            return
        try:
            text = next(block.text for block in message.content if block.type == "text")
            out.replies[domain] = json.loads(text)
        except (StopIteration, ValueError):
            out.failed.append(f"{domain}: the reply was not the JSON asked for")

    await asyncio.gather(*(one(d) for d in domains))
    for domain in domains:  # in the order given, so the file reads by area
        if domain in out.replies:
            take(domain, out.replies[domain], seen, out)
    return out


# --- output --------------------------------------------------------------------


class _Dumper(yaml.SafeDumper):
    """Multi-line prompts as readable block text, not one escaped line."""


def _represent_str(dumper: yaml.SafeDumper, value: str):
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _represent_str)


def render(result: Generated, *, model: str, effort: str, areas: int) -> str:
    labels = Counter(p["label"] for p in result.pairs)
    header = f"""\
# Generated calibration pairs: {len(result.pairs)} pairs ({labels["same"]} same, \
{labels["different"]} different) from {result.questions} questions in {areas} subject areas.
#
# Written by {model} (effort {effort}) on {datetime.now(UTC):%Y-%m-%d} with
# `python -m app.pairgen`, prompt version {PROMPT_VERSION}. Each pair reads as in pairs.yaml:
# `a` is cached, `b` arrives. The kind decides the label -- rewordings are 'same',
# near-misses 'different' -- and `note` is the model's account of what changed.
#
# Reviewed by hand before use. What the review changed:
#   (not reviewed yet)

"""
    body = yaml.dump(result.pairs, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100)
    return header + body.replace("\n- kind:", "\n\n- kind:")


# --- entry point ---------------------------------------------------------------


def existing_keys(out: Path) -> set[frozenset[str]]:
    paths = [p for p in sorted(DEFAULT_PAIRS_DIR.glob("*.yaml")) if p.resolve() != out.resolve()]
    return {frozenset({normalize(p.a), normalize(p.b)}) for p in load_pairs(paths)}


async def run(argv: Sequence[str] | None = None, client=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.pairgen", description="Generate calibration pairs with Claude."
    )
    parser.add_argument("--budget-usd", type=float, help="generate, spending at most this")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(PRICES))
    parser.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--per-domain", type=int, default=10, help="questions per subject area")
    parser.add_argument("--domains", nargs="+", help=f"subject areas (default: all {len(DOMAINS)})")
    parser.add_argument("--max-tokens", type=int, default=16_000)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="overwrite --out")
    args = parser.parse_args(argv)

    domains = args.domains or list(DOMAINS)
    typical = sum(
        call_cost(args.model, estimate_tokens(prompt_for(d, args.per_domain)) + 100, TYPICAL_OUTPUT)
        for d in domains
    )
    worst = sum(
        call_cost(
            args.model, estimate_tokens(prompt_for(d, args.per_domain)) + 100, args.max_tokens
        )
        for d in domains
    )
    print(
        f"{len(domains)} calls to {args.model} for {len(domains) * args.per_domain} questions "
        f"and {5 * len(domains) * args.per_domain} pairs: about ${typical:.2f}, at most "
        f"${worst:.2f} if every reply ran to {args.max_tokens} tokens"
    )
    if args.budget_usd is None:
        print("nothing called: pass --budget-usd to generate")
        return 0
    if args.out.exists() and not args.force:
        print(
            f"error: {args.out} exists and may hold reviewed pairs; pass --force", file=sys.stderr
        )
        return 2
    try:
        seen = existing_keys(args.out)
    except (PairsError, OSError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    owned = client is None
    if client is None:
        from anthropic import AsyncAnthropic

        from app.config import get_settings

        key = get_settings().anthropic_api_key
        if not key:
            print("error: ANTHROPIC_API_KEY is not set", file=sys.stderr)
            return 2
        client = AsyncAnthropic(api_key=key)
    try:
        result = await generate(
            client,
            domains,
            model=args.model,
            effort=args.effort,
            per_domain=args.per_domain,
            max_tokens=args.max_tokens,
            budget=args.budget_usd,
            seen=seen,
        )
    finally:
        if owned:
            await client.close()

    if owned:  # a real run: keep what was paid for, whatever the review does to it
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        raw = MEASUREMENTS_DIR / f"pairgen-{stamp}.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "effort": args.effort,
                    "prompt_version": PROMPT_VERSION,
                    "per_domain": args.per_domain,
                    "spent_usd": round(result.spent, 6),
                    "failed": result.failed,
                    "replies": result.replies,
                },
                indent=1,
                ensure_ascii=False,
            )
            + "\n"
        )
        print(f"replies kept in {raw}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(result, model=args.model, effort=args.effort, areas=len(domains)))
    labels = Counter(p["label"] for p in result.pairs)
    print(
        f"{args.out}: {len(result.pairs)} pairs ({labels['same']} same, "
        f"{labels['different']} different) from {result.questions} questions; "
        f"spent ${result.spent:.4f} on {result.calls} calls"
    )
    for reason, n in sorted(result.dropped.items()):
        print(f"  dropped, {reason}: {n}")
    for failure in result.failed:
        print(f"  {failure}")
    return 0 if result.pairs else 1


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
