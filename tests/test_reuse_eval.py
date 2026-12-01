"""The reuse evaluation: which pairs are judged, how, and what counts as wrong."""

from __future__ import annotations

import pytest

from app.calibrate import Pair, ScoredPair
from app.reuse_eval import (
    Answer,
    Spend,
    evaluate,
    load_answers,
    offered_pairs,
    print_report,
    run,
    wilson,
    write_record,
)
from app.router import MAIN_SYSTEM
from app.routing import blocking_guard
from app.tiers.base import Tier, TierName, TierRefused, TierResponse, TierUpstreamError

EMMA = "Who wrote Emma?"
WEATHER = "What's the weather in Paris right now?"


def scored(a: str, b: str, label: str, score: float = 0.9, kind: str = "paraphrase"):
    return ScoredPair(Pair(a=a, b=b, label=label, kind=kind), score, blocking_guard(b, a))


class Scripted(Tier):
    """Replies by the first key found in the prompt; an exception is raised."""

    def __init__(self, name: TierName, replies: dict[str, object]) -> None:
        self.name = name
        self.replies = replies
        self.calls: list[tuple[str, str | None, str | None, bool]] = []

    async def complete(self, prompt, *, system=None, reuse_word=None, label_freshness=False):
        self.calls.append((prompt, system, reuse_word, label_freshness))
        reply = next(r for key, r in self.replies.items() if key in prompt)
        if isinstance(reply, Exception):
            raise reply
        return TierResponse(reply, self.name, 100, 20, 1.0, 0.001, model=f"fake-{self.name.value}")


PAIRS = [
    scored(EMMA, "Who is the author of Emma?", "same"),
    scored(EMMA, "Who wrote Persuasion?", "different", kind="entity_swap"),
    scored(WEATHER, "What's the weather in Rome right now?", "different", kind="entity_swap"),
    scored(EMMA, "Who penned Emma?", "same"),
]


def tiers():
    main = Scripted(
        TierName.SONNET,
        {EMMA: "Jane Austen.\nfreshness: lasting", WEATHER: "Sunny.\nfreshness: live"},
    )
    cheap = Scripted(
        TierName.HAIKU,
        {
            "Who is the author of Emma?": "REUSE",
            "Who wrote Persuasion?": "REUSE",  # a wrong cache hit
            "Who penned Emma?": TierRefused("declined"),
        },
    )
    return cheap, main


def test_only_offers_are_judged():
    pairs = [
        scored(EMMA, "Who is the author of Emma?", "same", score=0.9),
        scored(EMMA, "Who wrote Sense and Sensibility?", "different", score=0.7),  # low band
        scored("Convert 5 miles to km", "Convert 50 miles to km", "different"),  # guarded
        scored(EMMA, "x " * 600, "different"),  # too long to embed
    ]
    chosen = offered_pairs(pairs, 0.81, fits=lambda p: len(p) < 500)
    assert [s.pair.b for s in chosen] == ["Who is the author of Emma?"]


async def test_the_evaluation_asks_what_the_gateway_would_ask():
    cheap, main = tiers()
    ev = await evaluate(PAIRS, cheap=cheap, main=main, max_tokens=2048, spend=Spend(None))
    # The main model answers each cached prompt once, as the gateway does.
    assert sorted(c[0] for c in main.calls) == sorted([EMMA, WEATHER])
    assert all(c[1] == MAIN_SYSTEM and c[3] for c in main.calls)
    # The live answer would never be cached, so its pair is set aside.
    assert ev.set_aside == {"`a` not cached: live": 1}
    # The cheap model is offered the cached answer, and asked for a label.
    assert all(c[2] == "REUSE" and c[3] and "Jane Austen." in c[0] for c in cheap.calls)
    outcome = {j.pair.pair.b: (j.reused, j.refused) for j in ev.judgments}
    assert outcome == {
        "Who is the author of Emma?": (True, False),
        "Who wrote Persuasion?": (True, False),
        "Who penned Emma?": (False, True),
    }
    assert ev.spend.calls == {"sonnet": 2, "haiku": 3}


async def test_answers_already_paid_for_are_not_bought_again():
    cheap, main = tiers()
    known = {EMMA: Answer(EMMA, "Jane Austen.", "lasting", False, 0.002, "m")}
    ev = await evaluate(
        PAIRS[:2], cheap=cheap, main=main, max_tokens=2048, spend=Spend(None), known=known
    )
    assert main.calls == []
    assert len(ev.judgments) == 2


async def test_no_call_is_made_that_could_pass_the_budget():
    cheap, main = tiers()
    spend = Spend(limit=0.0001)
    ev = await evaluate(PAIRS, cheap=cheap, main=main, max_tokens=2048, spend=spend)
    assert main.calls == [] and cheap.calls == []
    assert ev.judgments == [] and ev.set_aside == {"over budget": len(PAIRS)}
    assert spend.spent == 0 and spend.skipped == 2


async def test_the_report_counts_wrong_hits_on_different_pairs_only(capsys):
    cheap, main = tiers()
    ev = await evaluate(PAIRS, cheap=cheap, main=main, max_tokens=2048, spend=Spend(None))
    print_report(ev, mocked=False)
    printed = capsys.readouterr().out
    assert "reused -- wrong cache hits: 1, 100.0%" in printed
    assert "reused -- answered from the cache: 1, 100.0%" in printed
    assert "the cheap model declined to answer: 1" in printed
    assert "Who wrote Emma? -> Who wrote Persuasion?" in printed
    assert "spent $" in printed


async def test_a_record_keeps_every_call_and_its_answers_can_be_reused(tmp_path):
    cheap, main = tiers()
    ev = await evaluate(PAIRS, cheap=cheap, main=main, max_tokens=2048, spend=Spend(None))
    path = tmp_path / "record.json"
    write_record(path, ev, {"mode": "test"})
    answers = load_answers(path)
    assert answers[EMMA] == ev.answers[EMMA]
    assert answers[WEATHER].label == "live"


async def test_a_failed_call_is_set_aside_and_retried_next_time(tmp_path):
    main = Scripted(
        TierName.SONNET,
        {EMMA: "Jane Austen.\nfreshness: lasting", WEATHER: TierUpstreamError("overloaded")},
    )
    cheap = Scripted(
        TierName.HAIKU,
        {
            "Who is the author of Emma?": "REUSE",
            "Who wrote Persuasion?": TierUpstreamError("overloaded"),
            "Who penned Emma?": "REUSE",
        },
    )
    ev = await evaluate(PAIRS, cheap=cheap, main=main, max_tokens=2048, spend=Spend(None))
    assert ev.set_aside == {
        "the main model's call failed": 1,
        "the cheap model's call failed": 1,
    }
    assert len(ev.judgments) == 2 and len(ev.errors) == 2
    path = tmp_path / "record.json"
    write_record(path, ev, {"mode": "test"})
    assert set(load_answers(path)) == {EMMA}


def test_wilson_interval():
    assert wilson(0, 10)[0] == 0.0 and wilson(0, 10)[1] == pytest.approx(0.2775, abs=1e-3)
    assert wilson(10, 10)[1] == 1.0 and wilson(10, 10)[0] == pytest.approx(0.7225, abs=1e-3)
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(1 - hi)
    assert wilson(0, 0) == (0.0, 1.0)


async def test_a_live_run_needs_a_budget():
    with pytest.raises(SystemExit):
        await run(["--live"])
