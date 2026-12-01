"""The replay workload: what is asked, in what order, and the ground truth."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from app.cache import normalize
from app.calibrate import DEFAULT_PAIRS_DIR, Pair, PairsError, load_pairs
from app.workload import DEFAULT_OUT, TIMELY, TIMELY_ASKS, build


def pair(a: str, b: str, label: str, kind: str = "paraphrase") -> Pair:
    return Pair(a=a, b=b, label=label, kind=kind, where=f"{a} / {b}")


PAIRS = [
    pair("Who wrote Emma?", "Who is the author of Emma?", "same"),
    pair("Who wrote Emma?", "Who wrote Persuasion?", "different", "entity_swap"),
    pair("How do I turn on dark mode?", "How do I enable dark mode?", "same"),
    pair("How do I turn on dark mode?", "How do I turn off dark mode?", "different", "antonym"),
    pair("Convert 5 miles to km", "Convert 50 miles to km", "different", "number_swap"),
]


def by_prompt(lines):
    return {line["prompt"]: line for line in lines}


def test_every_follower_comes_after_the_first_ask_it_depends_on():
    lines = build(PAIRS)
    for i, line in enumerate(lines):
        if "after" in line:
            assert line["after"] < i
            assert lines[line["after"]]["role"] in ("first", "timely")
    for line in lines:
        if line["role"] in ("rewording", "trap"):
            first = lines[line["after"]]["prompt"]
            assert any(p.a == first and p.b == line["prompt"] for p in PAIRS)


def test_each_request_is_grouped_with_its_first_ask():
    lines = build(PAIRS)
    firsts = [line for line in lines if "after" not in line]
    assert len({line["group"] for line in firsts}) == len(firsts)
    for line in lines:
        if "after" in line:
            assert line["group"] == lines[line["after"]]["group"]


def test_ground_truth_joins_rewordings_and_separates_traps():
    lines = by_prompt(build(PAIRS))
    emma = lines["Who wrote Emma?"]["question"]
    assert lines["Who is the author of Emma?"]["question"] == emma
    assert lines["Who wrote Persuasion?"]["question"] != emma
    assert (
        lines["How do I turn off dark mode?"]["question"]
        != (lines["How do I turn on dark mode?"]["question"])
    )
    assert lines["Who wrote Persuasion?"]["role"] == "trap"
    assert lines["Who wrote Persuasion?"]["kind"] == "entity_swap"


def test_repeats_are_exact_repeats_of_their_first_ask():
    lines = build(PAIRS, random_seed=3)
    for line in lines:
        if line["role"] == "repeat":
            first = lines[line["after"]]
            assert normalize(line["prompt"]) == normalize(first["prompt"])
            assert line["question"] == first["question"]


def test_timely_questions_are_asked_more_than_once_with_the_right_label():
    lines = build(PAIRS)
    timely = [line for line in lines if line["role"] == "timely"]
    assert Counter(line["prompt"] for line in timely) == {p: TIMELY_ASKS for p, _ in TIMELY}
    labels = dict(TIMELY)
    for line in timely:
        assert line["expect"] == labels[line["prompt"]]
    assert not any(line["role"] == "timely" for line in build(PAIRS, timely=False))


def test_each_prompt_is_asked_as_itself_once():
    # "Who wrote Persuasion?" is a trap here and a first ask there.
    pairs = [*PAIRS, pair("Who wrote Persuasion?", "Who is Persuasion's author?", "same")]
    lines = build(pairs, timely=False)
    asked = Counter(normalize(line["prompt"]) for line in lines if line["role"] != "repeat")
    assert max(asked.values()) == 1
    persuasion = by_prompt(lines)["Who wrote Persuasion?"]
    assert persuasion["role"] == "first"
    assert by_prompt(lines)["Who is Persuasion's author?"]["question"] == persuasion["question"]


def test_contradictory_labels_are_an_error():
    pairs = [
        pair("A one?", "A two?", "same"),
        pair("A two?", "A three?", "same"),
        pair("A one?", "A three?", "different", "intent_shift"),
    ]
    with pytest.raises(PairsError, match="labelled different"):
        build(pairs)


def test_the_same_seed_builds_the_same_workload():
    assert build(PAIRS, random_seed=5) == build(PAIRS, random_seed=5)
    assert build(PAIRS, random_seed=5) != build(PAIRS, random_seed=6)


def test_a_sample_keeps_whole_groups():
    lines = build(PAIRS, sample=1, timely=False)
    firsts = [line for line in lines if line["role"] == "first"]
    assert len(firsts) == 1
    assert all(line.get("after", 0) == lines.index(firsts[0]) for line in lines if "after" in line)


def test_the_shipped_workload_matches_the_shipped_pairs():
    """Rebuild it with `python -m app.workload` after changing a pair file."""
    shipped = [json.loads(line) for line in Path(DEFAULT_OUT).read_text().splitlines()]
    pairs = load_pairs(sorted(Path(DEFAULT_PAIRS_DIR).glob("*.yaml")))
    assert shipped == build(pairs)
