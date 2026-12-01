"""Freshness labels: the instruction, and taking the label off an answer."""

from __future__ import annotations

import pytest

from app.freshness import CACHEABLE, Freshness, describe_seconds, instruction, split_label


@pytest.mark.parametrize(
    ("reply", "label"),
    [
        ("Paris.\nfreshness: lasting", Freshness.LASTING),
        ("Paris.\n\nFreshness: Dated", Freshness.DATED),
        ("Paris.\n**freshness:** live", Freshness.LIVE),
        ("Paris.\n`freshness: personal`", Freshness.PERSONAL),
        ("Paris.\n(freshness: dated)", Freshness.DATED),
        ("Paris.\n*Freshness: lasting*", Freshness.LASTING),
        ("Paris.\n\n---\n\nfreshness: lasting", Freshness.LASTING),
        ("Paris.\nfreshness: lasting\n\n", Freshness.LASTING),
    ],
)
def test_the_label_comes_off_however_it_is_decorated(reply, label):
    assert split_label(reply) == ("Paris.", label)


def test_no_label():
    assert split_label("Paris.") == ("Paris.", None)


def test_an_unknown_label_is_no_label():
    assert split_label("Paris.\nfreshness: evergreen") == ("Paris.\nfreshness: evergreen", None)


def test_the_word_inside_a_sentence_is_not_a_label():
    text = "Bread loses its freshness: lasting longer needs a sealed bag."
    assert split_label(text) == (text, None)


def test_every_label_line_is_removed_and_the_last_one_counts():
    answer, label = split_label("freshness: lasting\nParis.\nfreshness: dated")
    assert (answer, label) == ("Paris.", Freshness.DATED)


def test_code_and_formatting_above_the_label_are_untouched():
    reply = "```python\nprint('hi')\n```\n\n  - a point\nfreshness: lasting"
    assert split_label(reply)[0] == "```python\nprint('hi')\n```\n\n  - a point"


def test_a_label_alone_leaves_an_empty_answer():
    assert split_label("freshness: live") == ("", Freshness.LIVE)


def test_only_lasting_and_dated_answers_are_ever_cached():
    assert {Freshness.LASTING, Freshness.DATED} == CACHEABLE


def test_the_instruction_names_every_label_and_the_exact_line():
    text = instruction()
    assert text.startswith("End your answer with one final line")
    assert '"freshness: LABEL"' in text
    for label in Freshness:
        assert f"- {label.value}:" in text
    assert "further down the list" in text  # ties go to the shorter-lived label


def test_the_reuse_prompts_version_asks_only_for_an_answer_written_out():
    assert instruction(own_answer_only=True).startswith("When you write your own answer, end it")


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (30 * 86_400, "30 days"),
        (30 * 86_400 - 10, "30 days"),
        (86_400, "1 day"),
        (5_400, "2 hours"),
        (60, "1 minute"),
        (59, "59 seconds"),
        (1, "1 second"),
    ],
)
def test_describe_seconds(seconds, said):
    assert describe_seconds(seconds) == said
