"""The medium band's request to the cheap model, and reading its reply."""

from __future__ import annotations

import pytest

from app.reuse import REUSE_WORD, build_request, is_reuse
from app.routing import Guard

CACHED_Q = "Who is the author of Emma?"
CACHED_A = "Jane Austen wrote Emma, published in 1815."
NEW_Q = "Who wrote Emma?"


def test_an_offer_names_the_reuse_word_and_shows_both_questions():
    request = build_request(NEW_Q, CACHED_Q, CACHED_A, offer_reuse=True)
    assert request.reuse_word == REUSE_WORD
    assert f"reply with only the word {REUSE_WORD}" in request.system
    # Earlier question, then its answer, then the question to answer.
    assert (
        request.prompt.index(CACHED_Q)
        < request.prompt.index(CACHED_A)
        < request.prompt.index(NEW_Q)
    )
    assert "<new_question>\nWho wrote Emma?\n</new_question>" in request.prompt


def test_the_system_prompt_warns_that_similar_wording_is_not_the_same_question():
    request = build_request(NEW_Q, CACHED_Q, CACHED_A, offer_reuse=True)
    assert "Similar wording does not make them the same question" in request.system


def test_a_guard_withdraws_the_offer_and_says_why():
    request = build_request(
        "Convert 50 miles to km",
        "Convert 5 miles to km",
        "5 miles is 8.05 km.",
        offer_reuse=False,
        guard=Guard.NUMBERS,
    )
    assert request.reuse_word is None
    assert REUSE_WORD not in request.system
    assert "the numbers differ" in request.system
    # The cached answer is still there to draw on.
    assert "5 miles is 8.05 km." in request.prompt


def test_an_offer_withheld_for_another_reason_does_not_claim_the_questions_differ():
    request = build_request(NEW_Q, CACHED_Q, CACHED_A, offer_reuse=False)
    assert request.reuse_word is None
    assert "not the same question" not in request.system
    assert "cannot be returned as it is" in request.system


@pytest.mark.parametrize(
    "reply",
    [
        "REUSE",
        "reuse",
        "  REUSE.  ",
        "**REUSE**",
        "REUSE\n\nThe earlier answer already covers this.",
    ],
)
def test_the_reuse_word_is_recognized(reply):
    assert is_reuse(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "   ",
        "REUSED",
        "Reuse the earlier function like this:",
        "Jane Austen wrote Emma.",
        "The answer is REUSE",
    ],
)
def test_an_answer_is_not_mistaken_for_the_reuse_word(reply):
    assert not is_reuse(reply)


def test_an_answer_the_cheap_model_writes_is_labelled_but_a_reuse_reply_is_not():
    offer = build_request(NEW_Q, CACHED_Q, CACHED_A, offer_reuse=True).system
    assert "When you write your own answer, end it with one final line" in offer
    for request in (
        build_request(NEW_Q, CACHED_Q, CACHED_A, offer_reuse=False, guard=Guard.WORD_ORDER),
        build_request(NEW_Q, CACHED_Q, CACHED_A, offer_reuse=False),
    ):
        assert "End your answer with one final line" in request.system
