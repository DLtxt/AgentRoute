"""Band selection, and the guards that keep a near-miss from reusing an answer.

The guards cover the cases an embedding cannot see at all, where a question
that needs a different answer scores as high as a rewording. Each one errs
towards the cheap model writing an answer, never towards reusing one.
"""

from __future__ import annotations

from collections import Counter

import pytest

from app.routing import (
    Band,
    Guard,
    blocking_guard,
    choose_band,
    numbers_in,
    same_words_reordered,
)

CUTOFF = 0.80


class TestNumbers:
    def test_reads_numbers_as_written(self):
        found = numbers_in("Convert 5 miles to 1,000 km at -40 degrees")
        assert found == Counter({"5": 1, "1000": 1, "-40": 1})

    def test_a_dash_between_tokens_is_not_a_minus_sign(self):
        assert numbers_in("pages 1-2 of the covid-19 notes") == Counter({"1": 1, "2": 1, "19": 1})

    def test_versions_are_compared_as_written_not_as_values(self):
        assert numbers_in("Python 3.10") != numbers_in("Python 3.1")

    def test_digits_attached_to_letters_still_count(self):
        assert numbers_in("What is a 401(k)?") == numbers_in("Explain a 401k plan")

    @pytest.mark.parametrize(
        ("a", "b", "differ"),
        [
            ("Convert 5 miles to km", "Convert 50 miles to km", True),
            ("Convert 5 miles to km", "How many km is 5 miles?", False),
            ("What is 2 + 2?", "What is 2 + 3?", True),
            # How many times a number appears matters, not just which numbers.
            ("What is 2 + 2?", "What is 2?", True),
            # Digits on one side only: a rewording, refused anyway. That is
            # the safe direction -- it costs a cheap-model call.
            ("How many ounces in a pound?", "How many ounces in 1 pound?", True),
            ("What is the capital of France?", "Which city is France's capital?", False),
        ],
    )
    def test_number_mismatch(self, a, b, differ):
        assert (numbers_in(a) != numbers_in(b)) is differ


class TestWordOrder:
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            (
                "How do I convert a string to an int in Python?",
                "How do I convert an int to a string in Python?",
            ),
            ("Convert 100 USD to EUR.", "Convert 100 EUR to USD."),
            ("Can a landlord sue a tenant?", "Can a tenant sue a landlord?"),
        ],
    )
    def test_swapped_direction_is_caught(self, a, b):
        assert same_words_reordered(a, b)

    def test_a_swap_in_different_words_is_not(self):
        # The guard's known limit: only the cutoff protects this one.
        assert not same_words_reordered(
            "How do I turn a string into an integer in Python?",
            "How do I convert an int to a string in Python?",
        )

    def test_case_and_punctuation_alone_are_not_a_reordering(self):
        assert not same_words_reordered(
            "what is the capital of france", "What is the capital of France?"
        )

    def test_a_rewording_with_different_words_is_not(self):
        assert not same_words_reordered(
            "What is the capital of France?", "Which city is France's capital?"
        )


class TestBlockingGuard:
    def test_numbers_are_checked_first(self):
        assert blocking_guard("Convert 5 USD to EUR", "Convert 50 EUR to USD") is Guard.NUMBERS

    def test_word_order(self):
        assert blocking_guard("Convert USD to EUR", "Convert EUR to USD") is Guard.WORD_ORDER

    def test_nothing_to_object_to(self):
        assert blocking_guard("Who is the author of Emma?", "Who wrote Emma?") is None


class TestChooseBand:
    def test_nothing_cached_goes_to_the_main_model(self):
        decision = choose_band(None, "anything", None, CUTOFF)
        assert decision.band is Band.LOW
        assert decision.similarity is None

    def test_a_close_match_goes_to_the_cheap_model_with_reuse_on_offer(self):
        decision = choose_band(0.97, "Who wrote Emma?", "Who is the author of Emma?", CUTOFF)
        assert decision.band is Band.MEDIUM
        assert decision.guard is None
        assert decision.similarity == 0.97

    def test_no_similarity_is_high_enough_to_serve_the_cache(self):
        # The high band is an exact repeat, decided before any similarity.
        decision = choose_band(1.0, "Who wrote Emma?", "Who is the author of Emma?", CUTOFF)
        assert decision.band is Band.MEDIUM

    def test_the_cutoff_is_inclusive(self):
        assert choose_band(0.80, "a", "b", CUTOFF).band is Band.MEDIUM

    def test_below_the_cutoff_goes_to_the_main_model(self):
        decision = choose_band(0.79, "a", "b", CUTOFF)
        assert decision.band is Band.LOW
        assert decision.similarity == 0.79
        assert decision.guard is None

    def test_different_numbers_withdraw_the_offer(self):
        decision = choose_band(0.99, "Convert 50 miles to km", "Convert 5 miles to km", CUTOFF)
        assert decision.band is Band.MEDIUM
        assert decision.guard is Guard.NUMBERS
        assert "reuse not offered: the numbers differ" in decision.reason

    def test_a_swapped_direction_withdraws_the_offer(self):
        decision = choose_band(0.99, "Convert EUR to USD", "Convert USD to EUR", CUTOFF)
        assert decision.band is Band.MEDIUM
        assert decision.guard is Guard.WORD_ORDER

    def test_a_guard_applies_anywhere_in_the_medium_band(self):
        decision = choose_band(0.81, "Convert 50 miles", "Convert 5 miles", CUTOFF)
        assert decision.guard is Guard.NUMBERS

    def test_below_the_cutoff_no_guard_is_recorded(self):
        # The main model answers without seeing the cached answer, so there is
        # no offer for a guard to withdraw.
        assert choose_band(0.5, "Convert 50 miles", "Convert 5 miles", CUTOFF).guard is None
