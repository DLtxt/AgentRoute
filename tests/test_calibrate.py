"""Cutoff suggestion and the pairs file.

suggest() is pure arithmetic over scores, so it is tested on made-up scores;
the embedding model never runs here.
"""

from __future__ import annotations

import textwrap

import pytest

from app.calibrate import (
    DEFAULT_PAIRS_DIR,
    KINDS,
    LABELS,
    Pair,
    PairsError,
    ScoredPair,
    load_pairs,
    served_at,
    suggest,
)
from app.routing import Guard


def scored(score: float, label: str = "same", guard: Guard | None = None) -> ScoredPair:
    return ScoredPair(Pair(a="a", b="b", label=label, kind="test"), score, guard)


class TestSuggest:
    def test_medium_sits_under_the_lowest_same_pair(self):
        s = suggest([scored(0.95), scored(0.873), scored(0.9, "different")], 0.02)
        assert s.medium == 0.85  # 0.873 - 0.02, rounded down
        assert s.medium_set_by.score == 0.873

    def test_different_pairs_do_not_move_the_medium_cutoff(self):
        s = suggest([scored(0.90), scored(0.99, "different"), scored(0.2, "different")], 0.02)
        assert s.medium == 0.88

    def test_no_medium_without_same_pairs(self):
        assert suggest([scored(0.5, "different")], 0.02).medium is None

    def test_serving_on_similarity_would_need_a_cutoff_above_the_best_unguarded_miss(self):
        s = suggest([scored(0.90, "different"), scored(0.931, "different"), scored(0.97)], 0.02)
        assert s.serve_at == 0.96  # 0.931 + 0.02, rounded up
        assert s.serve_set_by.score == 0.931

    def test_pairs_a_guard_already_stops_do_not_count(self):
        s = suggest(
            [scored(0.99, "different", Guard.NUMBERS), scored(0.90, "different"), scored(0.97)],
            0.02,
        )
        assert s.serve_at == 0.92

    def test_no_cutoff_when_a_miss_scores_too_close_to_one(self):
        s = suggest([scored(0.985, "different"), scored(0.99)], 0.02)
        assert s.serve_at is None
        assert s.serve_set_by.score == 0.985

    def test_no_bound_when_nothing_gets_past_the_guards(self):
        s = suggest([scored(0.99, "different", Guard.WORD_ORDER), scored(0.97)], 0.02)
        assert s.serve_at is None
        assert s.serve_set_by is None

    def test_rounding_ignores_float_noise(self):
        # 0.95 + 0.02 is 0.9699999999999999 in binary floating point.
        assert suggest([scored(0.95, "different"), scored(0.99)], 0.02).serve_at == 0.97
        assert suggest([scored(0.99)], 0.02).medium == 0.97


class TestServedAt:
    def test_counts_what_similarity_alone_would_serve(self):
        pairs = [
            scored(0.99),
            scored(0.96, "different"),
            scored(0.98, "different", Guard.NUMBERS),  # stopped by its guard
            scored(0.97, "same", Guard.WORD_ORDER),  # a rewording the guard stops too
            scored(0.90),
        ]
        result = served_at(pairs, 0.95)
        assert [s.score for s in result.right] == [0.99]
        assert [s.score for s in result.wrong] == [0.96]

    def test_the_cutoff_is_inclusive(self):
        assert len(served_at([scored(0.95)], 0.95).right) == 1


class TestShippedPairs:
    def test_loads_and_uses_documented_kinds(self):
        pairs = load_pairs(sorted(DEFAULT_PAIRS_DIR.glob("*.yaml")))
        assert len(pairs) >= 50
        assert {p.label for p in pairs} == set(LABELS)
        assert {p.kind for p in pairs} <= set(KINDS)

    def test_includes_the_motivating_example(self):
        pairs = load_pairs(sorted(DEFAULT_PAIRS_DIR.glob("*.yaml")))
        assert any(
            p.a == "cancel my food order" and p.b == "cancel my nflx subscription" for p in pairs
        )


def write(tmp_path, body: str):
    path = tmp_path / "pairs.yaml"
    path.write_text(textwrap.dedent(body))
    return path


class TestLoadPairs:
    def test_a_valid_file(self, tmp_path):
        path = write(
            tmp_path,
            """
            - kind: paraphrase
              label: same
              a: Who wrote Emma?
              b: Who is the author of Emma?
            """,
        )
        [pair] = load_pairs([path])
        assert (pair.a, pair.b, pair.label, pair.kind) == (
            "Who wrote Emma?",
            "Who is the author of Emma?",
            "same",
            "paraphrase",
        )

    def test_missing_field(self, tmp_path):
        path = write(tmp_path, "- {kind: paraphrase, label: same, a: Who wrote Emma}\n")
        with pytest.raises(PairsError, match="missing b"):
            load_pairs([path])

    def test_unknown_label(self, tmp_path):
        path = write(tmp_path, "- {kind: x, label: similar, a: one, b: two}\n")
        with pytest.raises(PairsError, match="label must be one of"):
            load_pairs([path])

    def test_identical_prompts_are_not_a_similarity_test(self, tmp_path):
        path = write(
            tmp_path, "- {kind: x, label: same, a: Who wrote Emma, b: '  who wrote EMMA'}\n"
        )
        with pytest.raises(PairsError, match="same prompt"):
            load_pairs([path])

    def test_end_punctuation_alone_makes_an_exact_repeat(self, tmp_path):
        # The gateway's own rule: this pair would never get a similarity score.
        path = write(
            tmp_path,
            """
            - kind: x
              label: same
              a: Who wrote Emma?
              b: who wrote emma!
            """,
        )
        with pytest.raises(PairsError, match="exact repeat"):
            load_pairs([path])

    def test_a_pair_repeated_the_other_way_round(self, tmp_path):
        path = write(
            tmp_path,
            """
            - {kind: x, label: same, a: one, b: two}
            - {kind: x, label: same, a: two, b: one}
            """,
        )
        with pytest.raises(PairsError, match="repeats"):
            load_pairs([path])

    def test_not_a_list(self, tmp_path):
        path = write(tmp_path, "kind: x\n")
        with pytest.raises(PairsError, match="expected a list"):
            load_pairs([path])
