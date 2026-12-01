"""The real embedding model.

Skipped until the model has been downloaded once -- `python -m app.calibrate`
does that -- so the unit suite never touches the network.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from app.embedding import similarity

MODEL_CACHE = Path(
    os.getenv("EMBEDDING_CACHE_DIR", Path(__file__).resolve().parents[1] / "models" / "fastembed")
)


@pytest.fixture(scope="module")
def embedder():
    if not any(MODEL_CACHE.glob("models--*bge-small-en-v1.5*")):
        pytest.skip("embedding model not downloaded; run `python -m app.calibrate` once")
    from app.embedding import FastEmbedEmbedder

    return FastEmbedEmbedder(cache_dir=str(MODEL_CACHE), local_files_only=True)


def test_vectors_are_unit_length(embedder):
    vectors = embedder.embed(["Who wrote Emma?", "How do I center a div?"])
    assert vectors.shape == (2, embedder.dim)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_no_texts_no_vectors(embedder):
    assert embedder.embed([]).shape == (0, embedder.dim)


def test_the_same_text_always_gets_the_same_vector(embedder):
    first, second = embedder.embed(["Who wrote Emma?", "Who wrote Emma?"])
    np.testing.assert_allclose(first, second, atol=1e-6)


def test_a_rewording_scores_above_an_unrelated_prompt(embedder):
    cached, reworded, unrelated = embedder.embed(
        ["Who wrote Emma?", "Who is the author of Emma?", "How do I center a div with CSS?"]
    )
    assert similarity(cached, reworded) > similarity(cached, unrelated) + 0.2


def test_token_count_is_not_cut_off_at_the_window(embedder):
    # fastembed's own count stops at the window; this one must not, or the
    # gateway could never tell a prompt that fits from one that was truncated.
    assert embedder.max_tokens == 512
    assert embedder.token_count("word " * 2000) > embedder.max_tokens
