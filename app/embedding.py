"""Prompt embeddings, computed on the gateway itself.

The semantic cache compares prompts by meaning rather than by spelling: each
prompt becomes a vector, and two prompts that ask the same thing point in
nearly the same direction. The vectors come from a small ONNX model run
locally (fastembed, no PyTorch), so a lookup costs a few milliseconds of CPU
and no API call -- which is also why mock mode keeps working without a key.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    """Anything that turns prompts into unit-length vectors."""

    model_id: str
    dim: int
    # The model reads at most this many tokens, its own special tokens
    # included, and silently drops the rest -- so two long prompts that open
    # the same way would embed identically. Callers check token_count first.
    max_tokens: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """One float32 row per text, each of length 1."""
        ...

    def token_count(self, text: str) -> int:
        """Tokens the model would need for the whole text, before truncation."""
        ...


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two unit vectors: 1 is identical, 0 is unrelated."""
    return float(np.dot(a, b))


class FastEmbedEmbedder:
    """bge-small-en-v1.5 by default: 384 dimensions, 512-token window, ~64 MB."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
        local_files_only: bool = False,
    ) -> None:
        # Imported here rather than at module level: fastembed pulls in
        # onnxruntime and huggingface_hub, and code that only needs the
        # Embedder protocol should not pay for that import.
        from fastembed import TextEmbedding
        from tokenizers import Tokenizer

        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=cache_dir,
            threads=threads,
            local_files_only=local_files_only,
        )
        self.model_id = model_name
        self.dim = int(self._model.embedding_size)

        # fastembed's own tokenizer truncates at the model's window, so its
        # token_count() never reports more than the window -- it cannot tell a
        # prompt that fits from one that was cut. A copy with truncation
        # switched off gives the real length.
        truncating = self._model.model.tokenizer
        self.max_tokens = int(truncating.truncation["max_length"])
        counter = Tokenizer.from_str(truncating.to_str())
        counter.no_truncation()
        counter.no_padding()
        self._counter = counter

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)
        # fastembed already normalizes this model's output. Doing it again is
        # cheap, and makes unit length a promise of this class rather than of a
        # library internal that a version bump could change.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def token_count(self, text: str) -> int:
        return len(self._counter.encode(text).ids)
