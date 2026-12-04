"""Text -> vector. Two implementations behind one interface.

* FastEmbedEmbedder : a real multilingual sentence-embedding model run locally with ONNX (free, offline after the
                      first download). Understands synonyms and paraphrases. Used for the real system and the
                      semantic evals.
* HashingEmbedder   : deterministic feature hashing of stemmed words. NOT semantic (it behaves like a bag of words),
                      needs no download, gives identical output everywhere. Used for unit tests and CI so the
                      plumbing (SQL, RLS, API) is tested without a 200 MB model.

Both return L2-normalised float32 vectors, so cosine similarity is a dot product and pgvector's cosine distance
(`<=>`) is meaningful.
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from .text import tokens


class Embedder(Protocol):
    name: str
    dim: int
    semantic: bool

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # an all-zero vector stays zero instead of becoming NaN
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    name = "hashing"
    semantic = False

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokens(text):
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "big")
                out[row, h % self.dim] += 1.0 if (h >> 40) & 1 else -1.0   # sign hashing reduces collisions' bias
        return _normalise(out)


class FastEmbedEmbedder:
    name = "fastembed"
    semantic = True

    def __init__(self, model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", dim: int = 384):
        self.model_name, self.dim = model, dim
        self._model = None  # loaded lazily: importing the module must stay fast and offline-safe

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding  # imported here so tests without the model never touch it

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self._load().embed(texts)), dtype=np.float32)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"model returned {vectors.shape[1]} dimensions, schema expects {self.dim}")
        return _normalise(vectors)


def make_embedder(name: str, model: str, dim: int) -> Embedder:
    if name == "hashing":
        return HashingEmbedder(dim)
    if name == "fastembed":
        return FastEmbedEmbedder(model, dim)
    raise ValueError(f"unknown embedder '{name}' (fastembed | hashing)")
