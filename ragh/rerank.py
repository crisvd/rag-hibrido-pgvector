"""Second-stage re-ranking.

First stage (retrieval.py) is built for RECALL: two cheap rankers fused with RRF, looking at the whole corpus.
Second stage is built for PRECISION: a more expensive model reads the question TOGETHER with each of the few top
passages and scores the pair. It can only reorder what the first stage already found, so it cannot raise recall beyond
the size of the candidate pool; it can only move the right passage towards position 1.

    bi-encoder (the embedder)  : question and passage are embedded SEPARATELY, compared with a dot product. Fast, can be
                                 pre-computed for the whole corpus, but the model never sees the two texts together.
    cross-encoder (this module): question + passage go through the model TOGETHER. Much more accurate, much slower,
                                 so it is run only on the top `rerank_pool` candidates, never on the corpus.

Security: the reranker receives candidates that came from a connection already limited by Row-Level Security, and it
returns the same objects reordered. It has no way to add a passage, so it cannot reintroduce a restricted one.

Failure policy: re-ranking is an improvement, not a requirement. If the model is missing, raises, returns garbage or is
too slow, the answer continues with the first-stage order and a flag (`rerank_failed` / `rerank_timeout`) lands in the
audit log. The system gets less precise, not unavailable.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import replace
from typing import Protocol

from .text import tokens

DEFAULT_CROSS_ENCODER = "BAAI/bge-reranker-v2-m3-int8"   # multilingual (the corpus is Spanish), INT8 ONNX, ~0.57 GB


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """One relevance score per passage, same order. Higher is better; scales are NOT comparable across models."""
        ...


class LexicalReranker:
    """Deterministic, model-free stand-in used by tests and CI: share of the question's stems found in the passage,
    weighted by how rare each stem is inside the pool (BM25-style IDF). It is NOT a cross-encoder and is not claimed to
    improve quality; it exists so the plumbing (ordering, fallback, flags, bench) is testable without a 570 MB model."""

    name = "lexical"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(tokens(query))
        sets = [set(tokens(p)) for p in passages]
        if not q or not sets:
            return [0.0] * len(passages)
        n = len(sets)
        weight = {t: math.log(1.0 + (n - sum(t in s for s in sets) + 0.5) / (sum(t in s for s in sets) + 0.5)) for t in q}
        total = sum(weight.values()) or 1.0
        return [sum(weight[t] for t in q if t in s) / total for s in sets]


class CrossEncoderReranker:
    """A real cross-encoder run locally with ONNX through fastembed (free, offline after the first download)."""

    semantic = True

    def __init__(self, model: str = DEFAULT_CROSS_ENCODER):
        self.model_name = model
        self.name = f"cross-encoder:{model}"
        self._model = None  # lazy: importing this module must stay fast and offline-safe

    def warmup(self) -> None:
        """Load the model now, so the first user request does not pay the load time against the timeout."""
        self._load()

    def _load(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._load().rerank(query, passages)]


def make_reranker(name: str, model: str = DEFAULT_CROSS_ENCODER) -> Reranker | None:
    if name == "none":
        return None
    if name == "lexical":
        return LexicalReranker()
    if name == "crossencoder":
        return CrossEncoderReranker(model)
    raise ValueError(f"unknown reranker '{name}' (none | lexical | crossencoder)")


def passage_text(c) -> str:
    """What the model reads. Title and section carry meaning ('Beneficios > Matrimonio') that the body may omit."""
    return f"{c.title}. {c.section}. {c.text}"


def _score_within(reranker: Reranker, query: str, texts: list[str], timeout_s: float | None) -> list[float]:
    if timeout_s is None:
        return reranker.score(query, texts)
    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ragh-rerank")
    try:
        return ex.submit(reranker.score, query, texts).result(timeout=timeout_s)
    finally:
        # Inference cannot be cancelled once started: we stop WAITING for it. The request is answered without it.
        ex.shutdown(wait=False, cancel_futures=True)


def rerank_candidates(reranker: Reranker | None, question: str, cands: list, *,
                      timeout_s: float | None = None) -> tuple[list, list[str]]:
    """Return (candidates in the new order, flags). On any failure the original order comes back unchanged."""
    if reranker is None or not cands:
        return list(cands), []
    texts = [passage_text(c) for c in cands]
    try:
        scores = _score_within(reranker, question, texts, timeout_s)
        if len(scores) != len(cands) or not all(isinstance(s, (int, float)) and math.isfinite(s) for s in scores):
            raise ValueError("reranker returned a wrong number of scores or a non-finite score")
    except FutureTimeout:
        return list(cands), ["rerank_timeout"]
    except Exception:  # noqa: BLE001  a missing model, an ONNX error, bad output: all degrade the same way
        return list(cands), ["rerank_failed"]
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))   # ties keep the first-stage order
    return [replace(cands[i], rerank_score=float(scores[i]), fused_rank=i + 1) for i in order], []
