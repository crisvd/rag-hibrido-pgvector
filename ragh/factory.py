"""Wiring: build the connection pools, the embedder and the assistant from Settings."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .db import check_pgvector, make_pool
from .embeddings import Embedder, make_embedder
from .pipeline import Assistant
from .rerank import make_reranker


@dataclass
class App:
    settings: Settings
    pool: object
    embedder: Embedder
    assistant: Assistant

    def close(self) -> None:
        self.pool.close()


def build(settings: Settings) -> App:
    pool = make_pool(settings.dsn_app)
    check_pgvector(pool)
    embedder = make_embedder(settings.embedder, settings.embed_model, settings.embed_dim)
    reranker = make_reranker(settings.rerank, settings.rerank_model)
    if hasattr(reranker, "warmup"):
        try:
            reranker.warmup()  # a missing model is found at start-up, not on the first request
        except Exception as ex:  # noqa: BLE001
            print(f"warning: reranker could not be loaded ({type(ex).__name__}); answers will use the first-stage order")
    return App(settings, pool, embedder, Assistant(pool, embedder, settings, reranker=reranker))
