"""Wiring: build the connection pools, the embedder and the assistant from Settings."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .db import check_pgvector, make_pool
from .embeddings import Embedder, make_embedder
from .pipeline import Assistant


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
    return App(settings, pool, embedder, Assistant(pool, embedder, settings))
