"""Shared fixtures. Database tests need a running Postgres with the project schema:

    docker compose up -d          # local: the init script creates schema, roles and RLS
    (CI applies db/init/001_schema.sql to a service container and sets RAGH_REQUIRE_DB=1)

If the database is unreachable the DB tests are SKIPPED locally, but FAIL when RAGH_REQUIRE_DB=1, so CI can never go
green by silently skipping them.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from ragh.config import DEFAULT_DSN_APP, DEFAULT_DSN_INGEST, DEMO_KEYS, Settings
from ragh.db import make_pool
from ragh.embeddings import HashingEmbedder
from ragh.ingest import ingest
from ragh.pipeline import Assistant

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"


@pytest.fixture(scope="session")
def pools():
    try:
        app = make_pool(os.environ.get("RAGH_DSN_APP", DEFAULT_DSN_APP), max_size=3)
        ing = make_pool(os.environ.get("RAGH_DSN_INGEST", DEFAULT_DSN_INGEST), max_size=2)
    except Exception as ex:  # noqa: BLE001  (any connection problem)
        msg = f"PostgreSQL not reachable ({type(ex).__name__}). Start it with: docker compose up -d"
        if os.environ.get("RAGH_REQUIRE_DB") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    yield app, ing
    app.close()
    ing.close()


@pytest.fixture(scope="session")
def settings():
    return Settings(embedder="hashing", api_keys=dict(DEMO_KEYS)).validate()


@pytest.fixture(scope="session")
def loaded(pools, settings):
    """The corpus ingested with the deterministic embedder (plumbing tests; not semantic)."""
    app_pool, ingest_pool = pools
    embedder = HashingEmbedder(settings.embed_dim)
    ingest(ingest_pool, embedder, CORPUS)
    return app_pool, embedder


@pytest.fixture()
def assistant(loaded, settings):
    pool, embedder = loaded
    return Assistant(pool, embedder, settings)
