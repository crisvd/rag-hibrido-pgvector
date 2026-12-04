"""Ingestion: Markdown with front-matter ACLs -> chunks -> embeddings -> Postgres.

Runs as the `ragh_ingest` role, which can INSERT and TRUNCATE but cannot read anything back. Re-ingesting replaces the
whole corpus in ONE transaction (TRUNCATE + INSERT), so readers never see a half-loaded index.
"""
from __future__ import annotations

from pathlib import Path

from pgvector import Vector

from .corpus import load_corpus
from .embeddings import Embedder


def chunk_text_for_embedding(title: str, section: str, text: str) -> str:
    return f"{title}. {section}. {text}"


def ingest(pool, embedder: Embedder, corpus_dir: str | Path) -> dict:
    chunks = load_corpus(corpus_dir)
    if not chunks:
        raise ValueError(f"no documents found in {corpus_dir}")
    vectors = embedder.embed([chunk_text_for_embedding(c.title, c.section, c.text) for c in chunks])
    docs: dict[str, tuple[str, list[str]]] = {}
    for c in chunks:
        docs[c.doc_id] = (c.title, sorted(c.acl))

    with pool.connection() as conn:
        with conn.transaction():
            conn.execute("TRUNCATE chunks, documents CASCADE")
            for doc_id, (title, acl) in docs.items():
                conn.execute("INSERT INTO documents (id, title, acl) VALUES (%s, %s, %s)", (doc_id, title, acl))
            for c, vec in zip(chunks, vectors):
                conn.execute(
                    "INSERT INTO chunks (doc_id, title, section, body, acl, embedding) VALUES (%s, %s, %s, %s, %s, %s)",
                    (c.doc_id, c.title, c.section, c.text, sorted(c.acl), Vector(vec)),
                )
    return {"documents": len(docs), "chunks": len(chunks), "embedder": embedder.name}
