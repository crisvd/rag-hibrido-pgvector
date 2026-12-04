"""Scale experiment: what happens to HNSW search when Row-Level Security hides most of the table?

pgvector's HNSW index returns the nearest neighbours of the whole index first and the RLS filter is applied AFTERWARDS
(post-filtering). A role that can see only a small slice may therefore receive fewer than k rows, or low-quality ones.
pgvector >= 0.8 offers `hnsw.iterative_scan` to keep scanning until enough visible rows are found.

This script builds a throw-away database (`ragh_scale`) in the compose Postgres, loads N random unit vectors where one
role sees only ~3% of them, and compares: exact search (ground truth) vs. HNSW with iterative scan OFF vs. ON.

    python tools/scale_experiment.py [N]        needs the compose database (superuser DSN in RAGH_DSN_ADMIN)
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parent.parent
ADMIN = os.environ.get("RAGH_DSN_ADMIN", "postgresql://postgres:postgres_dev@127.0.0.1:5433/postgres")
SCALE_DSN_APP = "postgresql://ragh_app:ragh_app_dev@127.0.0.1:5433/ragh_scale"
SCALE_DSN_ADMIN = "postgresql://postgres:postgres_dev@127.0.0.1:5433/ragh_scale"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
DOCS, K, QUERIES = 200, 10, 40


def vec_text(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in v) + "]"


def main() -> None:
    rng = np.random.default_rng(7)
    with psycopg.connect(ADMIN, autocommit=True) as c:
        c.execute("DROP DATABASE IF EXISTS ragh_scale")
        c.execute("CREATE DATABASE ragh_scale")

    # Same schema as production, minus the cluster-wide CREATE ROLE statements (the roles already exist).
    sql = (ROOT / "db" / "init" / "001_schema.sql").read_text(encoding="utf-8")
    sql = re.sub(r"^CREATE ROLE .*?;\n", "", sql, flags=re.M)
    sql = re.sub(r"^CREATE INDEX chunks_embedding_idx .*?;\n", "", sql, flags=re.M)   # built after loading (faster, and timed)
    with psycopg.connect(SCALE_DSN_ADMIN, autocommit=True) as c:
        c.execute(sql)

        per_doc = N // DOCS
        # 3% of the documents are visible to role 'hr' ONLY (restricted slice); the rest to 'employee'.
        hr_docs = set(rng.choice(DOCS, size=max(1, int(DOCS * 0.03)), replace=False).tolist())
        for d in range(DOCS):
            acl = ["hr"] if d in hr_docs else ["employee"]
            c.execute("INSERT INTO documents (id, title, acl) VALUES (%s, %s, %s)", (f"d{d}", f"Doc {d}", acl))
        t0 = time.perf_counter()
        vectors = rng.normal(size=(DOCS * per_doc, 384)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        with c.cursor() as cur, cur.copy("COPY chunks (doc_id, title, section, body, acl, embedding) FROM STDIN") as cp:
            i = 0
            for d in range(DOCS):
                acl = "{hr}" if d in hr_docs else "{employee}"
                for _ in range(per_doc):
                    cp.write_row((f"d{d}", f"Doc {d}", "s", f"texto de prueba {i}", acl, vec_text(vectors[i])))
                    i += 1
        load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        c.execute("CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)")
        index_s = time.perf_counter() - t0
        c.execute("ANALYZE chunks")
        visible_hr = c.execute("SELECT count(*) FROM chunks WHERE acl && ARRAY['hr']::text[]").fetchone()[0]
        total = c.execute("SELECT count(*) FROM chunks").fetchone()[0]

    hr_idx = np.array([j for j in range(len(vectors)) if f"d{j // per_doc}" and (j // per_doc) in hr_docs])
    print(f"rows={total}  visible to 'hr'={visible_hr} ({visible_hr / total:.1%})  load={load_s:.1f}s  hnsw build={index_s:.1f}s")

    queries = rng.normal(size=(QUERIES, 384)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    truth = [set(hr_idx[np.argsort(-(vectors[hr_idx] @ q))[:K]].tolist()) for q in queries]   # exact top-K among visible rows

    def run(label: str, settings: dict[str, str]) -> None:
        returned, hits, times = [], [], []
        with psycopg.connect(SCALE_DSN_APP) as conn:
            register_vector(conn)
            for q, gt in zip(queries, truth):
                with conn.transaction():
                    conn.execute("SELECT set_config('app.roles', 'hr', true)")
                    for k, v in settings.items():
                        conn.execute("SELECT set_config(%s, %s, true)", (k, v))
                    t0 = time.perf_counter()
                    rows = conn.execute("SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT %s", (q, K)).fetchall()
                    times.append((time.perf_counter() - t0) * 1000)
                # chunk ids are 1-based insertion order
                got = {r[0] - 1 for r in rows}
                returned.append(len(got))
                hits.append(len(got & gt) / K)
        print(f"{label:34} rows returned (avg of {K} asked): {np.mean(returned):4.1f}   recall@{K}: {np.mean(hits):5.1%}   "
              f"p50 {np.median(times):6.2f} ms")

    force = {"enable_seqscan": "off", "enable_bitmapscan": "off"}      # make the planner use the HNSW index
    run("planner's own choice (default)", {})
    run("forced HNSW, iterative_scan = off", {**force, "hnsw.iterative_scan": "off"})
    run("forced HNSW, relaxed_order", {**force, "hnsw.iterative_scan": "relaxed_order"})
    run("forced HNSW, relaxed_order, ef=200", {**force, "hnsw.iterative_scan": "relaxed_order", "hnsw.ef_search": "200"})
    run("exact scan (index disabled)", {"enable_indexscan": "off", "enable_bitmapscan": "off"})

    with psycopg.connect(SCALE_DSN_APP) as conn, conn.transaction():
        conn.execute("SELECT set_config('app.roles', 'hr', true)")
        plan = conn.execute("EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 10").fetchall()
    print("default plan uses the HNSW index:", any("chunks_embedding_idx" in r[0] for r in plan))

    with psycopg.connect(ADMIN, autocommit=True) as c:
        c.execute("DROP DATABASE IF EXISTS ragh_scale")


if __name__ == "__main__":
    main()
