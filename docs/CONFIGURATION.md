# Configuration Guide

Everything has a safe default for local development. Values below are the ones in the code.

## 1. Environment variables (`ragh/config.py`; validated at start, invalid values stop the program)

| Variable | Default | Effect | Notes |
|----------|---------|--------|-------|
| `RAGH_DSN_APP` | `postgresql://ragh_app:ragh_app_dev@127.0.0.1:5433/ragh` | Connection used by the API and evals | The least-privilege role. **Demo password; change it** |
| `RAGH_DSN_INGEST` | `postgresql://ragh_ingest:ragh_ingest_dev@127.0.0.1:5433/ragh` | Connection used by `ragh ingest` | Can insert/truncate only |
| `RAGH_EMBEDDER` | `fastembed` | `fastembed` (real) or `hashing` (deterministic, not semantic: tests) | The schema is `vector(384)`: another dimension needs a migration |
| `RAGH_EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Model for fastembed | Must output 384 dims, or change the schema |
| `RAGH_MODE` | `hybrid` | `lexical`, `vector`, `hybrid` | `vector` alone does not pass the hard gate (see README) |
| `RAGH_K` | 3 (1-10) | Passages given to the generator | More context, more risk of irrelevant sentences |
| `RAGH_K_EACH` | 20 (≥ k, ≤ 200) | Candidates fetched from each channel before fusion | |
| `RAGH_RRF_K` | 60 (≥ 1) | RRF constant | Higher = flatter weighting of ranks |
| `RAGH_MIN_COVERAGE` | 0.5 (0-1] | Lexical evidence rule: share of question words that must appear | Also decides which lexical hits enter the fusion |
| `RAGH_COSINE_HIGH` / `RAGH_COSINE_LOW` / `RAGH_MIN_MARGIN` | `0.62 / 0.44 / 0.13` for fastembed | The semantic gate (below) | **Calibrated per embedder**; never copy them to another model |
| `RAGH_RERANK` | `none` | `none`, `lexical` (model-free stand-in for tests), `crossencoder` (real model) | Off by default: it did not change the answers ([RERANKING](RERANKING.md)) |
| `RAGH_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3-int8` | Cross-encoder used when `RAGH_RERANK=crossencoder` | ~0.57 GB, multilingual; check its licence before commercial use |
| `RAGH_RERANK_POOL` | 10 (≥ k, ≤ k_each) | Passages the reranker reads | Latency is linear: ~95 ms per passage on the author's CPU |
| `RAGH_RERANK_TIMEOUT_S` | 5 (0-60] | Past this the answer uses the first-stage order and logs `rerank_timeout` | Must exceed the model's warm latency for `rerank_pool` passages |
| `RAGH_API_KEYS` | (none) | JSON `{"key": {"user": "...", "roles": ["employee"]}}` | Keys at least 8 characters; `user` required (rate limit and audit log); roles from `employee, hr, finance, admin` |
| `RAGH_DEMO_KEYS` | unset | `1` enables four demo keys | Local demos only; the server refuses to start without either variable, and **refuses demo keys on any non-loopback host** |
| `RAGH_HOST` | `127.0.0.1` | Bind address of `serve` (`--host` overrides) | Non-loopback (e.g. `0.0.0.0`, which the Docker image sets) exposes the API: publish the port on `127.0.0.1` or a private network; a warning is printed |
| `RAGH_PORT` | `8000` (1-65535) | Port of `serve` (`--port` overrides) | The image's health check reads it |
| `RAGH_DSN_ADMIN` | `postgresql://postgres:postgres_dev@127.0.0.1:5433/...` | Superuser DSN used by one audit test and the scale experiment | Never used by the app |

## 2. The semantic gate

```text
answer if   lexical evidence (>= 50% of the question's words and >= 2 words, or all of them)
       or   cosine >= HIGH
       or   cosine >= LOW  and  margin >= MARGIN
margin = cosine(best passage) - cosine(best passage of ANOTHER document)
```
To recalibrate (new corpus, new embedding model):
1. Put labelled questions in `evals/calibration.csv` (`answer`, `refuse_clear`, `refuse_hard`), ideally 100+ real, anonymised ones, per role.
2. `python -m ragh calibrate` prints the recommended triple, the Pareto frontier (hard false answers → answers kept) and the best single threshold.
3. Set the three `RAGH_*` variables (or the table in `config.py`), then run `ragh evals` on sets you did **not** calibrate with.
4. If the metrics improve, `ragh evals --write-baseline` records the new floor (lowering it needs `--force` and a note in `docs/DECISIONS.md`).

The cost policy that picks the triple is `HARD_NEGATIVE_COST = 2.0` in `ragh/evals.py`: zero tolerance for clear negatives, and one wrong adjacent answer costs two missed answers.

## 3. Constants in code

| Constant | Where | Meaning |
|----------|-------|---------|
| `THRESHOLDS` (`answer_accuracy_exact` 0.90, `refusal_correctness` 1.00, `leakage_cases` 0) | `evals.py` | The hard gate; fixed in advance |
| `RATCHET_KEYS` and `evals/baseline.json` | `evals.py` | Metrics that may not regress |
| `MAX_QUERY_TERMS` (12) | `retrieval.py` | Cap on terms in the full-text query |
| `MIN_PGVECTOR` (0.8) | `db.py` | Minimum extension version |
| `VALID_ROLES` | `config.py` and the `CHECK` in `001_schema.sql` | Keep both in sync; adding a role is a migration |
| Injection patterns, stopwords, stemmer | `guard.py`, `text.py` | Ported from `rag-gobernado` |
| Rate limit (`rate_limit_per_minute`, default 60) | `create_app` | Per user, in memory |

## 4. Database

| Item | Value |
|------|-------|
| Image | `pgvector/pgvector:pg16` (pgvector 0.8.x), port **5433** bound to 127.0.0.1 |
| Roles | `ragh_owner` (NOLOGIN), `ragh_app`, `ragh_ingest`; none is superuser or `BYPASSRLS` |
| Reset everything | `docker compose down -v && docker compose up -d` (re-applies `db/init/001_schema.sql`) |
| Policy | `acl && current_app_roles()`, reading `app.roles` set per transaction; empty or missing ⇒ no rows |

## 5. Data files

| File | Format |
|------|--------|
| `data/corpus/*.md` | Front matter (`id`, `title`, `acl: [roles]`) + `##` sections; a document without an ACL is rejected |
| `evals/dataset.csv`, `evals/gate_heldout.csv` | `id, category, roles, question, expected_decision, expected_doc, must_contain, must_not_contain, needs_semantic` |
| `evals/calibration.csv` | `id, roles, question, label` |
| `evals/retrieval_bench.csv`, `evals/retrieval_heldout.csv` | `id, roles, question, expected_doc, type (exact\|synonym)` |
| `evals/baseline.json` | The ratchet floor, per mode |

## 6. Demo / test values (not production)

Company "Acme Chile SpA" (fictional); 12 documents; roles `employee`, `hr`, `finance`, `admin`; confidential canaries (`4.850.000`, `Cóndor`, `312 millones`, `180 millones`, `admin123`) that the evals check never leak; demo API keys (`demo-employee-key`, `demo-hr-key`, `demo-finance-key`, `demo-admin-key`); demo database passwords; hand-off contact `ayuda@acme.example`.

## 7. Resources

The embedding model needs about **0.5 GB of free RAM** to load. On a crowded machine it can fail with "bad allocation"; close other applications and retry.
