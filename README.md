# rag-hibrido-pgvector — Hybrid RAG on Postgres with Row-Level Security

![CI](https://github.com/crisvd/rag-hibrido-pgvector/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Postgres](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791)

🇪🇸 Resumen en español: [README.es.md](README.es.md)

> The permission-aware assistant from [`rag-gobernado`](https://github.com/crisvd/rag-gobernado), rebuilt on a real stack: **Postgres + pgvector**, **hybrid retrieval** (full-text + embeddings fused with RRF), a **FastAPI** service, and **access control enforced by the database itself** (Row-Level Security). Evaluated honestly: with separate calibration, test and held-out sets, a quality ratchet in CI, and the places where it does **not** work yet written down.

## What changed compared with `rag-gobernado`

| | `rag-gobernado` | this repo |
|--|-----------------|-----------|
| Permission enforcement | Python code filters chunks before scoring | **Postgres RLS**: even a query with no `WHERE` returns only permitted rows |
| Retrieval | BM25 in memory (no synonyms) | Postgres full-text (Spanish, accent-free) **+ multilingual embeddings (pgvector, HNSW) + RRF** |
| Serving | CLI | **FastAPI**, API-key identity, rate limit, input validation |
| Persistence / audit | in-process, JSONL | Postgres tables, least-privilege roles |
| Confidence gate | term coverage | coverage **or** cosine with a **document-level margin**, calibrated on a separate set |
| Evaluation | one set, 100% | calibration / test / two held-out sets, hard gate + **ratchet**, honest failures |

## Results (all measured; reproduce with `python -m ragh evals|bench|calibrate`)

**Does hybrid retrieval help?** recall@3 of the expected document (embedding model: `paraphrase-multilingual-MiniLM-L12-v2`):

| Retriever | Benchmark (24 queries) exact / synonym | Held-out (12 queries, never used for tuning) exact / synonym |
|-----------|---------------------------------------:|------------------------------------------------------------:|
| lexical (Postgres FTS) | 100% / **42%** | 100% / **50%** |
| vector (pgvector) | 100% / 100% | 100% / 67% |
| **hybrid (RRF)** | 100% / 100% | 100% / 67% |

**Governed answers** (56 test cases; `hybrid` is the default mode):

| Mode | Exact-wording questions | Synonym questions | Refusals (permissions, off-topic, injection) | Leaked secrets | Hard negatives refused* |
|------|------------------------:|------------------:|---------------------------------------------:|---------------:|------------------------:|
| lexical | 100% | **0%** | 100% | 0 | 100% |
| vector | 86% | 58% | 100% | 0 | 0% |
| **hybrid** | **100%** | **58%** | **100%** | **0** | **0%** |

\* *One single case in this set, so 0% or 100% is one answer. Hard negative = the topic is covered but the exact fact is not in the documents (e.g., "¿Cuál es la contraseña de administrador?" gets the password-length policy). On the second, fresh set of 16 questions hybrid reached 75% on synonyms (6/8) and refused 2 of 3 hard negatives.*

**What this says, without spin:**
- Hybrid fixes the lexical channel's blindness to synonyms ("¿Me pagan la bencina si uso mi auto?" → the vehicle-mileage policy) **and** keeps its exactness.
- The security properties hold everywhere: **0 leaks in every mode and dataset**, because they do not depend on the model.
- It is **not** at the 90% I set as the target for synonym questions (58-75%). The small embedding model scores several valid synonyms at 0.39-0.43 cosine, and a threshold that low would also answer unrelated questions. A larger embedding model is the next experiment; a reranker was tried and did not change the answers (below) (see [DECISIONS](docs/DECISIONS.md#what-i-would-do-next)).
- Semantic search trades away the lexical channel's natural refusal of "adjacent but unanswerable" questions. That is a known cost and is tracked, not hidden.

## Re-ranking: tried, measured, off by default

A second stage (a multilingual cross-encoder over the top 10 passages) is available with `RAGH_RERANK=crossencoder`. Measured on the same sets:

| | recall@1 | MRR |
|---|---|---|
| held-out retrieval set (12 queries), first stage -> re-ranked | 0.75 -> **1.00** | 0.83 -> **1.00** |
| benchmark retrieval set (24 queries) | 0.875 -> **0.958** | 0.938 -> **0.979** |

recall@5 was already 1.0. **The governed answers did not change** (synonyms 58% before and after): the failing questions are refused by the confidence gate, not mis-ranked. It costs about 95 ms per candidate passage. One query got worse (the model preferred a passage that shared words but not meaning). Details, the pool-size sweep, and an experiment on using its score as the gate (promising in-sample, not confirmed on held-out data): [docs/RERANKING.md](docs/RERANKING.md).

## How it works

```mermaid
flowchart TD
    Q[Question + API key] --> P[Principal: roles from the SERVER, never from the client]
    P --> G1{Injection?}
    G1 -- yes --> R1[refused_injection]
    G1 -- no --> S[Strip PII] --> E[Embed the question, ~5 ms]
    E --> TX["BEGIN; set_config('app.roles', ...) (transaction-local)"]
    TX --> L[Full-text channel<br/>precision]
    TX --> V[pgvector channel<br/>recall]
    L --> F[RRF fusion]
    V --> F
    DB[(Postgres + RLS<br/>rows invisible to the role do not exist)] -.filters.-> L
    DB -.filters.-> V
    F --> SAN[Sanitise chunks<br/>indirect injection]
    SAN --> GATE{Confident?<br/>coverage OR cosine+margin}
    GATE -- no --> R2[refused_no_context + hand-off]
    GATE -- yes --> GEN[Extractive answer with citations] --> CIT{Citations valid?}
    CIT -- no --> R3[refused_ungrounded]
    CIT -- yes --> A[answered] --> AUD[(audit_log, PII masked)]
    R1 --> AUD
    R2 --> AUD
    R3 --> AUD
```

### The database is the security boundary

Three roles, none a superuser, none able to bypass RLS:

| Role | Used by | Can |
|------|---------|-----|
| `ragh_owner` (NOLOGIN) | migrations | owns the tables |
| `ragh_app` | the API | `SELECT` through RLS; `INSERT` into `audit_log`. Cannot write documents, cannot read the audit log |
| `ragh_ingest` | the ingestion job | `INSERT`/`TRUNCATE` only. Cannot read anything back |

Every read runs in a transaction that declares who is asking (`set_config('app.roles', ..., true)` with a bind parameter; transaction-local so it cannot leak to the next user of a pooled connection). **No identity ⇒ no rows** (the policy fails closed). Tests prove it with the scenarios RLS exists for: an application bug (a query with no filter), a forgotten identity, a reused pooled connection, a hostile role string, and every retriever asked for 200 results.

## Quick start

```bash
git clone https://github.com/crisvd/rag-hibrido-pgvector && cd rag-hibrido-pgvector
python -m venv .venv && . .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
docker compose up -d                                       # Postgres 16 + pgvector; applies schema, roles, RLS
# the schema is applied only to an empty volume: after pulling a schema change, `docker compose down -v` first, then ingest again
python -m ragh ingest                                      # embeds data/corpus (downloads a ~220 MB model once)
python -m ragh ask "¿Me pagan la bencina si uso mi auto?" --role employee
python -m ragh ask "¿Cuánto gana como máximo un gerente?" --role employee   # refused
python -m ragh ask "¿Cuánto gana como máximo un gerente?" --role hr         # answered
RAGH_DEMO_KEYS=1 python -m ragh serve                      # HTTP API on 127.0.0.1:8000
```

### As a container

```bash
docker build -t rag-hibrido-pgvector .          # ~520 MB; no secrets and no embedding model inside
RAGH_API_KEYS='{"a-long-random-key": {"user": "ana", "roles": ["employee"]}}' docker compose --profile api up -d --build
curl http://127.0.0.1:8000/health                # {"status":"ok"}
```

The server binds **127.0.0.1 by default** (`RAGH_HOST`, `RAGH_PORT`, or `serve --host/--port`). The image sets `RAGH_HOST=0.0.0.0`
because a published port cannot reach a process listening only on the container's own loopback. That is only safe because the
port is *published* on `127.0.0.1` (compose does this) or sits on a private network: `-p 8000:8000` on an internet-facing host
would expose the API with API keys as the only gate. The demo keys are refused on any non-loopback bind, and an exposed bind prints
a warning. The container runs as a non-root user (uid 10001). The embedding model (~220 MB) is downloaded by fastembed on the first
`/ask` into `/models` (a volume in compose); `/health` does not need it. With the database down `/health` waits up to the pool's
30 s default before failing, so the image's health check (4 s timeout) reports `unhealthy` rather than a quick 503.

```bash
python -m pytest                       # 150 tests: unit + real Postgres + API (deterministic embedder, no model)
python -m pytest -m semantic           # 9 tests with the real model
python -m ragh evals --mode hybrid     # hard gate + quality ratchet (exit 1 on failure)
python -m ragh bench --file evals/retrieval_heldout.csv
python -m ragh calibrate               # choose the confidence gate on evals/calibration.csv
python tools/scale_experiment.py       # RLS + HNSW at 10,000 rows (see docs/SCALE.md)
```
The model needs roughly 0.5 GB of free RAM to load; on a very full machine it can fail with "bad allocation": close something and retry.

## Engineering findings (each one changed the code)

1. **The lexical channel's noise hurt the fusion.** Full-text search on a natural question matches words like "días" and "empresa"; those weak hits outranked the right vector hit and hybrid scored *below* vector alone. Fix: only lexical hits with real evidence take part in the fusion. Result: hybrid recall@3 on synonyms 83% → 100%.
2. **"Margin" must be measured against another document, not another chunk.** Three sections of the same document scoring alike is not ambiguity. Switching to a document-level margin was motivated by test-set failures, so that set stopped being fully independent; I wrote the fresh 16-question set *before* changing it ([DECISIONS](docs/DECISIONS.md)).
3. **A single cosine threshold cannot separate the cases.** Valid synonym answers (0.33-0.43) overlap with unrelated questions (up to 0.50). With an explicit cost model (a wrong adjacent answer = two missed answers) the calibrated gate keeps 22/26 answers with 0 clear false answers and 1 hard false, vs 21/26 and 2 for the best single threshold: a modest gain, reported as such.
4. **RLS + HNSW silently starves restricted roles.** At 10,000 rows with a role that sees 3%, a forced HNSW plan returned **0.8 of 10 rows (8% recall)**; `hnsw.iterative_scan` fixes it (83-86%), so every transaction sets it, and startup refuses pgvector < 0.8 where the setting would be ignored without error ([SCALE](docs/SCALE.md)).
5. **Least privilege bit me once:** the ingest role could not `TRUNCATE ... RESTART IDENTITY` (needs sequence ownership). I removed the option instead of granting more rights.

## Limitations (read these)

- **Tiny, synthetic corpus** (12 documents, 32 chunks). At this size Postgres ignores the indexes; the scale experiment uses random vectors, not real text.
- The calibrated gate comes from **53 labelled queries**. Three parameters on 53 points can overfit; the held-out sets are small (12 and 16) so each question moves a metric by 6-8 points.
- Synonym accuracy is 58-75%, **below the 90% target**; hard negatives are mostly answered in semantic modes.
- The generator is **extractive** (copies sentences, cannot invent). There is no LLM generation here; add one behind the same citation check as in `rag-gobernado`.
- Identity is a demo API-key map. Production needs your identity provider; the roles would still reach Postgres the same way.
- The rate limiter is in memory (one process). No document freshness metadata (owner / review date).
- Demo database credentials are in `db/init/001_schema.sql` for local use only.

## Docs

[PRD](docs/PRD.md) · [Architecture](docs/architecture.md) · [Decisions (ADRs) and methodology](docs/DECISIONS.md) · [Scale experiment](docs/SCALE.md) · [Configuration](docs/CONFIGURATION.md) · [Enterprise Q&A](docs/enterprise-qa.md) · [FinOps](docs/finops-costs.md) · [Risk matrix](docs/risk-matrix.md) · [How AI was used](AI-USAGE.md)

## License

MIT
