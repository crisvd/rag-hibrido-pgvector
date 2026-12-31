# Architecture

## Request path

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI (api.py)
    participant P as Assistant (pipeline.py)
    participant E as Embedder (local ONNX)
    participant D as Postgres 16 + pgvector (RLS)
    C->>A: POST /ask {question}  +  X-API-Key
    A->>A: key -> principal (roles) from the server; rate limit per user; validate body
    A->>P: ask(question, roles)
    P->>P: validate roles (fail closed) · injection check · strip PII
    P->>E: embed(question)   ~5 ms
    P->>D: BEGIN; set_config('app.roles', 'employee', true); set hnsw.iterative_scan
    P->>D: full-text query (OR of safe terms)  and  vector query (cosine)
    D-->>P: only rows the roles may read (RLS)
    P->>P: RRF fusion (lexical hits need evidence) · sanitise chunks · confidence gate
    P->>P: extractive answer + citation check
    P->>D: COMMIT; INSERT audit_log (masked question, decision, sources)
    P-->>A: Answer
    A-->>C: {decision, answer, citations, flags, mode}   (never roles or scores)
```

## Data model (`db/init/001_schema.sql`)

| Table | Purpose | Notes |
|-------|---------|-------|
| `documents(id, title, acl text[])` | One row per source document | `acl` constrained to the valid role names and non-empty |
| `chunks(id, doc_id, title, section, body, acl, embedding vector(384), tsv tsvector)` | Sections of documents | `acl` copied from the document so the RLS policy is a cheap array test; `tsv` is a **generated column** (`to_tsvector('spanish', f_unaccent(...))`); GIN on `tsv` and `acl`, HNSW on `embedding` |
| `audit_log` | One row per request | User (from the API key), roles, masked question, decision, mode, sources, flags, top cosine, latency. `ragh_app` may insert but not read it |

## Modules

| Module | Responsibility |
|--------|----------------|
| `config.py` | Settings from environment, validated; the semantic gate per embedder; API keys refused unless configured |
| `db.py` | Pools, **`authorised()` (identity per transaction)**, role validation, pgvector version check |
| `embeddings.py` | `FastEmbedEmbedder` (real, semantic) and `HashingEmbedder` (deterministic, tests/CI) behind one interface |
| `ingest.py` | Markdown + front-matter ACL → chunks → embeddings → Postgres, atomically (`TRUNCATE` + `INSERT` in one transaction), as the ingest role |
| `retrieval.py` | Lexical, vector and hybrid (RRF) search; document-level margin; lexical evidence rule |
| `rerank.py` | Optional second stage (`RAGH_RERANK`, off by default): cross-encoder over the top candidates, with a timeout that falls back to the first-stage order |
| `pipeline.py` | The ordered defences and the confidence gate |
| `generator.py` | Sanitiser for retrieved text, extractive generator, citation verification |
| `api.py` | FastAPI app, key lookup (constant time), rate limiter |
| `evals.py` | Governed-answer evals (hard gate + ratchet), retrieval bench, calibration |
| `text.py`, `pii.py`, `guard.py`, `corpus.py` | Ported unchanged from `rag-gobernado` |

## Trust boundaries

| Input | Trusted? | Handling |
|-------|----------|----------|
| Question text | No | Injection check, PII stripped before embedding and logging, tsquery built only from `[a-z0-9]` words |
| Roles claimed by the client | **Never accepted** | Ignored; roles come from the server's key map |
| Retrieved chunk text | No | Instruction-like sentences removed; emptied chunks dropped |
| The application's own SQL | Not trusted for authorisation | RLS decides; a query without a filter still returns only permitted rows |
| Embedding model output | Yes (local) | Dimension checked against the schema |
| Ingest corpus | Operator-controlled | CHECK constraints reject unknown roles and empty ACLs |

## Production path (not implemented)

- Identity from OIDC/JWT, groups mapped to roles; per-user quotas in a shared store.
- ACLs synced from the document system of record; document owner and review date enforced at ingestion.
- An answerability check; a larger embedding model after measuring it.
- Managed Postgres with pgvector ≥ 0.8, TLS, secrets from a manager, backups; connection pooler (PgBouncer in *transaction* mode works with `SET LOCAL`/`set_config(..., true)`).
- Tracing and dashboards (refusal rate, hand-off queue age, latency), tamper-evident audit storage.
