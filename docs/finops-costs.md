# FinOps

## As shipped: $0

| Component | Cost |
|-----------|------|
| Embeddings | Local ONNX model, no API |
| Database | Local container |
| Generation | Extractive (no LLM) |
| CI | GitHub Actions free tier (Postgres service container; the model is cached) |

## Measured resource use

| Item | Value |
|------|-------|
| Model download | ~220 MB, once |
| RAM to load the model | ~0.5 GB free needed (a load failed once on a nearly full machine) |
| Query embedding | ~5 ms |
| Cross-encoder (optional, off by default) | ~0.57 GB download once; ~95 ms per candidate passage on the author's CPU (0.48 s for 5, 0.96 s for 10, 2.2 s for 20); the first stage takes 3-8 ms |
| End-to-end `ask()` (hybrid, warm model, 32 chunks) | p50 14 ms, p95 16 ms |
| `chunks` table, 32 rows | 344 kB (indexes included) |
| Ingestion | embeds every chunk once; atomic replace of the corpus |

## Storage scaling (estimate, not measured)

A 384-dimension `float4` vector is 1,536 bytes, plus the text and the generated `tsvector`. One million chunks therefore need roughly 1.5 GB of raw vectors plus the text, the GIN index and the HNSW index (which I did not size). Plan the instance from a measurement on your own data, not from this line.

## If you move to paid services (illustrative; check current prices)

| Choice | Cost driver |
|--------|-------------|
| Managed Postgres with pgvector | Instance size and storage, not queries |
| Hosted embeddings | Tokens at ingestion (the whole corpus, again on every re-embed) and per query |
| LLM generation behind the citation check | Input tokens dominated by the retrieved passages (see `rag-gobernado` for the formula) |

## Levers

1. Keep the embedding model local; re-embed only changed documents.
2. Tune `k` (fewer passages ⇒ fewer tokens if an LLM is added).
3. Use the lexical channel alone for exact-wording traffic if the quality allows (it is the cheapest and keeps refusing adjacent questions).
4. Let the planner use exact scans for selective roles (see [SCALE](SCALE.md)); index only when the table size justifies it.
