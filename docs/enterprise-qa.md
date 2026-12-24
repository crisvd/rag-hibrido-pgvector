# What Companies Ask, Require and Need to Understand

## Access control and security

| Question | Answer | Honest gap |
|----------|--------|------------|
| Who enforces permissions? | **Postgres Row-Level Security.** The application sets the user's roles per transaction; the policy hides every row outside the ACL. A query with no filter still returns only permitted rows (tested) | The roles must come from a trustworthy identity provider; here a demo key map stands in |
| What if the application has a bug? | The database still refuses. That is the reason for putting the boundary there | A superuser or a role with `BYPASSRLS` defeats it; the app never uses one, and a startup check on the role is a sensible addition |
| Can the client claim a higher role? | No: roles are never read from the request (tested with body and headers) | |
| Can a vector search leak restricted text? | No: the policy is applied to every access path (full-text, vector, hybrid, even `k = 200`) | Embeddings of restricted text exist in the table; do not export them or run analytics as a privileged role |
| Is the audit trail trustworthy? | One row per request with masked questions; the app role can write but not read or alter it | Not tamper-evident; a privileged user could edit it |
| Prompt injection? | Detected in the question; instruction-like sentences are removed from retrieved text; the generator is extractive and has no tools | Pattern-based; the structural controls (RLS, extractive output) carry the weight |
| Data privacy? | Everything runs locally: no external API; PII (RUT, e-mail, phone) is stripped before embedding and logging | A real deployment must define retention for the audit table (Ley 21.719 rights) |

## Quality and trust

| Question | Answer | Honest gap |
|----------|--------|------------|
| How accurate is it? | 100% on exact-wording questions, 58-75% on synonym questions, 0 leaks in every mode | Below the 90% target for synonyms: reported openly, with causes |
| Does it hallucinate? | The generator copies sentences from permitted passages, so it cannot invent | It can quote the wrong policy for a question the documents do not answer (hard negatives), especially in semantic modes |
| How do you know it works? | Four labelled sets with different jobs; a hard gate and a ratchet in CI; real Postgres in CI | Small sets, synthetic corpus, 53 calibration queries: expect different numbers on real data |
| Did you try a re-ranker? | Yes: a multilingual cross-encoder over the top 10. It moved the right document up in 6 of 36 queries and down in 1, and left the answers unchanged | The failing questions are refused by the confidence gate, not mis-ranked; it costs ~0.1 s per candidate. Off by default ([RERANKING](RERANKING.md)) |
| What happens when it is unsure? | It refuses and hands off to a person | The gate is calibrated per embedding model; changing the model requires recalibration |

## Operations and cost

| Question | Answer |
|----------|--------|
| Infrastructure? | Postgres 16 with pgvector ≥ 0.8 (managed or self-hosted) and a small Python service; the embedding model runs in-process (about 220 MB, 5 ms per query, ~0.5 GB RAM) |
| Latency? | Hybrid p50 ≈ 14 ms, p95 ≈ 16 ms end to end on 32 chunks (warm model); see [SCALE](SCALE.md) for the index behaviour at 10,000 rows |
| Cost? | $0 as shipped (local model, local database). With a managed database and a hosted embedding API, the dominant costs would be the database instance and embedding calls at ingestion, not queries; see [FinOps](finops-costs.md) |
| Scaling? | Measured only to 10,000 random vectors. HNSW + RLS needs iterative scans (set automatically) and the startup version check; a connection pooler in transaction mode is compatible |
| What changes for a new language or domain? | Different stemmer/stopwords, a model for that language, and recalibration |
| How do documents stay current? | Not implemented: add owner and review date to the front matter and enforce them at ingestion |

## Compliance (Chile)

Ley 21.719 principles map as: minimisation (PII stripped, only permitted rows ever read), confidentiality (RLS), traceability (audit log). Retention, deletion and access requests for logged questions must still be defined. *Verify the law's current status; consult counsel.*

## Things a good PM/architect should be able to explain

1. Why access control belongs in the database for a multi-tenant retrieval system, and what RLS does **not** protect.
2. What RRF is and why it avoids comparing incomparable scores.
3. Why hybrid beat both channels on the benchmark only after the lexical channel was filtered.
4. What the "margin" signal means, and why it is measured against another *document*.
5. Why the quality gate is a ratchet instead of a threshold the project does not yet meet.
6. What an HNSW index does under RLS, and what `iterative_scan` fixes.
7. Why 58-75% on synonyms is reported instead of tuned away.
