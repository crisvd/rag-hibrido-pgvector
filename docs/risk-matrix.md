# Risk Matrix & Compliance Mapping

**Tier:** Limited (internal assistant over company documents). Scale: L × S (1-5): ≤5 low · 6-12 medium · ≥13 high. Scores are my own judgement for the prototype.

| # | Risk | L | S | Inherent | Control | Evidence | Residual |
|---|------|---|---|---------:|---------|----------|---------:|
| R1 | Cross-role data leakage | 4 | 5 | 20 | Row-Level Security in Postgres; non-superuser, no `BYPASSRLS`; roles never read from the client | `test_db_rls.py`, evals (0 leaks, every mode and set) | 3 |
| R2 | Application bug exposes rows | 3 | 5 | 15 | The same RLS: a filter-less query returns only permitted rows | `test_a_buggy_query_without_any_filter…` | 2 |
| R3 | Identity spoofing | 4 | 5 | 20 | Roles from a server-side key map; client claims ignored; constant-time comparison | `test_a_client_cannot_claim_roles…` | **12** until a real identity provider replaces the demo keys |
| R4 | Stale identity on a pooled connection | 2 | 5 | 10 | Transaction-local setting | `test_identity_does_not_leak_to_the_next_user…` | 1 |
| R5 | Direct and indirect prompt injection | 4 | 4 | 16 | Question check; sanitiser for retrieved text; extractive generator without tools | `TestPipeline` injection tests, evals | 4 |
| R6 | Wrong answer from an adjacent policy (hard negative) | 4 | 3 | 12 | Confidence gate with document-level margin; refusal with hand-off; metric tracked in a ratchet | `hard_negative_refusal` | **9**: not solved; needs an answerability check |
| R7 | Valid question refused (poor recall) | 4 | 2 | 8 | Hybrid retrieval; hand-off to a person | Synonym accuracy 58-75% | 6 (the cost is a hand-off, not a wrong answer) |
| R8 | RLS + HNSW returns too few results | 3 | 3 | 9 | `hnsw.iterative_scan` per transaction; startup version check | [SCALE](SCALE.md), `check_pgvector` test | 3 |
| R9 | Overfitted confidence gate | 3 | 3 | 9 | Separate calibration/test/held-out sets; documented limits; ratchet | [DECISIONS](DECISIONS.md) methodology | 6 |
| R10 | PII in prompts, embeddings or logs | 3 | 4 | 12 | PII stripped before embedding; masked audit log; local model | Audit test | 3 |
| R11 | Over-privileged database roles | 2 | 5 | 10 | Three roles; app can't write documents; ingest can't read | Privilege tests | 2 |
| R12 | Tampered audit log | 2 | 4 | 8 | App role can insert but not read/alter | Privilege tests | 6 *(a superuser can still edit)* |
| R13 | Outdated policy answered as current | 3 | 3 | 9 | **Not implemented** (owner and review date per document) | PRD open question | 9 |
| R14 | Silent loss of an index setting on old pgvector | 2 | 3 | 6 | Startup check ≥ 0.8 | Test | 1 |
| R15 | Model unavailable or out of memory | 2 | 2 | 4 | Load failure is explicit; documented RAM need | Observed once | 3 |
| R16 | Re-ranker drawn to a passage that shares words but not meaning (S01: "días libres" ranked vacations above the marriage leave) | 3 | 2 | 6 | Off by default; document-level metric limit disclosed; first-stage order kept as fallback | `docs/RERANKING.md` | 4 |
| R17 | Re-ranker latency or failure slows or blocks answers (≈95 ms per passage; model 0.57 GB) | 3 | 2 | 6 | Timeout; any failure falls back to the first-stage order and is flagged in the audit log | `tests/test_rerank.py` | 2 |
| R18 | API exposed beyond the machine by a non-loopback bind (the container needs `0.0.0.0`) | 3 | 4 | 12 | Default stays `127.0.0.1`; demo keys refused on any non-loopback host; startup warning; compose publishes on `127.0.0.1`; non-root user; no secrets in the image | `test_demo_keys_are_refused_on_any_non_loopback_host`, `test_serve_binds_loopback_by_default`, run against the compose Postgres | 6 |

**Launch conditions for real use:** replace the demo identity (R3), define audit-log retention (R10/R12), implement document freshness (R13), validate on real anonymised questions (R7/R9), and add an answerability check before relying on semantic answers for adjacent questions (R6).

## Ley 21.719 (Chile) *(educational; verify status; consult counsel)*
- **Minimisation:** only permitted rows are ever read; PII is stripped before embedding and logging.
- **Security:** database-enforced access control; least-privilege roles.
- **Accountability:** audit log per request.
- **Open:** retention and deletion of the audit table; handling access requests for logged questions.

## NIST AI RMF
| Function | Implementation |
|----------|----------------|
| Govern | ADRs, named limits, launch conditions |
| Map | Trust boundaries, risk register |
| Measure | Four evaluation sets, hard gate, quality ratchet, scale experiment |
| Manage | Refusal and hand-off, RLS, calibration procedure, startup checks |
