# PRD: Hybrid, Permission-Aware Knowledge Assistant

**Status:** v1 prototype · **Risk tier:** Limited · **Builds on:** `rag-gobernado`

## 1. Problem
The first assistant (`rag-gobernado`) enforced permissions in Python and searched by word overlap. Two weaknesses block a real deployment: (1) access control that lives in application code is only as safe as every query; (2) employees ask in their own words ("¿Me pagan la bencina?") and a word-matching search cannot find "kilometraje con vehículo propio".

**Hypothesis:** moving authorisation into the database and adding semantic retrieval, with a calibrated refusal gate, keeps the "no leaks" guarantee while answering questions phrased differently from the documents.

## 2. Users
Employees (`employee`), HR (`hr`), Finance (`finance`) and administrators (`admin`) asking questions over internal policies; a security owner who must be able to prove nobody sees what they should not.

## 3. Stories and acceptance criteria
| ID | Story | Acceptance |
|----|-------|------------|
| US1 | An employee asks in their own words and gets the policy | Hybrid recall@3 on synonym questions ≥ lexical (met: 100% vs 42% on the benchmark) |
| US2 | No one sees documents outside their roles, whatever the application does | **0 leaked secrets** in every mode and dataset; RLS tests with an unfiltered query, no identity and a reused connection |
| US3 | Clients cannot choose their own role | Roles ignored in body/headers (tested) |
| US4 | The system refuses instead of guessing | 100% correct refusals for permission, off-topic and injection cases (hard gate) |
| US5 | Quality cannot silently regress | CI hard gate + ratchet (`baseline.json`) |
| US6 | Every request is auditable | `audit_log` row per request with the user, their roles and the masked question; the app role cannot read or alter it |
| US7 | The service can be called over HTTP | FastAPI `/ask`, `/health`; 401 identical for missing/wrong key; 429 with `Retry-After` |
| US8 | Retrieval stays complete under RLS at scale | Iterative HNSW scans enabled; startup refuses pgvector < 0.8 |

## 4. Metrics (current, measured)
| Metric | Target | Now |
|--------|--------|-----|
| Leaked secrets | 0 | **0** |
| Correct refusals (permissions, off-topic, injection) | 100% | **100%** |
| Exact-wording accuracy | ≥ 90% | **100%** |
| Synonym-question accuracy | ≥ 90% | **58%** (test) / **75%** (fresh set): *not met* |
| Hard-negative refusal | tracked | 0% (test, n=1) / 67% (fresh set, n=3) |
| Latency (hybrid, warm) | < 100 ms | p50 14 ms |

## 5. Edge cases
| Case | Behaviour |
|------|-----------|
| No identity or unknown role | Refused before any SQL (`AuthError` → HTTP 403) |
| Question made only of operators or stopwords | Empty full-text query; vector channel still runs |
| Forbidden topic vs non-existent topic | Identical refusal text |
| Poisoned document | Instruction-like sentences removed; emptied chunk dropped |
| Question vaguely close to everything | Small document-level margin ⇒ refused |
| Database down | HTTP 503 generic; no details leaked |
| Pooled connection reuse | Identity is transaction-local; the next transaction starts with none |

## 6. Out of scope (v1)
LLM generation, real identity provider, document freshness, ACL sync, UI, multilingual corpora, large-scale evaluation.

## 7. Rollout
Shadow mode with the real corpus; recalibrate the gate with real, anonymised questions (100+); then one department. Roll back by disabling the service: the database is unchanged by queries.

## 8. Open questions
- Which embedding model should be the production default after measuring larger ones?
- Is an answerability check (NLI or LLM judge) acceptable in latency and cost?
- Who owns each document and its review date?
- What retention applies to the audit table?
