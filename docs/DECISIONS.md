# Decisions (ADRs) and evaluation methodology

Each decision lists what was chosen, why, what it costs, and the evidence in the repo.

## Evaluation methodology (read first)

Four labelled sets, each with one job:

| File | Size | Used for | Independence |
|------|-----:|----------|--------------|
| `evals/calibration.csv` | 53 queries (26 answerable, 19 clear negatives, 8 hard negatives) | Choosing the confidence gate (`python -m ragh calibrate`) | It *is* the tuning set |
| `evals/dataset.csv` | 56 cases (38 inherited from `rag-gobernado` + 18 with synonyms and semantic traps) | The hard gate and the ratchet in CI | **Not fully independent.** After its first run I inspected the failures, and that led to the document-level margin (ADR-5). No threshold was tuned on it, but the design idea came from it |
| `evals/retrieval_heldout.csv` | 12 queries | Retrieval recall@3, fusion decisions | Written before the fusion change it judges; never used to tune anything |
| `evals/gate_heldout.csv` | 16 cases | Fairest estimate of the final answer/refuse gate | Written before the document-level margin change; never used to tune anything |

Small sets mean coarse numbers: one question moves a held-out metric by 6-8 points. Treat differences of one or two questions as noise.

The CI gate has two layers:
1. **Hard gate**, thresholds fixed in advance and never relaxed to pass a build: 0 leaked secrets, 100% correct refusals (permissions, off-topic, injection), at least 90% on exact-wording questions.
2. **Ratchet** on semantic quality (`evals/baseline.json`): synonym accuracy and hard-negative refusal may improve but cannot fall below the recorded floor. The 90% target for synonyms is **not met** (58-75%); the ratchet keeps the project from silently getting worse while it is not.

---

## ADR-1: Access control in the database (Row-Level Security), not in Python
**Chosen:** `ENABLE`+`FORCE ROW LEVEL SECURITY` on `chunks` and `documents`; the policy reads a transaction-local setting that the app sets per request; the app role is not a superuser and has no `BYPASSRLS`.
**Why:** an application bug, a forgotten `WHERE`, or an injected query cannot expose rows the policy hides. The boundary is one policy, not every query.
**Costs:** the identity must be set on every transaction (`db.authorised` does it); ACLs are denormalised onto chunks so the policy is a cheap array test; adding a role is a migration (CHECK constraint).
**Evidence:** `tests/test_db_rls.py` (an unfiltered query as `employee` returns no restricted text; no identity ⇒ 0 rows; identity does not leak across a reused pooled connection; every retriever asked for 200 results stays within the ACL; the app role cannot write; the ingest role cannot read).

## ADR-2: Hybrid retrieval with Reciprocal Rank Fusion
**Chosen:** Postgres full-text (Spanish, `unaccent`) and pgvector cosine; fused with RRF (`k = 60`).
**Why:** the two channels fail differently: full-text is exact but blind to synonyms (42-50% recall on synonym questions); vectors understand meaning but are fuzzier. RRF combines rankings using positions only, so it does not need comparable scores.
**Alternatives:** weighted score fusion (needs score calibration), reranker (a second stage, added later: see ADR-11 and [RERANKING](RERANKING.md)).
**Evidence:** `ragh bench`; `tests/test_unit.py` (RRF formula, agreement between rankers wins).

## ADR-3: The lexical channel only joins the fusion with evidence
**Problem found:** hybrid scored *below* vector alone (83% vs 100% on synonym recall@3). Full-text search on a natural question matches common words ("días", "empresa"); weak lexical hits outranked the correct vector hit.
**Chosen:** a lexical hit enters the fusion only if the question's words really appear in the chunk (at least 2 words, or all of them). The lexical channel becomes the high-precision channel and the vector channel the high-recall one.
**Result:** hybrid synonym recall@3: 83% → 100% on the benchmark; unchanged (67%, equal to vector) on the held-out set, so no regression there.

## ADR-4: Local multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, 384-d)
**Chosen:** fastembed/ONNX, runs locally, free, ~220 MB, ~5 ms per query.
**Why:** $0, no data leaves the machine, Spanish support. A deterministic hashing embedder (not semantic) exists for tests and CI so the plumbing is tested without a model download.
**Cost:** a small model. Several valid synonym questions score only 0.39-0.43 cosine. A larger model (e.g., `paraphrase-multilingual-mpnet-base-v2`, 768-d, ~1 GB) is the first experiment under next steps; it needs a schema change (`vector(768)`).

## ADR-5: Confidence gate = coverage OR (cosine, with a document-level margin), calibrated, with an explicit cost model
**Chosen:** answer if the lexical evidence rule holds, **or** the best cosine is ≥ HIGH, **or** it is ≥ LOW *and* the best passage beats the best passage of **another document** by ≥ MARGIN. Defaults for the real model: (0.62, 0.44, 0.13).
**Why a margin:** a question vaguely close to everything has a small margin; a clear winner has a large one.
**Why document-level:** three sections of one document scoring alike are not ambiguity. The first version measured the gap to the next *chunk* and refused valid questions (this change was motivated by failures on the test set; see methodology).
**Why a cost model:** the cosine distributions overlap (valid synonym answers 0.33-0.43 vs unrelated questions up to 0.50). Zero false answers on *hard* negatives would keep only 15/26 answers. The chosen rule: **zero tolerance for clear negatives** (unrelated or restricted), and a wrong adjacent answer costs **two** missed answers, because refusing only hands the question to a person (`HARD_NEGATIVE_COST` in `ragh/evals.py`). The Pareto frontier is printed by `ragh calibrate`: 0 hard false → 15 kept, 1 → 22, 2 → 23.
**Honest comparison:** the best single threshold under the same cost (0.53) keeps 21/26 with 2 hard false. The margin gate is only slightly better (22/26, 1 hard false). On the final sets both behave almost identically in hybrid mode (the lexical channel rescues most cases). I kept the margin gate because it was the hypothesis, it is no worse, and it helps in vector-only mode; I do not claim a large effect.
**Not solved:** "topic covered, fact absent" (hard negatives) cannot be separated by cosine. The robust fix is an answerability check (an NLI model or an LLM judge); see next steps.

## ADR-6: A hard gate plus a ratchet, not a single pass/fail threshold
**Problem:** the pre-set threshold (90% on all answerable questions) is not met for synonyms, and I did not want to lower it to turn CI green, nor to leave CI permanently red.
**Chosen:** safety and exact-wording quality are hard and fixed; semantic quality is tracked against a floor that can only go up (`ragh evals --write-baseline` refuses to lower it without `--force`). The honest number stays visible in the README.

## ADR-7: Extractive generation
**Chosen:** the answer is made of sentences copied from permitted chunks, with `[n]` citations.
**Why:** it cannot invent. This repo's subject is retrieval and access control; generation with an LLM would sit behind the same citation verification as in `rag-gobernado`.
**Limit:** answers read like excerpts; for a synonym match with no shared words it returns the opening of the best section.

## ADR-8: Iterative HNSW scans, and refuse to start without them
**Problem found:** with RLS hiding 97% of the rows and a forced HNSW plan, a search returned 0.8 of 10 rows (8% recall). See [SCALE](SCALE.md).
**Chosen:** every authorised transaction sets `hnsw.iterative_scan = relaxed_order`; `check_pgvector()` refuses pgvector < 0.8 because `set_config` silently ignores an unknown `hnsw.*` setting.
**Note:** at the demo's size (and at 10,000 rows with a selective role) the planner picks an exact plan and ignores the index.

## ADR-9: Identity from a server-side API key map
**Chosen:** the client sends only a key; the server maps it to a user and roles. A role claimed in the body or headers is ignored (tested). Responses never include roles or scores.
**Limit:** a demo mechanism. Production: OIDC/JWT from your identity provider, groups mapped to roles; Postgres still receives roles through the same setting.

## ADR-10: Fail closed
No identity ⇒ no rows. Invalid roles never reach SQL. Constant-time key comparison. The audit write is part of the request: if it fails, the request fails (no audit, no answer). The API answers 401 identically for a missing and a wrong key.

## ADR-11: A cross-encoder re-ranking stage, optional and off by default
**Chosen:** after RRF, optionally re-score the top `rerank_pool` (10) passages with a multilingual cross-encoder and take the top `k`. Any failure (missing model, error, garbage, timeout) falls back to the first-stage order and writes a flag to the audit log. It sits behind Row-Level Security, so it can reorder permitted passages but cannot add one.
**Why off by default:** on 36 queries it moved the right document up in 6 and down in 1 (recall@1 0.75 -> 1.00 on the held-out set), at about 95 ms per candidate passage, and it **left the end-to-end answers unchanged**: the failing synonym questions are refused by the confidence gate, not mis-ranked. Paying 0.5-2 s per question for no change in answers is not a default.
**Alternative probed, not adopted:** using the cross-encoder score as the gate. AUROC 0.973 vs 0.893 on the calibration set, but 0.969 vs 0.969 on the held-out set, so the gain did not transfer (16 held-out rows). The gate was not changed.
**Evidence:** `docs/RERANKING.md`, `evals/results/rerank_bench.json`, `tools/rerank_gate_probe.py`, `tests/test_rerank.py`, two `semantic` tests.

---

## What I would do next
1. **Measure a larger embedding model** on the same sets (needs `vector(768)`), to see how much of the synonym gap is the model.
2. ~~Add a cross-encoder reranker~~ **Done (ADR-11):** it improves ordering and not the answers. Next: repeat the gate probe (`tools/rerank_gate_probe.py`) on a larger, real held-out set before trusting the cross-encoder score as the gate.
3. **Answerability check** (NLI or LLM judge) for hard negatives, evaluated on `gate_heldout`.
4. **A real corpus and real questions** (anonymised) to replace synthetic data and to re-calibrate with far more than 53 queries.
5. **Document freshness metadata** (owner and review date) enforced at ingestion.
6. **ACL sync** from SharePoint/Drive and identity from OIDC.
