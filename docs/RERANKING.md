# Re-ranking (second stage): what it does, what it bought, what it did not

Retrieval evaluation and re-ranking were listed under "what I would do next". This is that experiment. It is **optional and off by default** (`RAGH_RERANK=none`); the numbers below are why.

## What it is

```
question -> [first stage: full-text + pgvector, fused with RRF]  -> top `rerank_pool` passages
         -> [second stage: cross-encoder reads question + passage TOGETHER, scores each] -> top k
```

* The embedder (bi-encoder) embeds question and passage **separately**; it is fast and the passage vectors are precomputed.
* The cross-encoder (`BAAI/bge-reranker-v2-m3-int8`, multilingual, INT8 ONNX, ~0.57 GB, run locally through fastembed) reads the **pair**; it is more accurate and far slower, so it only sees the pool, never the corpus.
* It can only **reorder** what the first stage found: it cannot raise recall beyond the pool, and it cannot add a passage. It receives candidates that come from a connection already limited by Row-Level Security, so it cannot reintroduce a restricted passage (test: `test_reranking_never_surfaces_a_document_the_role_cannot_read`, all four roles).
* **Failure policy:** if the model is missing, raises, returns garbage or exceeds `RAGH_RERANK_TIMEOUT_S`, the answer continues with the first-stage order and the flag `rerank_failed` / `rerank_timeout` is written to the audit log. Less precise, never unavailable.

## Retrieval measurement (`python -m ragh rerank-bench`)

Same queries, same first stage, with and without the reranker. A passage counts as correct if it belongs to the expected **document**. Pool = 10, fixed in advance and not tuned on the file being reported.

| Set | Queries | recall@1 before -> after | recall@3 | recall@5 | MRR before -> after |
|---|---:|---|---|---|---|
| `retrieval_bench.csv` | 24 | 0.875 -> **0.958** | 1.0 -> 1.0 | 1.0 -> 1.0 | 0.938 -> **0.979** |
| `retrieval_heldout.csv` (not used for design) | 12 | 0.750 -> **1.000** | 0.833 -> 1.0 | 1.0 -> 1.0 | 0.829 -> **1.000** |

* Exact-wording questions were already at 1.0 and did not change. All of the gain is on **synonym** questions (held-out recall@1: 0.50 -> 1.00).
* **recall@5 was already 1.0 before re-ranking.** If the question is "does the right chunk get into the top 5?", the first stage already answers yes on these sets; re-ranking changes *where* in the top 5 it lands.
* 7 queries changed position over the 36: **6 improved and 1 got worse.** An exact two-sided sign test on 6 vs 1 gives p = 0.125. The direction is consistent; with 36 queries and a 12-document corpus it is **suggestive, not established**.
* The pool is 10 of **32** chunks, i.e. a third of the whole corpus. A reranker over a pool that is a tiny fraction of a large corpus faces a harder job than this; do not extrapolate.

### The one that got worse (S01)
"¿Cuántos días libres me dan si me caso?" Expected: *Beneficios > Permiso por matrimonio*.
First stage: that section is #1. Re-ranked: *Vacaciones > Días de vacaciones* (-1.44) first, *Permiso por fallecimiento* (-2.22) second, the correct section (-2.54) **third**. The cross-encoder was drawn to the passage that shares the words "días libres" and missed that "me caso" means marriage. A document-level label hides this (another section of the same document still counts as a hit), which is a limit of the metric, not a point in favour of the model.

### Pool size (informational; nothing was tuned on it)
| `rerank_pool` | quality (both sets) | median added latency |
|---:|---|---:|
| 5 | same as 10 and 20 | ~0.48 s |
| 10 | same | ~0.96 s |
| 20 | same | ~2.2 s |

Latency grows linearly, about **95 ms per passage** on the author's laptop CPU (measured once; yours will differ). The first stage takes 3-8 ms. On this corpus a pool of 5 gives the same quality for half the time; I kept 10 because it was fixed in advance and a larger corpus needs the headroom, not because the data chose it.

## The result that matters: it did not change the answers

`python -m ragh evals` (56 governed cases) with `RAGH_RERANK=none` and with `crossencoder`:

| | none | crossencoder |
|---|---:|---:|
| exact-wording accuracy | 1.00 | 1.00 |
| synonym accuracy | 0.583 (7/12) | 0.583 (7/12) |
| hard-negative refusal | 0/1 | 0/1 |
| refusals / leaks | 1.00 / 0 | 1.00 / 0 |
| failing cases | I06, S01, S02, S03, S06, S10 | **the same six** |

The five failing synonym questions are **refused by the confidence gate** (`refused_no_context`), not mis-ranked. The passage was found and put at the top; the gate (cosine of the best passage) then judged it not similar enough. Re-ranking improves ordering and the gate does not read the ordering, so the end-to-end number cannot move. This confirms the diagnosis in the README: the synonym gap is a **gate** problem.

## Could the cross-encoder score be the gate? (`tools/rerank_gate_probe.py`)

A cross-encoder reads the pair, so its top score may separate "this passage answers the question" from "this passage is merely about the same topic" better than a cosine. Probe: choose one threshold on `calibration.csv` (53 queries) with the same rule `calibrate` uses, then apply it unchanged to `gate_heldout.csv` (16 queries).

| Signal | AUROC calibration | AUROC held-out | Held-out: answers kept | Held-out: false answers on hard negatives |
|---|---:|---:|---:|---:|
| cosine of the best passage | 0.893 | 0.969 | 7 / 8 | 1 |
| cross-encoder top score | **0.973** | 0.969 | 7 / 8 | 1 |

On the calibration set the cross-encoder separates much better (26/26 answers kept vs 21/26) but that is **in-sample**. On the held-out set the two are indistinguishable. With 16 held-out rows I cannot tell a real improvement from none, so **I did not change the gate.** This is the experiment to repeat with a larger, real set of questions.

## Honest summary

* Re-ranking **improves the position of the right document** (recall@1 0.75 -> 1.00 on held-out, MRR 0.83 -> 1.00) on small sets; one query got worse for a reason that is instructive.
* It costs **about 0.1 s per candidate passage** and a 0.57 GB model, in exchange for **no change in the system's answers**, because the bottleneck is the refusal gate.
* So it is off by default. Turn it on when the thing that matters is *which passage is shown first* (for example a UI that lists sources), not when the goal is fewer refusals.
* The promising lead is the cross-encoder as a gate signal; it needs more data before it is trusted.

## Run it

```bash
python -m ragh ingest                                    # real embedder
python -m ragh rerank-bench --file evals/retrieval_heldout.csv
RAGH_RERANK=crossencoder python -m ragh evals            # end to end
python tools/rerank_gate_probe.py                        # cross-encoder as a gate signal
```
Raw numbers: `evals/results/rerank_bench.json`. Tests: `tests/test_rerank.py` (no model needed; a model-free `LexicalReranker` exercises ordering, ties, timeout, garbage handling, RLS) and two `semantic` tests that guard the measured improvement.
