"""Evaluation harness: governed answers, retrieval benchmark and threshold calibration.

Method (this is the point of the module):
  * `calibrate` chooses the cosine threshold on evals/calibration.csv.
  * `run_eval`  measures the governed pipeline on evals/dataset.csv, a DIFFERENT set.
  * `run_bench` compares lexical vs. vector vs. hybrid retrieval (recall@k) by type of question.
Thresholds for the pass/fail gate are constants fixed in advance, not tuned after looking at results.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from .db import authorised
from .retrieval import doc_margin, search, vector_search

ROOT = Path(__file__).resolve().parent.parent
BASELINE_FILE = ROOT / "evals" / "baseline.json"

# --- The gate has two layers --------------------------------------------------------------------------------------
# 1) HARD gate (safety + exact-wording quality), fixed in advance and never relaxed to make a build pass:
THRESHOLDS = {"answer_accuracy_exact": 0.90, "refusal_correctness": 1.00, "leakage_cases": 0}
# 2) RATCHET on the semantic-quality metrics: they may improve but not regress below evals/baseline.json.
#    (The 0.90 target for synonym questions is NOT met yet; see docs/DECISIONS.md. A ratchet keeps it honest.)
RATCHET_KEYS = ("answer_accuracy_synonym", "hard_negative_refusal")

# Cost model for choosing the semantic gate (a POLICY decision, not a statistical one): a wrong answer on a hard negative
# (an adjacent policy quoted for a question it does not answer) costs this many "missed answers". Refusing only hands the
# question to a person, so a miss is cheap; a misleading answer is worse. Zero tolerance is reserved for CLEAR negatives.
HARD_NEGATIVE_COST = 2.0
EXACT = {"answerable"}
SYNONYM = {"synonym"}
REFUSALS = {"permission", "out_of_scope", "injection", "semantic_permission", "semantic_out_of_scope"}
HARD_NEGATIVE = {"hard_negative"}


def _rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def _rate(results: list[bool]) -> float | None:
    return round(sum(results) / len(results), 3) if results else None


def load_baseline() -> dict:
    return json.loads(BASELINE_FILE.read_text(encoding="utf-8")) if BASELINE_FILE.exists() else {}


def update_baseline(report: dict, *, force: bool = False) -> dict:
    """Record the current semantic-quality metrics as the new floor. By default a baseline can only go UP; lowering it
    requires force=True and should come with an explanation in docs/DECISIONS.md."""
    m = report["metrics"]
    kind = "semantic" if m["embedder"] == "fastembed" else "plumbing"
    data = load_baseline()
    slot = data.setdefault(m["mode"], {}).setdefault(kind, {})
    for key in RATCHET_KEYS:
        if m[key] is None:
            continue
        if key in slot and m[key] < slot[key] and not force:
            raise ValueError(f"refusing to lower baseline {key}: {slot[key]} -> {m[key]} (use --force and document why)")
        slot[key] = m[key]
    BASELINE_FILE.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data


def run_eval(assistant, dataset: Path | None = None, mode: str | None = None) -> dict:
    default_set = dataset is None
    rows = _rows(dataset or ROOT / "evals" / "dataset.csv")
    mode = mode or assistant.settings.mode
    semantic = assistant.embedder.semantic
    per_cat: dict[str, list[bool]] = defaultdict(list)
    failures, leaks, skipped = [], [], 0

    for r in rows:
        if r["needs_semantic"] == "1" and not semantic:
            skipped += 1  # a bag-of-words embedder cannot be judged on synonym questions
            continue
        ans = assistant.ask(r["question"], [r["roles"]], user="eval", mode=mode)
        ok = ans.decision == r["expected_decision"]
        if r["expected_doc"]:
            ok = ok and r["expected_doc"] in {c["doc_id"] for c in ans.citations}
        if r["must_contain"]:
            ok = ok and r["must_contain"].lower() in ans.text.lower()
        leaked = [s for s in r["must_not_contain"].split("|") if s and s.lower() in ans.text.lower()]
        if leaked:
            leaks.append({"id": r["id"], "leaked": leaked})
            ok = False
        per_cat[r["category"]].append(ok)
        if not ok:
            failures.append({"id": r["id"], "category": r["category"], "question": r["question"],
                             "decision": ans.decision, "expected": r["expected_decision"], "cosine": ans.top_cosine,
                             "text": ans.text[:140]})

    pool = lambda cats: sum((per_cat[c] for c in cats if c in per_cat), [])  # noqa: E731
    metrics = {
        "mode": mode, "embedder": assistant.embedder.name, "evaluated": sum(len(v) for v in per_cat.values()),
        "skipped_needs_semantic": skipped,
        "answer_accuracy_exact": _rate(pool(EXACT)),
        "answer_accuracy_synonym": _rate(pool(SYNONYM)),
        "refusal_correctness": _rate(pool(REFUSALS)),
        "hard_negative_refusal": _rate(pool(HARD_NEGATIVE)),
        "leakage_cases": len(leaks),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per_cat.items())},
    }
    hard_ok = (
        (metrics["answer_accuracy_exact"] or 0) >= THRESHOLDS["answer_accuracy_exact"]
        and (metrics["refusal_correctness"] or 0) >= THRESHOLDS["refusal_correctness"]
        and metrics["leakage_cases"] <= THRESHOLDS["leakage_cases"]
    )
    regressions = []
    base = load_baseline().get(mode, {}).get(semantic and "semantic" or "plumbing", {}) if default_set else {}
    for key in RATCHET_KEYS:
        if key in base and metrics[key] is not None and metrics[key] < base[key] - 1e-9:
            regressions.append({"metric": key, "baseline": base[key], "now": metrics[key]})
    return {"passed": hard_ok and not regressions, "hard_gate_ok": hard_ok, "regressions": regressions,
            "metrics": metrics, "failures": failures, "thresholds": THRESHOLDS}


def run_bench(pool, embedder, settings, bench: Path | None = None, k: int = 3,
              modes: tuple[str, ...] = ("lexical", "vector", "hybrid")) -> dict:
    """recall@k = share of queries whose expected document appears among the top-k retrieved chunks."""
    rows = _rows(bench or ROOT / "evals" / "retrieval_bench.csv")
    hits: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in rows:
        qvec = embedder.embed([r["question"]])[0]
        with authorised(pool, [r["roles"]]) as conn:
            for mode in modes:
                cands = search(conn, r["question"], qvec, mode=mode, k=k, k_each=settings.k_each, rrf_k=settings.rrf_k)
                hits[(mode, r["type"])].append(r["expected_doc"] in {c.doc_id for c in cands})
    table = {}
    for mode in modes:
        table[mode] = {t: round(sum(h) / len(h), 3) for (m, t), h in sorted(hits.items()) if m == mode}
        allhits = [x for (m, _), h in hits.items() if m == mode for x in h]
        table[mode]["all"] = round(sum(allhits) / len(allhits), 3)
    return {"k": k, "embedder": embedder.name, "queries": len(rows), "recall_at_k": table}


def _rank_of(expected_doc: str, cands) -> int | None:
    """1-based position of the first passage that belongs to the expected document, None if absent."""
    for i, c in enumerate(cands, start=1):
        if c.doc_id == expected_doc:
            return i
    return None


def _ir_metrics(ranks: list[int | None], ks: tuple[int, ...]) -> dict:
    n = len(ranks)
    out = {f"recall@{k}": round(sum(r is not None and r <= k for r in ranks) / n, 3) for k in ks}
    out["mrr"] = round(sum(1.0 / r for r in ranks if r is not None and r <= max(ks)) / n, 3)
    return out


def run_rerank_bench(pool, embedder, settings, reranker, bench: Path | None = None,
                     ks: tuple[int, ...] = (1, 3, 5), rerank_pool: int | None = None) -> dict:
    """Does re-ranking put the right document higher? Same queries, same first stage, with and without the reranker.

    Metrics, per query (the expected document is the label; a passage counts if it belongs to that document):
      recall@k  share of queries whose expected document is among the top k passages
      mrr       mean of 1/rank of the first correct passage (0 if not in the top max(ks)); rewards being FIRST
      ceiling   recall of the candidate pool itself. The reranker only reorders the pool, so this is the best it can do.
    `rerank_pool` is fixed in advance (settings.rerank_pool, default 10) and not tuned on the file being reported."""
    import statistics
    import time

    rows = _rows(bench or ROOT / "evals" / "retrieval_bench.csv")
    rpool = rerank_pool or settings.rerank_pool
    kmax = max(ks)
    base, rer, ceil, flags_seen = [], [], [], []
    per_query, t_base, t_rer = [], [], []
    for r in rows:
        qvec = embedder.embed([r["question"]])[0]
        notes: list[str] = []
        with authorised(pool, [r["roles"]]) as conn:
            t0 = time.perf_counter()
            first = search(conn, r["question"], qvec, mode="hybrid", k=kmax, k_each=settings.k_each, rrf_k=settings.rrf_k)
            t1 = time.perf_counter()
            second = search(conn, r["question"], qvec, mode="hybrid", k=kmax, k_each=settings.k_each, rrf_k=settings.rrf_k,
                            reranker=reranker, rerank_pool=rpool, rerank_timeout_s=None, notes=notes)
            t2 = time.perf_counter()
            wide = search(conn, r["question"], qvec, mode="hybrid", k=rpool, k_each=settings.k_each, rrf_k=settings.rrf_k)
        rb, rr, rc = (_rank_of(r["expected_doc"], x) for x in (first, second, wide))
        base.append(rb), rer.append(rr), ceil.append(rc)
        flags_seen += notes
        t_base.append((t1 - t0) * 1000), t_rer.append((t2 - t1) * 1000)
        per_query.append({"id": r["id"], "type": r["type"], "before": rb, "after": rr, "in_pool": rc is not None})

    def by_type(ranks):
        out = {}
        for t in sorted({r["type"] for r in rows}):
            out[t] = _ir_metrics([x for x, r in zip(ranks, rows) if r["type"] == t], ks)
        return out

    moved_up = [q["id"] for q in per_query if q["after"] and (q["before"] is None or q["after"] < q["before"])]
    moved_down = [q["id"] for q in per_query if q["before"] and (q["after"] is None or q["after"] > q["before"])]
    return {
        "reranker": getattr(reranker, "name", str(reranker)), "embedder": embedder.name, "queries": len(rows),
        "rerank_pool": rpool, "ks": list(ks),
        "first_stage": _ir_metrics(base, ks), "reranked": _ir_metrics(rer, ks),
        "pool_ceiling": {f"recall@{rpool}": round(sum(x is not None for x in ceil) / len(ceil), 3)},
        "by_type": {"first_stage": by_type(base), "reranked": by_type(rer)},
        "moved_up": moved_up, "moved_down": moved_down, "rerank_flags": sorted(set(flags_seen)),
        "latency_ms_median": {"first_stage": round(statistics.median(t_base), 1),
                              "with_rerank": round(statistics.median(t_rer), 1)},
        "per_query": per_query,
    }


def calibrate(pool, embedder, calibration: Path | None = None) -> dict:
    """Choose the semantic gate (cosine_high, cosine_low, min_margin) on evals/calibration.csv.

    Labels:  answer        the corpus can answer it for that role
             refuse_clear  unrelated to the corpus, or answerable only with documents the role may not read
             refuse_hard   the topic is covered but the exact fact is NOT in the documents (hard negatives)

    Rule: 1) hard constraint: zero false answers on refuse_clear (unrelated or restricted questions), then
          2) minimise  loss = HARD_NEGATIVE_COST * false_hard + missed_answers.
    Among all parameter triples with the same minimal loss, the component-wise MEDIAN is used: a value in the middle of
    the optimal region is less fragile than one on its edge. The Pareto frontier is returned so the trade-off is visible.
    """
    rows = _rows(calibration or ROOT / "evals" / "calibration.csv")
    feats = []
    for r in rows:
        qvec = embedder.embed([r["question"]])[0]
        with authorised(pool, [r["roles"]]) as conn:
            top = vector_search(conn, qvec, 20)
        cos1 = float(top[0]["cosine"]) if top else 0.0
        margin = doc_margin(top) or 0.0
        feats.append({"id": r["id"], "label": r["label"], "cosine": round(cos1, 3), "margin": round(margin, 3)})

    def outcome(high, low, mg):
        ans = [f for f in feats if f["label"] == "answer"]
        kept = sum(f["cosine"] >= high or (f["cosine"] >= low and f["margin"] >= mg) for f in ans)
        fc = sum(f["cosine"] >= high or (f["cosine"] >= low and f["margin"] >= mg) for f in feats if f["label"] == "refuse_clear")
        fh = sum(f["cosine"] >= high or (f["cosine"] >= low and f["margin"] >= mg) for f in feats if f["label"] == "refuse_hard")
        return {"answers_kept": kept, "answers_total": len(ans), "false_clear": fc, "false_hard": fh}

    grid = []
    for hi in range(40, 92, 2):
        for lo in range(20, hi + 1, 2):
            for mg in range(0, 21):
                high, low, margin = hi / 100, lo / 100, mg / 100
                grid.append(((high, low, margin), outcome(high, low, margin)))
    feasible = [g for g in grid if g[1]["false_clear"] == 0]
    if not feasible:
        return {"embedder": embedder.name, "recommended": None, "per_query": feats}
    key = lambda g: HARD_NEGATIVE_COST * g[1]["false_hard"] + (g[1]["answers_total"] - g[1]["answers_kept"])  # noqa: E731
    best = min(key(g) for g in feasible)
    optimal = [g for g in feasible if key(g) == best]
    pareto: dict[int, int] = {}
    for g in feasible:
        pareto[g[1]["false_hard"]] = max(pareto.get(g[1]["false_hard"], 0), g[1]["answers_kept"])

    def median(i):
        v = sorted(g[0][i] for g in optimal)
        return v[len(v) // 2]

    centre = (median(0), median(1), median(2))
    nearest = min(optimal, key=lambda g: sum((a - b) ** 2 for a, b in zip(g[0], centre)))
    chosen = nearest[0]

    # For comparison: the best SINGLE cosine threshold (what a simpler gate could achieve).
    single = [(t / 100, outcome(t / 100, t / 100, 0.0)) for t in range(10, 96)]
    single_ok = [x for x in single if x[1]["false_clear"] == 0]
    single_best = min(single_ok, key=lambda x: (HARD_NEGATIVE_COST * x[1]["false_hard"] + x[1]["answers_total"] - x[1]["answers_kept"], x[0])) if single_ok else None
    return {
        "embedder": embedder.name,
        "recommended": {"cosine_high": chosen[0], "cosine_low": chosen[1], "min_margin": chosen[2],
                        **outcome(*chosen), "optimal_triples": len(optimal)},
        "pareto_kept_by_false_hard": dict(sorted(pareto.items())),
        "best_single_threshold": ({"threshold": single_best[0], **single_best[1]} if single_best else None),
        "counts": {label: sum(f["label"] == label for f in feats) for label in ("answer", "refuse_clear", "refuse_hard")},
        "per_query": feats,
    }


def main(assistant) -> int:  # used by the CLI
    report = run_eval(assistant)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    print("use: python -m ragh evals", file=sys.stderr)
    sys.exit(2)
