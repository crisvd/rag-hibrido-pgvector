"""Probe: would the cross-encoder score make a better CONFIDENCE GATE than the cosine?

The end-to-end evals showed that re-ranking improves the order of the passages but not the number of correct answers,
because the questions that fail are REFUSED by the confidence gate, not mis-ranked. The gate currently uses the cosine
of the best passage. A cross-encoder reads question and passage together, so its score may separate "the passage answers
this" from "the passage is only about the same topic" better. This script measures that, without changing the system:

  * AUROC  : probability that a random answerable question scores higher than a random non-answerable one (0.5 = chance)
  * a single threshold is chosen on evals/calibration.csv with the SAME rule `calibrate` uses (zero false answers on
    clearly out-of-scope/forbidden questions, then minimise 2*false_hard + missed answers) and then applied, unchanged,
    to the held-out evals/gate_heldout.csv.

Usage:  python tools/rerank_gate_probe.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragh.config import load_settings  # noqa: E402
from ragh.db import authorised  # noqa: E402
from ragh.evals import HARD_NEGATIVE_COST  # noqa: E402
from ragh.factory import build  # noqa: E402
from ragh.pii import strip_pii  # noqa: E402
from ragh.rerank import CrossEncoderReranker  # noqa: E402
from ragh.retrieval import search, vector_search  # noqa: E402


def read(name):
    return list(csv.DictReader((ROOT / "evals" / name).open(encoding="utf-8")))


def features(app, reranker, rows, label_of):
    out = []
    for r in rows:
        q = strip_pii(r["question"])
        qvec = app.embedder.embed([q])[0]
        with authorised(app.pool, [r["roles"]]) as conn:
            top_vec = vector_search(conn, qvec, 20)
            cands = search(conn, q, qvec, mode="hybrid", k=5, k_each=20, reranker=reranker, rerank_pool=10)
        out.append({"id": r["id"], "label": label_of(r),
                    "cosine": float(top_vec[0]["cosine"]) if top_vec else 0.0,
                    "rerank": max((c.rerank_score for c in cands if c.rerank_score is not None), default=-99.0)})
    return out


def auroc(feats, key, positive="answer", negatives=("refuse_clear", "refuse_hard")):
    pos = [f[key] for f in feats if f["label"] == positive]
    neg = [f[key] for f in feats if f["label"] in negatives]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def outcome(feats, key, t):
    ans = [f for f in feats if f["label"] == "answer"]
    return {"answers_kept": sum(f[key] >= t for f in ans), "answers_total": len(ans),
            "false_clear": sum(f[key] >= t for f in feats if f["label"] == "refuse_clear"),
            "false_hard": sum(f[key] >= t for f in feats if f["label"] == "refuse_hard")}


def best_threshold(feats, key):
    cands = sorted({f[key] for f in feats})
    cands = [c - 1e-9 for c in cands] + [max(cands) + 1e-6]
    feasible = [(t, outcome(feats, key, t)) for t in cands]
    feasible = [x for x in feasible if x[1]["false_clear"] == 0]
    loss = lambda o: HARD_NEGATIVE_COST * o["false_hard"] + o["answers_total"] - o["answers_kept"]  # noqa: E731
    best = min(loss(o) for _, o in feasible)
    # among equally good thresholds, the middle one (less fragile than an edge), same idea as `calibrate`
    tie = sorted(t for t, o in feasible if loss(o) == best)
    return tie[len(tie) // 2]


def main():
    app = build(load_settings())
    rr = CrossEncoderReranker(load_settings().rerank_model)
    try:
        cal = features(app, rr, read("calibration.csv"), lambda r: r["label"])

        def held_label(r):
            if r["expected_decision"] == "answered":
                return "answer"
            return "refuse_hard" if r["category"] == "hard_negative" else "refuse_clear"

        held = features(app, rr, read("gate_heldout.csv"), held_label)
        report = {"calibration_n": len(cal), "heldout_n": len(held), "signals": {}}
        for key in ("cosine", "rerank"):
            t = best_threshold(cal, key)
            report["signals"][key] = {"auroc_calibration": auroc(cal, key), "auroc_heldout": auroc(held, key),
                                      "threshold_from_calibration": round(t, 3),
                                      "calibration_outcome": outcome(cal, key, t), "heldout_outcome": outcome(held, key, t)}
        print(json.dumps(report, indent=2))
    finally:
        app.close()


if __name__ == "__main__":
    main()
