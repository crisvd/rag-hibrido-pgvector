"""Diagnostic: for every query, show the top vector candidates (cosine, margin to the runner-up) and which chunks the
full-text channel returned. Used to understand WHY a gate or a fusion step failed before changing anything."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragh.config import load_settings  # noqa: E402
from ragh.db import authorised  # noqa: E402
from ragh.factory import build  # noqa: E402
from ragh.retrieval import lexical_overlap, lexical_search, vector_search  # noqa: E402


def rows_from(path, label_col):
    return list(csv.DictReader((ROOT / path).open(encoding="utf-8")))


def main(files):
    app = build(load_settings())
    try:
        for path in files:
            print(f"\n##### {path}")
            for r in rows_from(path, None):
                roles = r.get("roles") or r.get("role")
                q = r["question"]
                label = r.get("label") or r.get("expected_decision") or r.get("type")
                qvec = app.embedder.embed([q])[0]
                with authorised(app.pool, [roles]) as conn:
                    vec = vector_search(conn, qvec, 3)
                    lex = lexical_search(conn, q, 5)
                v1 = vec[0]
                margin = float(v1["cosine"]) - float(vec[1]["cosine"]) if len(vec) > 1 else 0.0
                cov, matched = lexical_overlap(q, v1["title"], v1["section"], v1["body"])
                lex_docs = [(x["doc_id"], round(float(x["fts_score"]), 3)) for x in lex[:3]]
                print(f"{r['id']:5} {str(label)[:22]:22} cos={float(v1['cosine']):.3f} margin={margin:.3f} "
                      f"top={v1['doc_id']:<22} lexcov={cov:.2f}/{matched} | lex={lex_docs} | {q[:48]}")
    finally:
        app.close()


if __name__ == "__main__":
    main(sys.argv[1:] or ["evals/calibration.csv"])
