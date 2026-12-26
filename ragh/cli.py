"""CLI.

  python -m ragh ingest                        load data/corpus into Postgres (embeds every chunk)
  python -m ragh ask "..." --role employee     ask as a role (RLS applies)
  python -m ragh evals [--mode hybrid]         governed-answer evals (exit 1 if a threshold is missed)
  python -m ragh bench                         recall@k: lexical vs vector vs hybrid
  python -m ragh rerank-bench                  recall@k + MRR with vs. without the re-ranking stage
  python -m ragh calibrate                     choose the cosine threshold on the calibration set
  python -m ragh serve [--host H --port P]     start the HTTP API on 127.0.0.1:8000 unless told otherwise
                                               (needs RAGH_API_KEYS, or RAGH_DEMO_KEYS=1 on loopback only)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import MODES, VALID_ROLES, ConfigError, is_loopback, load_settings
from .db import make_pool
from .evals import ROOT, calibrate, run_bench, run_eval, run_rerank_bench, update_baseline
from .factory import build
from .ingest import ingest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ragh")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--corpus", default=str(ROOT / "data" / "corpus"))
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--role", default="employee", choices=VALID_ROLES)
    a.add_argument("--mode", choices=MODES, default=None)
    e = sub.add_parser("evals")
    e.add_argument("--mode", choices=MODES, default=None)
    e.add_argument("--write-baseline", action="store_true", help="record the metrics as the new ratchet floor")
    e.add_argument("--force", action="store_true", help="allow lowering the baseline (document why)")
    b = sub.add_parser("bench")
    b.add_argument("--file", default=None, help="bench CSV (default evals/retrieval_bench.csv)")
    rb = sub.add_parser("rerank-bench", help="recall@k and MRR with vs. without the re-ranking stage")
    rb.add_argument("--file", default=None, help="bench CSV (default evals/retrieval_bench.csv)")
    rb.add_argument("--reranker", choices=("lexical", "crossencoder"), default="crossencoder")
    sub.add_parser("calibrate")
    sv = sub.add_parser("serve")
    sv.add_argument("--host", default=None, help="bind address (default RAGH_HOST or 127.0.0.1; loopback unless you say otherwise)")
    sv.add_argument("--port", type=int, default=None, help="port (default RAGH_PORT or 8000)")
    args = p.parse_args(argv)

    try:
        settings = load_settings()
        if args.cmd == "serve" and (args.host is not None or args.port is not None):
            settings = replace(settings, host=args.host or settings.host,
                               port=args.port if args.port is not None else settings.port).validate()
    except ConfigError as ex:
        print(f"configuration error: {ex}", file=sys.stderr)
        return 2

    if args.cmd == "ingest":
        from .embeddings import make_embedder

        pool = make_pool(settings.dsn_ingest)
        try:
            print(json.dumps(ingest(pool, make_embedder(settings.embedder, settings.embed_model, settings.embed_dim),
                                    Path(args.corpus))))
        finally:
            pool.close()
        return 0

    app = build(settings)
    try:
        if args.cmd == "ask":
            ans = app.assistant.ask(args.question, [args.role], user="cli", mode=args.mode)
            print(f"[{ans.decision}] ({ans.mode}) {ans.text}")
            for c in ans.citations:
                print(f"  [{c['n']}] {c['ref']}  ({c['doc_id']})")
            return 0
        if args.cmd == "evals":
            report = run_eval(app.assistant, mode=args.mode)
            if args.write_baseline:
                update_baseline(report, force=args.force)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["passed"] else 1
        if args.cmd == "bench":
            print(json.dumps(run_bench(app.pool, app.embedder, settings, Path(args.file) if args.file else None), indent=2, ensure_ascii=False))
            return 0
        if args.cmd == "rerank-bench":
            from .rerank import make_reranker

            rr = make_reranker(args.reranker, settings.rerank_model)
            print(json.dumps(run_rerank_bench(app.pool, app.embedder, settings, rr, Path(args.file) if args.file else None),
                             indent=2, ensure_ascii=False))
            return 0
        if args.cmd == "calibrate":
            print(json.dumps(calibrate(app.pool, app.embedder), indent=2, ensure_ascii=False))
            return 0
        if args.cmd == "serve":
            if not settings.api_keys:
                print("refusing to start without API keys: set RAGH_API_KEYS (JSON) or RAGH_DEMO_KEYS=1 for a local demo",
                      file=sys.stderr)
                return 2
            import uvicorn

            from .api import create_app

            if not is_loopback(settings.host):
                print(f"warning: binding to {settings.host}:{settings.port}, which is reachable from the network. This is meant "
                      "for a container behind a published port that is itself bound to 127.0.0.1 or a private network; "
                      "the API keys are the only gate.", file=sys.stderr)
            uvicorn.run(create_app(app.assistant, settings), host=settings.host, port=settings.port, log_level="info")
            return 0
    finally:
        app.close()
    return 0
