"""Hybrid retrieval over Postgres.

    lexical  : Postgres full-text search (Spanish stemming + unaccent), ranked with ts_rank_cd
    vector   : pgvector cosine distance on sentence embeddings (understands synonyms/paraphrases)
    hybrid   : both, fused with Reciprocal Rank Fusion (RRF)

NOTE there is no permission logic here. Every function runs on a connection that came from `db.authorised()`, so
Row-Level Security has already limited the rows. A restricted chunk cannot appear in any ranking, score or statistic.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .text import STOPWORDS, normalize, tokens

_WORD = re.compile(r"[a-z0-9]+")
MAX_QUERY_TERMS = 12

LEXICAL_SQL = """
SELECT id, doc_id, title, section, body, ts_rank_cd(tsv, q) AS fts_score
FROM chunks, to_tsquery('spanish', f_unaccent(%s)) AS q
WHERE tsv @@ q
ORDER BY fts_score DESC, id
LIMIT %s
"""

VECTOR_SQL = """
SELECT id, doc_id, title, section, body, 1 - (embedding <=> %s) AS cosine
FROM chunks
ORDER BY embedding <=> %s, id
LIMIT %s
"""

COSINE_FOR_IDS_SQL = "SELECT id, 1 - (embedding <=> %s) AS cosine FROM chunks WHERE id = ANY(%s)"


@dataclass(frozen=True)
class Candidate:
    chunk_id: int
    doc_id: str
    title: str
    section: str
    text: str
    score: float                      # the score used for the final order (RRF in hybrid mode)
    lexical_rank: int | None = None   # 1-based position in the full-text ranking, None if not retrieved by it
    vector_rank: int | None = None
    fts_score: float | None = None
    cosine: float | None = None
    coverage: float = 0.0             # share of the question's content terms present in the chunk
    matched: int = 0                  # how many distinct question terms are present
    vec_margin: float | None = None   # query-level: cosine(best passage) - cosine(best passage of ANOTHER document)
    rerank_score: float | None = None  # cross-encoder score, only when a reranker ran (scale depends on the model)
    fused_rank: int | None = None      # 1-based position BEFORE re-ranking, only when a reranker ran

    @property
    def ref(self) -> str:
        return f"{self.title} > {self.section}"


def query_terms(question: str) -> list[str]:
    """Content words of the question, accent-free, deduplicated, capped. Only [a-z0-9] survives, which is what makes
    it safe to splice into a tsquery (no operators, no quotes, no injection)."""
    seen, out = set(), []
    for w in _WORD.findall(normalize(question)):
        if len(w) < 2 or w in STOPWORDS or w in seen:
            continue
        seen.add(w)
        out.append(w)
    return out[:MAX_QUERY_TERMS]


def build_tsquery(question: str) -> str | None:
    """OR-query ('vacaciones | dias | anio'). AND semantics would be too strict for natural questions: the ranking
    already rewards chunks that contain more of the terms."""
    terms = query_terms(question)
    return " | ".join(terms) if terms else None


def rrf_fuse(rankings: dict[str, list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank_in_ranker(d)).

    It combines rankers whose raw scores are not comparable (ts_rank vs. cosine) using only the *positions*.
    k damps the influence of the very top ranks (60 is the value from the original paper)."""
    scores: dict[int, float] = defaultdict(float)
    for ranked_ids in rankings.values():
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] += 1.0 / (k + rank)
    return dict(scores)


def doc_margin(vector_rows: list[dict]) -> float | None:
    """Cosine gap between the best passage and the best passage of a DIFFERENT document.

    Two sections of the same document are not competitors: a question about marriage leave is well served when three
    sections of 'Benefits' score alike. What signals ambiguity is another document scoring almost as well.
    If every hit is from one document the best passage is uncontested and the margin equals its cosine."""
    if not vector_rows:
        return None
    top = vector_rows[0]
    other = next((r for r in vector_rows[1:] if r["doc_id"] != top["doc_id"]), None)
    return float(top["cosine"]) - (float(other["cosine"]) if other else 0.0)


def lexical_overlap(question: str, title: str, section: str, text: str) -> tuple[float, int]:
    """(coverage, matched) of the question's content terms in a chunk, using the same stemmer as rag-gobernado."""
    q = set(tokens(question))
    if not q:
        return 0.0, 0
    present = len(q & set(tokens(f"{title} {section} {text}")))
    return present / len(q), present


def lexical_search(conn, question: str, k: int) -> list[dict]:
    q = build_tsquery(question)
    if q is None:
        return []
    return conn.execute(LEXICAL_SQL, (q, k)).fetchall()


def vector_search(conn, qvec: np.ndarray, k: int) -> list[dict]:
    return conn.execute(VECTOR_SQL, (qvec, qvec, k)).fetchall()


def has_lexical_evidence(coverage: float, matched: int, min_coverage: float = 0.5) -> bool:
    """Enough of the question's words really appear in the chunk (>= 2 words, or all of them)?"""
    return coverage >= min_coverage and (matched >= 2 or coverage == 1.0)


def search(conn, question: str, qvec: np.ndarray, *, mode: str = "hybrid", k: int = 3, k_each: int = 20,
           rrf_k: int = 60, min_coverage: float = 0.5, filter_lexical: bool = True,
           reranker=None, rerank_pool: int = 10, rerank_timeout_s: float | None = None,
           notes: list[str] | None = None) -> list[Candidate]:
    """First-stage retrieval, then (optionally) a second-stage re-ranking of the top `rerank_pool` candidates.

    `notes` is an out-parameter: when the reranker fails or times out, its flag is appended there and the first-stage
    order is returned, so a caller can record the degradation without the return type changing."""
    lexical = lexical_search(conn, question, k_each) if mode in ("lexical", "hybrid") else []
    vector = vector_search(conn, qvec, k_each) if mode in ("vector", "hybrid") else []
    vec_margin = doc_margin(vector)

    # Full-text search on a natural-language question matches common words ('dias', 'empresa') and produces weak hits.
    # In hybrid mode only lexical hits with real evidence take part in the fusion: the lexical channel is the
    # HIGH-PRECISION channel (exact wording), the vector channel the HIGH-RECALL one (meaning).
    fused_lexical = lexical
    if mode == "hybrid" and filter_lexical:
        fused_lexical = [r for r in lexical
                         if has_lexical_evidence(*lexical_overlap(question, r["title"], r["section"], r["body"]), min_coverage)]

    rows: dict[int, dict] = {r["id"]: r for r in lexical}
    for r in vector:
        rows.setdefault(r["id"], r)
    lex_rank = {r["id"]: i for i, r in enumerate(fused_lexical if mode == "hybrid" else lexical, start=1)}
    vec_rank = {r["id"]: i for i, r in enumerate(vector, start=1)}
    fts = {r["id"]: float(r["fts_score"]) for r in lexical}
    cos = {r["id"]: float(r["cosine"]) for r in vector}

    if mode == "hybrid":
        scores = rrf_fuse({"lexical": [r["id"] for r in fused_lexical], "vector": [r["id"] for r in vector]}, rrf_k)
    elif mode == "lexical":
        scores = {r["id"]: float(r["fts_score"]) for r in lexical}
    else:
        scores = {r["id"]: float(r["cosine"]) for r in vector}

    n_top = max(k, rerank_pool) if reranker is not None else k   # the reranker needs a pool wider than the final k
    top = sorted(scores, key=lambda cid: (-scores[cid], cid))[:n_top]
    missing = [cid for cid in top if cid not in cos]
    if missing and mode != "lexical":  # chunks found only by full-text still get a cosine, for the confidence gate
        for r in conn.execute(COSINE_FOR_IDS_SQL, (qvec, missing)).fetchall():
            cos[r["id"]] = float(r["cosine"])

    out = []
    for cid in top:
        r = rows[cid]
        coverage, matched = lexical_overlap(question, r["title"], r["section"], r["body"])
        out.append(Candidate(cid, r["doc_id"], r["title"], r["section"], r["body"], scores[cid],
                             lex_rank.get(cid), vec_rank.get(cid), fts.get(cid), cos.get(cid), coverage, matched, vec_margin))
    if reranker is not None:
        from .rerank import rerank_candidates

        out, flags = rerank_candidates(reranker, question, out, timeout_s=rerank_timeout_s)
        if notes is not None:
            notes.extend(flags)
    return out[:k]
