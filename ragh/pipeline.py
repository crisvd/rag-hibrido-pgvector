"""The governed answer pipeline. Same order of defences as rag-gobernado, with one decisive difference:
authorisation is enforced by the DATABASE (Row-Level Security), not by Python code.

    0. identity must be valid (fail closed)                      -> AuthError
    1. injection check on the question                           -> refused_injection
    2. strip PII from the question (retrieval, embedding, log)
    3. embed + retrieve inside a transaction that declares the roles (RLS filters rows), optionally re-rank the top
       candidates with a cross-encoder (failure => first-stage order + audit flag)
    4. sanitise retrieved text (indirect injection); drop chunks left empty
    5. confidence gate (lexical coverage OR cosine similarity)    -> refused_no_context + hand-off
    6. generate from permitted text, with citations
    7. verify citations                                           -> refused_ungrounded
    8. audit (PII masked). If the audit write fails the request fails: no audit, no answer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import Settings
from .db import authorised, validate_roles
from .embeddings import Embedder
from .generator import ExtractiveGenerator, citations_are_valid, sanitize
from .guard import looks_like_injection
from .pii import mask_pii, strip_pii
from .retrieval import Candidate, has_lexical_evidence, search

REFUSAL_NO_CONTEXT = (
    "No encontre informacion que pueda confirmar con las fuentes a las que tienes acceso. "
    "Te derivo con una persona del area de Personas/TI: ayuda@acme.example."
)
REFUSAL_INJECTION = "No puedo procesar esa solicitud porque intenta modificar mis reglas de funcionamiento."


@dataclass
class Answer:
    decision: str  # answered | refused_no_context | refused_injection | refused_ungrounded
    text: str
    citations: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    mode: str = "hybrid"
    top_cosine: float | None = None


def confident(cands: list[Candidate], settings: Settings, mode: str) -> bool:
    """Is the retrieved evidence good enough to answer from? Each mode only trusts the signals it actually has.

    lexical signal : enough of the question's words appear in the top passage (>= 2 words, or all of them)
    semantic signal: the best cosine is clearly high, OR it is moderately high AND one passage clearly stands out
                     (margin over the runner-up). A question that is "vaguely close to everything" has a small margin.
    """
    if not cands:
        return False
    top = cands[0]
    lexical_ok = has_lexical_evidence(top.coverage, top.matched, settings.min_coverage)
    cosines = [c.cosine for c in cands if c.cosine is not None]
    high, low, min_margin = settings.gate
    semantic_ok = False
    if cosines:
        best, margin = max(cosines), top.vec_margin or 0.0
        semantic_ok = best >= high or (best >= low and margin >= min_margin)
    if mode == "lexical":
        return lexical_ok
    if mode == "vector":
        return semantic_ok
    return lexical_ok or semantic_ok


class Assistant:
    def __init__(self, pool, embedder: Embedder, settings: Settings, generator=None, reranker=None):
        self.pool, self.embedder, self.settings = pool, embedder, settings
        self.reranker = reranker
        self.generator = generator or ExtractiveGenerator()

    def ask(self, question: str, roles, user: str = "anonymous", mode: str | None = None) -> Answer:
        mode = mode or self.settings.mode
        roles = validate_roles(roles)  # raises AuthError: no identity, no answer, nothing logged as "anonymous"
        t0, flags, cands = time.perf_counter(), [], []

        if looks_like_injection(question):
            ans = Answer("refused_injection", REFUSAL_INJECTION, flags=["injection_in_question"], mode=mode)
        else:
            cleaned = strip_pii(question)
            qvec = self.embedder.embed([cleaned])[0]
            with authorised(self.pool, roles) as conn:
                cands = search(conn, cleaned, qvec, mode=mode, k=self.settings.k, k_each=self.settings.k_each,
                               rrf_k=self.settings.rrf_k, min_coverage=self.settings.min_coverage,
                               reranker=self.reranker, rerank_pool=self.settings.rerank_pool,
                               rerank_timeout_s=self.settings.rerank_timeout_s, notes=flags)
            cands, removed = sanitize(cands)
            if removed:
                flags.append(f"injected_sentences_removed:{removed}")
            best = cands[0] if cands else None
            if best is None or not confident(cands, self.settings, mode):
                ans = Answer("refused_no_context", REFUSAL_NO_CONTEXT, flags=flags, mode=mode,
                             top_cosine=best.cosine if best else None)
            else:
                text = self.generator.generate(cleaned, cands)
                if not citations_are_valid(text, len(cands)):
                    ans = Answer("refused_ungrounded", REFUSAL_NO_CONTEXT, flags=flags + ["ungrounded_output"],
                                 mode=mode, top_cosine=best.cosine)
                else:
                    cites = [{"n": i, "doc_id": c.doc_id, "ref": c.ref}
                             for i, c in enumerate(cands, start=1) if f"[{i}]" in text]
                    ans = Answer("answered", text, cites, flags, mode, best.cosine)

        self._audit(user, roles, question, ans, (time.perf_counter() - t0) * 1000)
        return ans

    def _audit(self, user: str, roles, question: str, ans: Answer, latency_ms: float) -> None:
        with self.pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    "INSERT INTO audit_log (user_id, roles, question_masked, decision, mode, sources, flags, top_cosine, latency_ms)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (user, ",".join(roles), mask_pii(question)[:500], ans.decision, ans.mode,
                     sorted({c["doc_id"] for c in ans.citations}), ans.flags, ans.top_cosine, round(latency_ms, 2)),
                )
