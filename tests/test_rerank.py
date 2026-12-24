"""Re-ranking tests. The first block needs no database, no model and no network; the last block needs Postgres."""
import time

import pytest

from ragh.config import ConfigError, Settings, load_settings
from ragh.rerank import LexicalReranker, make_reranker, passage_text, rerank_candidates
from ragh.retrieval import Candidate


def cand(i: int, text: str, title: str = "T", section: str = "S", score: float = 1.0) -> Candidate:
    return Candidate(i, f"doc{i}", title, section, text, score)


class Fixed:
    """A reranker that returns scores we choose."""
    name = "fixed"

    def __init__(self, scores):
        self.scores = scores

    def score(self, query, passages):
        return list(self.scores)


class Boom:
    name = "boom"

    def score(self, query, passages):
        raise RuntimeError("onnx exploded")


class Slow:
    name = "slow"

    def score(self, query, passages):
        time.sleep(1.0)
        return [0.0] * len(passages)


# ------------------------------------------------------------------------------------------------ order
def test_candidates_are_reordered_by_score_and_remember_where_they_were():
    cands = [cand(1, "a"), cand(2, "b"), cand(3, "c")]
    out, flags = rerank_candidates(Fixed([0.1, 0.9, 0.5]), "q", cands)
    assert [c.chunk_id for c in out] == [2, 3, 1] and flags == []
    assert [c.fused_rank for c in out] == [2, 3, 1]
    assert out[0].rerank_score == pytest.approx(0.9)


def test_ties_keep_the_first_stage_order():
    out, _ = rerank_candidates(Fixed([0.5, 0.5, 0.5]), "q", [cand(1, "a"), cand(2, "b"), cand(3, "c")])
    assert [c.chunk_id for c in out] == [1, 2, 3]


def test_the_reranker_returns_the_same_candidates_it_received():
    """It can reorder but never add a passage: this is what keeps Row-Level Security intact."""
    cands = [cand(i, f"t{i}") for i in range(1, 6)]
    out, _ = rerank_candidates(Fixed([5, 1, 4, 2, 3]), "q", cands)
    assert sorted(c.chunk_id for c in out) == [1, 2, 3, 4, 5]
    assert {c.text for c in out} == {c.text for c in cands}


def test_no_reranker_or_no_candidates_is_a_no_op():
    cands = [cand(1, "a"), cand(2, "b")]
    assert rerank_candidates(None, "q", cands) == (cands, [])
    assert rerank_candidates(Fixed([]), "q", []) == ([], [])


# ---------------------------------------------------------------------------------------- failure policy
def test_an_exception_degrades_to_the_first_stage_order_with_a_flag():
    cands = [cand(1, "a"), cand(2, "b")]
    out, flags = rerank_candidates(Boom(), "q", cands)
    assert [c.chunk_id for c in out] == [1, 2] and flags == ["rerank_failed"]
    assert all(c.rerank_score is None for c in out)


@pytest.mark.parametrize("bad", [[0.1], [0.1, 0.2, 0.3], [float("nan"), 0.2], [float("inf"), 0.2], ["x", 0.2]])
def test_garbage_scores_are_treated_as_a_failure(bad):
    out, flags = rerank_candidates(Fixed(bad), "q", [cand(1, "a"), cand(2, "b")])
    assert [c.chunk_id for c in out] == [1, 2] and flags == ["rerank_failed"]


def test_a_slow_reranker_is_abandoned_after_the_timeout():
    t0 = time.perf_counter()
    out, flags = rerank_candidates(Slow(), "q", [cand(1, "a"), cand(2, "b")], timeout_s=0.1)
    assert time.perf_counter() - t0 < 0.8          # we did not wait for the full second
    assert [c.chunk_id for c in out] == [1, 2] and flags == ["rerank_timeout"]


def test_a_fast_reranker_inside_the_timeout_is_used():
    out, flags = rerank_candidates(Fixed([0.1, 0.9]), "q", [cand(1, "a"), cand(2, "b")], timeout_s=5)
    assert [c.chunk_id for c in out] == [2, 1] and flags == []


# -------------------------------------------------------------------------------------- lexical stand-in
def test_lexical_reranker_prefers_the_passage_with_the_question_words():
    r = LexicalReranker()
    s = r.score("cuantos dias de vacaciones", ["Los dias de vacaciones son quince", "Horario de la mesa de ayuda"])
    assert s[0] > s[1]


def test_lexical_reranker_is_deterministic_and_handles_empty_input():
    r = LexicalReranker()
    assert r.score("vacaciones", ["a vacaciones", "b"]) == r.score("vacaciones", ["a vacaciones", "b"])
    assert r.score("", ["x", "y"]) == [0.0, 0.0]
    assert r.score("vacaciones", []) == []


def test_passage_text_includes_title_and_section():
    assert passage_text(cand(1, "cuerpo", title="Beneficios", section="Matrimonio")) == "Beneficios. Matrimonio. cuerpo"


# ------------------------------------------------------------------------------------------------ config
def test_make_reranker_names():
    assert make_reranker("none") is None
    assert isinstance(make_reranker("lexical"), LexicalReranker)
    assert make_reranker("crossencoder").name.startswith("cross-encoder:")   # lazy: nothing is downloaded here
    with pytest.raises(ValueError):
        make_reranker("magic")


def test_settings_validate_the_rerank_options():
    assert Settings(embedder="hashing").validate().rerank == "none"            # off by default
    with pytest.raises(ConfigError):
        Settings(embedder="hashing", rerank="magic").validate()
    with pytest.raises(ConfigError):
        Settings(embedder="hashing", rerank="lexical", k=3, rerank_pool=2).validate()      # pool smaller than k
    with pytest.raises(ConfigError):
        Settings(embedder="hashing", rerank="lexical", rerank_pool=50, k_each=20).validate()   # pool bigger than k_each
    with pytest.raises(ConfigError):
        Settings(embedder="hashing", rerank="lexical", rerank_timeout_s=0).validate()
    Settings(embedder="hashing", k_each=5, rerank="none").validate()           # pool is ignored while re-ranking is off


def test_environment_variables_reach_the_settings():
    s = load_settings({"RAGH_EMBEDDER": "hashing", "RAGH_RERANK": "lexical", "RAGH_RERANK_POOL": "8",
                       "RAGH_RERANK_TIMEOUT_S": "2.5"})
    assert (s.rerank, s.rerank_pool, s.rerank_timeout_s) == ("lexical", 8, 2.5)


# ------------------------------------------------------------------------------------- with Postgres + RLS
@pytest.mark.parametrize("role", ["employee", "hr", "finance", "admin"])
def test_reranking_never_surfaces_a_document_the_role_cannot_read(loaded, role):
    from conftest import CORPUS
    from ragh.corpus import load_corpus
    from ragh.db import authorised
    from ragh.retrieval import search

    pool, embedder = loaded
    allowed = {c.doc_id for c in load_corpus(CORPUS) if role in c.acl}
    q = "banda salarial gerencias remuneraciones presupuesto despidos"
    with authorised(pool, [role]) as conn:
        out = search(conn, q, embedder.embed([q])[0], mode="hybrid", k=10, k_each=200,
                     reranker=LexicalReranker(), rerank_pool=50)
    assert {c.doc_id for c in out} <= allowed


def test_a_failing_reranker_still_returns_the_first_stage_result_and_reports_it(loaded):
    from ragh.db import authorised
    from ragh.retrieval import search

    pool, embedder = loaded
    q = "cuantos dias de vacaciones tengo"
    qvec = embedder.embed([q])[0]
    notes: list[str] = []
    with authorised(pool, ["employee"]) as conn:
        plain = search(conn, q, qvec, mode="hybrid", k=3)
        degraded = search(conn, q, qvec, mode="hybrid", k=3, reranker=Boom(), rerank_pool=10, notes=notes)
    assert [c.chunk_id for c in degraded] == [c.chunk_id for c in plain] and notes == ["rerank_failed"]


def test_assistant_audits_a_reranker_failure(loaded, settings):
    from dataclasses import replace

    from ragh.pipeline import Assistant

    pool, embedder = loaded
    st = replace(settings, rerank="lexical")
    ans = Assistant(pool, embedder, st, reranker=Boom()).ask("cuantos dias de vacaciones tengo", ["employee"], user="t")
    assert "rerank_failed" in ans.flags
