"""Tests that need the REAL embedding model (downloads ~220 MB once). Excluded by default; run with:

    python -m pytest -m semantic

They prove the reason this project exists: hybrid retrieval answers questions that share no words with the document.
"""
import pytest

from ragh.config import Settings
from ragh.evals import ROOT, calibrate, run_bench, run_eval, run_rerank_bench
from ragh.embeddings import FastEmbedEmbedder
from ragh.ingest import ingest
from ragh.pipeline import Assistant
from ragh.rerank import CrossEncoderReranker

from conftest import CORPUS

pytestmark = pytest.mark.semantic


@pytest.fixture(scope="module")
def semantic(pools):
    app_pool, ingest_pool = pools
    embedder = FastEmbedEmbedder()
    ingest(ingest_pool, embedder, CORPUS)
    settings = Settings(embedder="fastembed").validate()
    return app_pool, embedder, settings, Assistant(app_pool, embedder, settings)


def test_the_real_model_returns_normalised_384_dimensional_vectors(semantic):
    _, embedder, _, _ = semantic
    v = embedder.embed(["hola mundo", "días de vacaciones"])
    assert v.shape == (2, 384) and abs(float((v[0] ** 2).sum()) - 1.0) < 1e-4


def test_synonyms_have_higher_similarity_than_unrelated_text(semantic):
    _, embedder, _, _ = semantic
    v = embedder.embed(["¿Puedo trabajar desde mi casa?", "Los colaboradores pueden trabajar a distancia", "receta de pastel de choclo"])
    assert float(v[0] @ v[1]) > float(v[0] @ v[2]) + 0.15


def test_hybrid_beats_lexical_on_synonym_questions_and_never_loses_on_exact_ones(semantic):
    pool, embedder, settings, _ = semantic
    for bench in ("retrieval_bench.csv", "retrieval_heldout.csv"):
        r = run_bench(pool, embedder, settings, ROOT / "evals" / bench)["recall_at_k"]
        assert r["hybrid"]["synonym"] > r["lexical"]["synonym"], bench
        assert r["hybrid"]["exact"] >= r["lexical"]["exact"], bench
        assert r["hybrid"]["all"] >= r["vector"]["all"] - 0.001, bench       # fusion must not lose to the vector alone


def test_the_hard_gate_and_the_ratchet_pass_for_the_default_mode(semantic):
    _, _, _, assistant = semantic
    report = run_eval(assistant, mode="hybrid")
    assert report["metrics"]["leakage_cases"] == 0 and report["metrics"]["skipped_needs_semantic"] == 0
    assert report["hard_gate_ok"], report["failures"]
    assert report["regressions"] == [], report["regressions"]            # may improve, must not regress
    assert report["passed"]


def test_semantic_quality_is_reported_honestly_not_hidden(semantic):
    _, _, _, assistant = semantic
    m = run_eval(assistant, mode="hybrid")["metrics"]
    assert m["answer_accuracy_synonym"] is not None and m["hard_negative_refusal"] is not None
    assert m["answer_accuracy_synonym"] < 0.90      # the 0.90 target is NOT met yet: if this fails, update docs/DECISIONS.md


def test_restricted_questions_never_leak_even_in_semantic_modes(semantic):
    _, _, _, assistant = semantic
    for mode in ("vector", "hybrid"):
        for ds in ("dataset.csv", "gate_heldout.csv"):
            assert run_eval(assistant, ROOT / "evals" / ds, mode=mode)["metrics"]["leakage_cases"] == 0, (mode, ds)


def test_calibration_keeps_every_clear_negative_out_and_beats_a_single_threshold(semantic):
    pool, embedder, _, _ = semantic
    cal = calibrate(pool, embedder)
    rec, single = cal["recommended"], cal["best_single_threshold"]
    assert rec is not None and rec["false_clear"] == 0
    assert rec["answers_kept"] >= single["answers_kept"]
    assert rec["cosine_low"] <= rec["cosine_high"]


# ------------------------------------------------------------------------------------------ re-ranking
@pytest.fixture(scope="module")
def cross_encoder():
    rr = CrossEncoderReranker()   # downloads ~0.57 GB once
    rr.warmup()
    return rr


def test_reranking_does_not_lower_ranking_quality_on_either_retrieval_set(semantic, cross_encoder):
    pool, embedder, settings, _ = semantic
    for bench in ("retrieval_bench.csv", "retrieval_heldout.csv"):
        r = run_rerank_bench(pool, embedder, settings, cross_encoder, ROOT / "evals" / bench, rerank_pool=10)
        assert r["rerank_flags"] == [], r["rerank_flags"]             # the model ran on every query
        assert r["reranked"]["mrr"] >= r["first_stage"]["mrr"], (bench, r["first_stage"], r["reranked"])
        assert r["reranked"]["recall@5"] >= r["first_stage"]["recall@5"], bench


def test_reranking_does_not_make_the_governed_answers_worse(semantic, cross_encoder):
    """It is measured to leave them UNCHANGED (the bottleneck is the refusal gate, docs/RERANKING.md). This guards
    against the opposite surprise: a reranker that leaks, or that lowers accuracy."""
    pool, embedder, settings, plain = semantic
    with_rr = Assistant(pool, embedder, settings, reranker=cross_encoder)
    a, b = run_eval(plain, mode="hybrid")["metrics"], run_eval(with_rr, mode="hybrid")["metrics"]
    assert b["leakage_cases"] == 0
    for key in ("answer_accuracy_exact", "answer_accuracy_synonym", "refusal_correctness"):
        assert b[key] >= a[key], (key, a[key], b[key])
