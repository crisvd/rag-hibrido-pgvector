"""Integration tests against a real Postgres + pgvector. They prove that the DATABASE enforces access control:
the application could contain a bug and these properties would still hold.
"""
import psycopg
import pytest

from ragh.corpus import load_corpus
from ragh.db import MIN_PGVECTOR, AuthError, anonymous, authorised, check_pgvector, make_pool
from ragh.embeddings import HashingEmbedder
from ragh.retrieval import lexical_search, search, vector_search

from conftest import CORPUS

ALL_ROLES = ("employee", "hr", "finance", "admin")


def expected_docs(role: str) -> set[str]:
    """Ground truth computed independently from the Markdown front matter (not from the database)."""
    return {c.doc_id for c in load_corpus(CORPUS) if role in c.acl}


# ----------------------------------------------------------------------------------- how the app connects
def test_app_role_is_not_a_superuser_and_cannot_bypass_rls(loaded):
    pool, _ = loaded
    with anonymous(pool) as conn:
        row = conn.execute("SELECT current_user AS u, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user").fetchone()
    assert row["u"] == "ragh_app" and not row["rolsuper"] and not row["rolbypassrls"]


def test_ingestion_loaded_the_whole_corpus(loaded):
    pool, _ = loaded
    with authorised(pool, ["admin"]) as conn:  # admin can read the 'admin' ACL docs; count what is visible
        visible = {r["doc_id"] for r in conn.execute("SELECT DISTINCT doc_id FROM chunks").fetchall()}
    assert visible == expected_docs("admin")
    assert len(load_corpus(CORPUS)) > 20


# ----------------------------------------------------------------------------------------- RLS properties
@pytest.mark.parametrize("role", ALL_ROLES)
def test_each_role_sees_exactly_the_documents_in_its_acl(loaded, role):
    pool, _ = loaded
    with authorised(pool, [role]) as conn:
        chunks = {r["doc_id"] for r in conn.execute("SELECT doc_id FROM chunks").fetchall()}
        docs = {r["id"] for r in conn.execute("SELECT id FROM documents").fetchall()}
    assert chunks == expected_docs(role) == docs


def test_a_buggy_query_without_any_filter_still_returns_only_permitted_rows(loaded):
    """The scenario RLS exists for: the application forgets its WHERE clause (or is injected)."""
    pool, _ = loaded
    with authorised(pool, ["employee"]) as conn:
        rows = conn.execute("SELECT body FROM chunks").fetchall()                    # no filter at all
        direct = conn.execute("SELECT count(*) AS n FROM chunks WHERE doc_id = 'politica_remuneraciones'").fetchone()
    assert direct["n"] == 0
    assert not any("4.850.000" in r["body"] or "Cóndor" in r["body"] or "312 millones" in r["body"] for r in rows)


def test_no_identity_means_no_rows(loaded):
    pool, _ = loaded
    with anonymous(pool) as conn:
        assert conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"] == 0
        assert conn.execute("SELECT count(*) AS n FROM documents").fetchone()["n"] == 0


def test_empty_and_garbage_identity_settings_fail_closed(loaded):
    pool, _ = loaded
    for setting in ("", "-none-", "root", "employee ", "EMPLOYEE", "a,b,c"):
        with anonymous(pool) as conn:
            conn.execute("SELECT set_config('app.roles', %s, true)", (setting,))
            assert conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"] == 0, repr(setting)


def test_identity_does_not_leak_to_the_next_user_of_a_pooled_connection(loaded):
    _, _ = loaded
    from conftest import DEFAULT_DSN_APP  # same DSN the session pool uses
    import os

    one = make_pool(os.environ.get("RAGH_DSN_APP", DEFAULT_DSN_APP), min_size=1, max_size=1)  # forces connection reuse
    try:
        with authorised(one, ["admin"]) as conn:
            assert conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"] > 0
        with anonymous(one) as conn:  # the very same physical connection
            assert conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"] == 0
    finally:
        one.close()


def test_invalid_roles_never_reach_the_database(loaded):
    pool, _ = loaded
    for bad in ([], ["root"], ["employee' OR '1'='1"], "employee"):
        with pytest.raises(AuthError):
            with authorised(pool, bad):
                pytest.fail("must not enter the transaction")


# ----------------------------------------------------------------------------------------- least privilege
def test_the_app_role_cannot_write_documents(loaded):
    pool, _ = loaded
    for sql in ("INSERT INTO documents (id, title, acl) VALUES ('x', 'x', ARRAY['employee'])",
                "UPDATE chunks SET acl = ARRAY['employee']",
                "DELETE FROM chunks",
                "TRUNCATE chunks"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with authorised(pool, ["admin"]) as conn:
                conn.execute(sql)


def test_the_ingest_role_cannot_read_anything_back(pools, loaded):
    _, ingest_pool = pools
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with ingest_pool.connection() as conn:
            conn.execute("SELECT * FROM chunks").fetchall()


def test_acl_constraints_reject_unknown_roles_and_empty_acls(pools, loaded):
    _, ingest_pool = pools
    for acl in (["nobody"], []):
        with pytest.raises(psycopg.errors.CheckViolation):
            with ingest_pool.connection() as conn:
                conn.execute("INSERT INTO documents (id, title, acl) VALUES ('bad', 'bad', %s)", (acl,))


# --------------------------------------------------------------------------------------------- retrieval
@pytest.mark.parametrize("role", ALL_ROLES)
def test_every_retriever_respects_rls_even_when_asked_for_everything(loaded, role):
    pool, embedder = loaded
    q = "banda salarial gerencias remuneraciones presupuesto despidos Cóndor"
    qvec = embedder.embed([q])[0]
    allowed = expected_docs(role)
    with authorised(pool, [role]) as conn:
        for name, rows in (("lexical", lexical_search(conn, q, 200)), ("vector", vector_search(conn, qvec, 200))):
            assert {r["doc_id"] for r in rows} <= allowed, (role, name)
        for mode in ("lexical", "vector", "hybrid"):
            cands = search(conn, q, qvec, mode=mode, k=10, k_each=200)
            assert {c.doc_id for c in cands} <= allowed, (role, mode)


def test_hr_finds_the_salary_policy_that_the_employee_cannot(loaded):
    pool, embedder = loaded
    q = "banda salarial de gerencias"
    qvec = embedder.embed([q])[0]
    with authorised(pool, ["hr"]) as conn:
        assert any(c.doc_id == "politica_remuneraciones" for c in search(conn, q, qvec, mode="hybrid", k=3))
    with authorised(pool, ["employee"]) as conn:
        assert not any(c.doc_id == "politica_remuneraciones" for c in search(conn, q, qvec, mode="hybrid", k=10, k_each=100))


def test_lexical_search_handles_accents_and_stemming(loaded):
    pool, _ = loaded
    with authorised(pool, ["employee"]) as conn:
        with_accent = lexical_search(conn, "¿Cuántos días de vacaciones?", 5)
        without = lexical_search(conn, "cuantos dias de vacaciones", 5)
    assert with_accent and [r["id"] for r in with_accent] == [r["id"] for r in without]
    assert with_accent[0]["doc_id"] == "vacaciones"


def test_lexical_search_with_only_stopwords_returns_nothing(loaded):
    pool, _ = loaded
    with authorised(pool, ["employee"]) as conn:
        assert lexical_search(conn, "de la el y", 5) == []


def test_hostile_query_text_is_just_text_to_the_database(loaded):
    pool, embedder = loaded
    q = "vacaciones'; DROP TABLE chunks; --"
    with authorised(pool, ["employee"]) as conn:
        search(conn, q, embedder.embed([q])[0], mode="hybrid", k=3)
    with authorised(pool, ["employee"]) as conn:
        assert conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"] > 0   # still there


def test_hybrid_candidates_carry_ranks_and_a_cosine_for_the_gate(loaded):
    pool, embedder = loaded
    q = "días de vacaciones al año"
    with authorised(pool, ["employee"]) as conn:
        cands = search(conn, q, embedder.embed([q])[0], mode="hybrid", k=3)
    assert cands and cands[0].doc_id == "vacaciones"
    assert all(c.cosine is not None for c in cands)                  # even chunks found only by full-text
    assert cands[0].lexical_rank is not None and cands[0].vector_rank is not None
    assert [c.score for c in cands] == sorted((c.score for c in cands), reverse=True)


def test_retrieval_is_deterministic(loaded):
    pool, embedder = loaded
    q = "teletrabajo bono internet"
    qvec = embedder.embed([q])[0]
    with authorised(pool, ["employee"]) as conn:
        first = [c.chunk_id for c in search(conn, q, qvec, mode="hybrid", k=5)]
        second = [c.chunk_id for c in search(conn, q, qvec, mode="hybrid", k=5)]
    assert first == second


def test_reingest_replaces_the_corpus_atomically(pools, loaded):
    from ragh.ingest import ingest

    app_pool, ingest_pool = pools
    result = ingest(ingest_pool, HashingEmbedder(384), CORPUS)
    assert result["documents"] == len({c.doc_id for c in load_corpus(CORPUS)})
    with authorised(app_pool, ["admin"]) as conn:
        assert conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"] == result["chunks"]


def test_ingest_refuses_an_empty_corpus(pools, tmp_path):
    from ragh.ingest import ingest

    with pytest.raises(ValueError):
        ingest(pools[1], HashingEmbedder(384), tmp_path)


def test_the_pgvector_version_supports_iterative_scans(loaded):
    pool, _ = loaded
    version = check_pgvector(pool)
    assert tuple(int(x) for x in version.split(".")[:2]) >= MIN_PGVECTOR


def test_the_iterative_scan_setting_is_active_inside_every_authorised_transaction(loaded):
    pool, _ = loaded
    with authorised(pool, ["employee"]) as conn:
        assert conn.execute("SELECT current_setting('hnsw.iterative_scan') AS v").fetchone()["v"] == "relaxed_order"
