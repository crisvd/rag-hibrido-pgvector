-- rag-hibrido-pgvector: schema, roles and Row-Level Security.
-- Runs once, as the superuser, when the Postgres container initialises an EMPTY data directory.
-- To re-run it:  docker compose down -v && docker compose up -d
--
-- DEMO CREDENTIALS BELOW ARE FOR LOCAL DEVELOPMENT ONLY. The compose file binds Postgres to 127.0.0.1.
-- In any real deployment: strong secrets from a secret manager, TLS, and no hard-coded passwords in SQL.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS unaccent;

-- ---------------------------------------------------------------------------------------------- roles
-- ragh_owner : owns the tables (migrations). NOLOGIN: nobody connects as the owner at runtime.
-- ragh_app   : what the API uses. Can only READ through RLS and append to the audit log.
-- ragh_ingest: what the ingestion job uses. Can only INSERT/TRUNCATE; cannot read rows back.
-- None of them is a superuser or has BYPASSRLS, so RLS cannot be skipped by a bug in the application.
CREATE ROLE ragh_owner  NOLOGIN;
CREATE ROLE ragh_app    LOGIN PASSWORD 'ragh_app_dev'    NOSUPERUSER NOBYPASSRLS;
CREATE ROLE ragh_ingest LOGIN PASSWORD 'ragh_ingest_dev' NOSUPERUSER NOBYPASSRLS;

GRANT USAGE, CREATE ON SCHEMA public TO ragh_owner;
GRANT USAGE ON SCHEMA public TO ragh_app, ragh_ingest;

SET ROLE ragh_owner;

-- unaccent() is only STABLE, so it cannot be used in a generated column. This is the standard wrapper that
-- pins the dictionary and declares it IMMUTABLE (safe here: the dictionary never changes at runtime).
CREATE FUNCTION f_unaccent(text) RETURNS text
    LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT
    AS $$ SELECT public.unaccent('public.unaccent'::regdictionary, $1) $$;

-- ---------------------------------------------------------------------------------------------- tables
-- The set of valid roles is enforced by a CHECK constraint: a typo in an ACL fails loudly at ingest time
-- instead of silently creating a document nobody (or everybody) can read. Add a role = new migration.
CREATE TABLE documents (
    id    text PRIMARY KEY,
    title text NOT NULL,
    acl   text[] NOT NULL
          CHECK (cardinality(acl) > 0 AND acl <@ ARRAY['employee', 'hr', 'finance', 'admin']::text[])
);

-- chunks.acl is a deliberate copy of documents.acl: the RLS policy can then be a cheap array test on the row
-- itself (no join per row). The ingestion job is the only writer and sets both from the same front matter.
CREATE TABLE chunks (
    id        bigserial PRIMARY KEY,
    doc_id    text NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    title     text NOT NULL,
    section   text NOT NULL,
    body      text NOT NULL,
    acl       text[] NOT NULL
              CHECK (cardinality(acl) > 0 AND acl <@ ARRAY['employee', 'hr', 'finance', 'admin']::text[]),
    embedding vector(384) NOT NULL,
    tsv       tsvector GENERATED ALWAYS AS (
                  to_tsvector('spanish', f_unaccent(title || ' ' || section || ' ' || body))
              ) STORED
);

CREATE INDEX chunks_tsv_idx       ON chunks USING gin (tsv);
CREATE INDEX chunks_acl_idx       ON chunks USING gin (acl);
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE audit_log (
    id              bigserial PRIMARY KEY,
    ts              timestamptz NOT NULL DEFAULT now(),
    user_id         text NOT NULL,          -- who asked: the "user" of the API key ("cli" from the command line)
    roles           text NOT NULL,
    question_masked text NOT NULL,
    decision        text NOT NULL,
    mode            text NOT NULL,
    sources         text[] NOT NULL DEFAULT '{}',
    flags           text[] NOT NULL DEFAULT '{}',
    top_cosine      double precision,
    latency_ms      double precision
);

-- ---------------------------------------------------------------------------------------------- RLS
-- The application announces who is asking with:  SELECT set_config('app.roles', 'employee,hr', true)
-- (transaction-local). If the setting is missing or empty the helper returns a sentinel that matches no ACL,
-- i.e. the policy FAILS CLOSED: no identity, no rows.
CREATE FUNCTION current_app_roles() RETURNS text[]
    LANGUAGE sql STABLE
    AS $$ SELECT string_to_array(coalesce(nullif(current_setting('app.roles', true), ''), '-none-'), ',') $$;

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;
ALTER TABLE chunks    ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks    FORCE ROW LEVEL SECURITY;

CREATE POLICY documents_read   ON documents FOR SELECT TO ragh_app    USING (acl && current_app_roles());
CREATE POLICY chunks_read      ON chunks    FOR SELECT TO ragh_app    USING (acl && current_app_roles());
CREATE POLICY documents_ingest ON documents FOR INSERT TO ragh_ingest WITH CHECK (true);
CREATE POLICY chunks_ingest    ON chunks    FOR INSERT TO ragh_ingest WITH CHECK (true);

-- ---------------------------------------------------------------------------------------------- grants
-- Least privilege: the app cannot INSERT/UPDATE/DELETE documents or chunks; ingest cannot SELECT them.
GRANT SELECT ON documents, chunks TO ragh_app;
GRANT INSERT ON audit_log TO ragh_app;
GRANT USAGE ON SEQUENCE audit_log_id_seq TO ragh_app;

GRANT INSERT, TRUNCATE ON documents, chunks TO ragh_ingest;
GRANT USAGE ON SEQUENCE chunks_id_seq TO ragh_ingest;

RESET ROLE;
