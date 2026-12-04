"""Database access. The one rule of this module: **every read happens inside a transaction that declares who is asking.**

`authorised(pool, roles)` opens a transaction and sets the transaction-local setting `app.roles` that the RLS policies
read. Postgres then filters rows for us; application code cannot forget a WHERE clause because there is none to forget.
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import VALID_ROLES

_ROLE_RX = re.compile(r"^[a-z_]{2,20}$")


class AuthError(Exception):
    """No usable identity. The caller must refuse; there is no 'anonymous' access."""


def validate_roles(roles) -> tuple[str, ...]:
    """Fail closed: an empty list, an unknown role or a malformed string means no access at all."""
    if not roles or isinstance(roles, str):
        raise AuthError("no roles supplied")
    clean = []
    for r in roles:
        if not isinstance(r, str) or not _ROLE_RX.match(r) or r not in VALID_ROLES:
            raise AuthError(f"invalid role {r!r}")
        clean.append(r)
    return tuple(dict.fromkeys(clean))


MIN_PGVECTOR = (0, 8)


def check_pgvector(pool: ConnectionPool) -> str:
    """Fail loudly at startup if the extension is too old for iterative HNSW scans (silent degradation otherwise)."""
    with pool.connection() as conn:
        row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    if row is None:
        raise RuntimeError("the pgvector extension is not installed in this database")
    version = row["extversion"]
    parts = tuple(int(x) for x in re.findall(r"\d+", version)[:2])
    if parts < MIN_PGVECTOR:
        raise RuntimeError(f"pgvector {version} is too old: >= {'.'.join(map(str, MIN_PGVECTOR))} is required "
                           "(iterative HNSW scans keep RLS-filtered searches complete)")
    return version


def make_pool(dsn: str, *, min_size: int = 1, max_size: int = 5) -> ConnectionPool:
    def configure(conn: psycopg.Connection) -> None:
        register_vector(conn)

    pool = ConnectionPool(dsn, min_size=min_size, max_size=max_size, kwargs={"row_factory": dict_row},
                          configure=configure, open=False)
    pool.open(wait=True, timeout=10)
    return pool


@contextmanager
def authorised(pool: ConnectionPool, roles) -> Iterator[psycopg.Connection]:
    """Yield a connection inside a transaction where `app.roles` is set (transaction-local, so it cannot leak to the
    next user of a pooled connection). `set_config(..., true)` takes a bind parameter: no string-built SQL."""
    clean = validate_roles(roles)
    with pool.connection() as conn:
        with conn.transaction():
            conn.execute("SELECT set_config('app.roles', %s, true)", (",".join(clean),))
            # Keep scanning the HNSW index until enough rows pass the RLS filter (see docs/SCALE.md: without this a role that
            # sees 3% of the table got 0.8 of 10 rows). set_config() NEVER fails for an unknown 'hnsw.*' name: on pgvector
            # < 0.8 it is silently ignored, which is why `check_pgvector()` refuses to start on old versions.
            conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            yield conn


@contextmanager
def anonymous(pool: ConnectionPool) -> Iterator[psycopg.Connection]:
    """A transaction with NO identity. Used by tests to prove that the database itself returns nothing."""
    with pool.connection() as conn:
        with conn.transaction():
            yield conn
