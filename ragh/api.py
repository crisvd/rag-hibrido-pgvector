"""HTTP API (FastAPI).

Identity comes from a server-side API key -> roles mapping. The client NEVER sends roles: a request body or header that
claims "I am HR" would be worthless. In production replace the key lookup with your identity provider (OIDC/JWT) and map
its groups to roles; nothing else in the system changes, because the roles still reach Postgres the same way.
"""
from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .db import AuthError
from .pipeline import Assistant


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Citation(BaseModel):
    n: int
    doc_id: str
    ref: str


class AskResponse(BaseModel):
    decision: str
    answer: str
    citations: list[Citation]
    flags: list[str]
    mode: str


class RateLimiter:
    """Sliding window per API key. In memory: fine for one process; use Redis or the API gateway for several."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self._clock = per_minute, clock
        self._hits: dict[str, deque] = defaultdict(deque)

    def check(self, key_id: str) -> float | None:
        now, q = self._clock(), self._hits[key_id]
        while q and now - q[0] >= 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return max(1.0, 60 - (now - q[0]))
        q.append(now)
        return None


def lookup_principal(api_keys: dict, provided: str | None) -> dict | None:
    """Constant-time comparison against every configured key (no early exit that would leak which prefix matched)."""
    if not provided:
        return None
    found = None
    for key, principal in api_keys.items():
        if hmac.compare_digest(provided.encode(), key.encode()):
            found = principal
    return found


def create_app(assistant: Assistant, settings: Settings, rate_limit_per_minute: int = 60, clock=time.monotonic) -> FastAPI:
    app = FastAPI(title="rag-hibrido-pgvector", version="0.1.0", docs_url=None, redoc_url=None)
    limiter = RateLimiter(rate_limit_per_minute, clock)

    def principal(x_api_key: str | None = Header(default=None)) -> dict:
        p = lookup_principal(settings.api_keys, x_api_key)
        if p is None:  # same answer for "missing" and "wrong": do not help someone guessing keys
            raise HTTPException(status_code=401, detail="invalid or missing API key")
        return p

    @app.get("/health")
    def health() -> dict:
        try:
            with assistant.pool.connection() as conn:
                conn.execute("SELECT 1")
            return {"status": "ok"}
        except psycopg.Error:
            raise HTTPException(status_code=503, detail="database unavailable") from None

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, who: dict = Depends(principal)) -> AskResponse:
        wait = limiter.check(who["user"])
        if wait is not None:
            raise HTTPException(status_code=429, detail="rate limit exceeded", headers={"Retry-After": str(int(wait))})
        try:
            ans = assistant.ask(body.question, who["roles"], user=who["user"])
        except AuthError:
            raise HTTPException(status_code=403, detail="forbidden") from None
        except psycopg.Error:
            raise HTTPException(status_code=503, detail="service unavailable") from None
        return AskResponse(decision=ans.decision, answer=ans.text, citations=ans.citations, flags=ans.flags, mode=ans.mode)

    return app
