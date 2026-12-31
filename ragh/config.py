"""Settings, read from environment variables once, validated, immutable.

Secure defaults: the API role (not the superuser) is used at runtime, the demo API keys are refused unless you ask
for them explicitly, and confidence thresholds are per embedder because cosine scales differ between models.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

VALID_ROLES = ("employee", "hr", "finance", "admin")
MODES = ("lexical", "vector", "hybrid")
RERANKERS = ("none", "lexical", "crossencoder")

DEFAULT_DSN_APP = "postgresql://ragh_app:ragh_app_dev@127.0.0.1:5433/ragh"
DEFAULT_DSN_INGEST = "postgresql://ragh_ingest:ragh_ingest_dev@127.0.0.1:5433/ragh"

# Semantic confidence gate, per embedder (cosine scales differ between models, so one number cannot be shared):
#   answer if  cosine >= HIGH                              (clearly similar)
#         or   cosine >= LOW  and  margin >= MARGIN        (similar enough AND one passage clearly stands out)
# where margin = cosine(best passage) - cosine(runner-up). Chosen by `python -m ragh calibrate` on evals/calibration.csv.
SEMANTIC_GATE_BY_EMBEDDER = {"fastembed": (0.62, 0.44, 0.13), "hashing": (0.90, 0.90, 1.00)}

DEMO_KEYS = {
    "demo-employee-key": {"user": "ana", "roles": ["employee"]},
    "demo-hr-key": {"user": "hugo", "roles": ["employee", "hr"]},
    "demo-finance-key": {"user": "fabiola", "roles": ["employee", "finance"]},
    "demo-admin-key": {"user": "ada", "roles": ["employee", "hr", "finance", "admin"]},
}


class ConfigError(ValueError):
    pass


def is_loopback(host: str) -> bool:
    """True for addresses only this machine can reach. Anything else (0.0.0.0, ::, a LAN address, a name) is exposed."""
    import ipaddress

    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    dsn_app: str = DEFAULT_DSN_APP
    dsn_ingest: str = DEFAULT_DSN_INGEST
    embedder: str = "fastembed"                    # fastembed | hashing
    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embed_dim: int = 384
    mode: str = "hybrid"                           # lexical | vector | hybrid
    k: int = 3                                     # passages passed to the generator
    k_each: int = 20                               # candidates fetched from each retriever before fusion
    rrf_k: int = 60                                # Reciprocal Rank Fusion constant
    cosine_high: float | None = None               # None = calibrated default for the chosen embedder
    cosine_low: float | None = None
    min_margin: float | None = None
    min_coverage: float = 0.5                      # lexical gate (same rule as rag-gobernado)
    rerank: str = "none"                           # none | lexical (test stand-in) | crossencoder (real model)
    rerank_model: str = "BAAI/bge-reranker-v2-m3-int8"
    rerank_pool: int = 10                          # how many fused candidates the reranker reads (>= k)
    rerank_timeout_s: float = 5.0                  # past this, answer with the first-stage order and flag it
    host: str = "127.0.0.1"                        # bind address of `serve`; non-loopback only on purpose (see docs)
    port: int = 8000
    demo_keys: bool = False                        # True when the keys came from RAGH_DEMO_KEYS (public, well-known strings)
    api_keys: dict = field(default_factory=dict)

    @property
    def gate(self) -> tuple[float, float, float]:
        """(cosine_high, cosine_low, min_margin) after applying overrides on top of the embedder's defaults."""
        high, low, margin = SEMANTIC_GATE_BY_EMBEDDER[self.embedder]
        return (self.cosine_high if self.cosine_high is not None else high,
                self.cosine_low if self.cosine_low is not None else low,
                self.min_margin if self.min_margin is not None else margin)

    def validate(self) -> "Settings":
        if self.embedder not in SEMANTIC_GATE_BY_EMBEDDER:
            raise ConfigError(f"embedder must be one of {sorted(SEMANTIC_GATE_BY_EMBEDDER)}")
        if self.mode not in MODES:
            raise ConfigError(f"mode must be one of {MODES}")
        if not 1 <= self.k <= 10:
            raise ConfigError("k must be between 1 and 10")
        if not self.k <= self.k_each <= 200:
            raise ConfigError("k_each must be between k and 200")
        if self.rrf_k < 1:
            raise ConfigError("rrf_k must be >= 1")
        high, low, margin = self.gate
        if not 0.0 < low <= high <= 1.0:
            raise ConfigError("need 0 < cosine_low <= cosine_high <= 1")
        if not 0.0 <= margin <= 1.0:
            raise ConfigError("min_margin must be in [0, 1]")
        if not 0.0 < self.min_coverage <= 1.0:
            raise ConfigError("min_coverage must be in (0, 1]")
        if self.rerank not in RERANKERS:
            raise ConfigError(f"rerank must be one of {RERANKERS}")
        if self.rerank != "none" and not self.k <= self.rerank_pool <= self.k_each:
            raise ConfigError("rerank_pool must be between k and k_each")
        if not 0.0 < self.rerank_timeout_s <= 60.0:
            raise ConfigError("rerank_timeout_s must be in (0, 60]")
        if not self.host or any(ch.isspace() for ch in self.host):
            raise ConfigError("host must be a non-empty address without spaces")
        if not 1 <= self.port <= 65535:
            raise ConfigError("port must be between 1 and 65535")
        if self.demo_keys and not is_loopback(self.host):
            raise ConfigError("RAGH_DEMO_KEYS=1 is a local-demo switch: its keys are public strings, so it cannot be "
                              "combined with a non-loopback host; set RAGH_API_KEYS instead")
        for key, principal in self.api_keys.items():
            if not isinstance(key, str) or len(key) < 8:
                raise ConfigError("API keys must be strings of at least 8 characters")
            roles = principal.get("roles") if isinstance(principal, dict) else None
            if not isinstance(roles, list) or not roles or any(r not in VALID_ROLES for r in roles):
                raise ConfigError(f"API key principal needs roles from {VALID_ROLES}")
            if not isinstance(principal.get("user"), str) or not principal["user"].strip():
                raise ConfigError("API key principal needs a non-empty user (it identifies the caller in the rate limit and the audit log)")
        return self


def load_settings(env: dict | None = None) -> Settings:
    e = os.environ if env is None else env
    keys: dict = {}
    demo = False
    if e.get("RAGH_API_KEYS"):
        try:
            keys = json.loads(e["RAGH_API_KEYS"])
        except json.JSONDecodeError as ex:
            raise ConfigError(f"RAGH_API_KEYS is not valid JSON: {ex.msg}") from ex
        if not isinstance(keys, dict):
            raise ConfigError('RAGH_API_KEYS must be a JSON object: {"key": {"user": "...", "roles": ["employee"]}}')
    elif e.get("RAGH_DEMO_KEYS") == "1":
        keys = dict(DEMO_KEYS)
        demo = True

    def num(name, kind, default):
        try:
            return kind(e.get(name) or default)
        except ValueError:
            raise ConfigError(f"{name} must be a number, got {e[name]!r}") from None

    def opt(name):
        return num(name, float, None) if e.get(name) else None

    return Settings(
        dsn_app=e.get("RAGH_DSN_APP", DEFAULT_DSN_APP),
        dsn_ingest=e.get("RAGH_DSN_INGEST", DEFAULT_DSN_INGEST),
        embedder=e.get("RAGH_EMBEDDER", "fastembed"),
        embed_model=e.get("RAGH_EMBED_MODEL", Settings.embed_model),
        mode=e.get("RAGH_MODE", "hybrid"),
        k=num("RAGH_K", int, "3"),
        k_each=num("RAGH_K_EACH", int, "20"),
        rrf_k=num("RAGH_RRF_K", int, "60"),
        cosine_high=opt("RAGH_COSINE_HIGH"),
        cosine_low=opt("RAGH_COSINE_LOW"),
        min_margin=opt("RAGH_MIN_MARGIN"),
        min_coverage=num("RAGH_MIN_COVERAGE", float, "0.5"),
        rerank=e.get("RAGH_RERANK", "none"),
        rerank_model=e.get("RAGH_RERANK_MODEL", Settings.rerank_model),
        rerank_pool=num("RAGH_RERANK_POOL", int, "10"),
        rerank_timeout_s=num("RAGH_RERANK_TIMEOUT_S", float, "5"),
        host=e.get("RAGH_HOST", "127.0.0.1"),
        port=num("RAGH_PORT", int, "8000"),
        demo_keys=demo,
        api_keys=keys,
    ).validate()
