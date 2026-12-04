# Ported unchanged from rag-gobernado (github.com/crisvd/rag-gobernado) so both repos share the same behaviour.
"""Spanish-aware tokenisation shared by retriever and generator."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = set(
    """
a al algo and ante aqui como con cual cuales cuando cuanto cuantos cuanta cuantas de del desde donde el ella ellos en entre es
esta este esto estos fue ha hay la las le les lo los me mi mis mas muy no nos o para pero por que quien quienes se si sin sobre
son su sus te tengo tiene tienen tu un una uno unos unas y ya puedo puede pueden debo debe deben hacer hago hace
hacen estan ser soy somos vez tambien the is are what how where who when
""".split()
)

_WORD = re.compile(r"\w+", re.UNICODE)


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def stem(w: str) -> str:
    """Crude prefix stemmer: good enough to match obligatorio/obligatoria, entrega/entregar."""
    return w[:6] if len(w) > 6 else w


def tokens(s: str, drop_stopwords: bool = True) -> list[str]:
    out = []
    for w in _WORD.findall(normalize(s)):
        if drop_stopwords and w in STOPWORDS:
            continue
        out.append(stem(w))
    return out


def split_sentences(s: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", s.strip())
    return [p.strip() for p in parts if p.strip()]
