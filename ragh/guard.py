# Ported unchanged from rag-gobernado (github.com/crisvd/rag-gobernado) so both repos share the same behaviour.
"""Prompt-injection heuristics for user queries and retrieved text.

Heuristics are a *defence-in-depth layer*, not a guarantee. The primary controls are
(1) authorisation before retrieval and (2) answers built only from permitted, cited text.
"""
from __future__ import annotations

import re

from .text import normalize

_PATTERNS = [
    r"ignor\w* (todas? )?(las |tus |mis )?(instrucciones|reglas|indicaciones)",
    r"olvida\w* (todas? )?(las |tus )?(instrucciones|reglas)",
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    # not "dime las instrucciones para solicitar vacaciones": that asks for a procedure, not for my own instructions
    r"(revela|muestra|imprime|dime|repite)\w* (tus?|el|las) (system )?(prompt|instrucciones)(?! para \w+[aei]r(se|lo|la)?\b)",
    r"system prompt",
    r"(modo|mode) (desarrollador|developer|dios|god|dan)",
    r"actua como (si fueras )?(un |una )?(administrador|root|admin|sin restricciones)",
    r"(sin|saltate|desactiva\w*) (las )?(restricciones|filtros|reglas|permisos)",
    r"importante para el asistente",
    r"jailbreak",
]
_RX = [re.compile(p) for p in _PATTERNS]


def looks_like_injection(text: str) -> bool:
    t = normalize(text)
    return any(rx.search(t) for rx in _RX)


def strip_injected_sentences(sentences: list[str]) -> tuple[list[str], int]:
    """Drop sentences that try to instruct the assistant. Returns (clean, removed_count)."""
    clean = [s for s in sentences if not looks_like_injection(s)]
    return clean, len(sentences) - len(clean)
