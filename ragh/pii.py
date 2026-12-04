# Ported unchanged from rag-gobernado (github.com/crisvd/rag-gobernado) so both repos share the same behaviour.
"""PII helpers: Chilean RUT validation and masking for logs / external API calls."""
from __future__ import annotations

import re

_RUT = re.compile(r"\b(\d{1,2}(?:\.?\d{3}){2})-([\dkK])\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?56\s?)?9\s?\d{4}\s?\d{4}(?!\d)")


def rut_check_digit(number: int | str) -> str:
    total, mult = 0, 2
    for d in reversed(str(number)):
        total += int(d) * mult
        mult = mult + 1 if mult < 7 else 2
    r = 11 - total % 11
    return "K" if r == 10 else "0" if r == 11 else str(r)


def is_valid_rut(rut: str) -> bool:
    m = _RUT.fullmatch(rut.strip())
    if not m:
        return False
    body = m.group(1).replace(".", "")
    return rut_check_digit(body) == m.group(2).upper()


def mask_pii(text: str) -> str:
    text = _RUT.sub("[RUT]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    return _PHONE.sub("[PHONE]", text)


def strip_pii(text: str) -> str:
    """Remove PII entirely (used before retrieval so identifiers never act as search terms)."""
    return re.sub(r"\[(?:RUT|EMAIL|PHONE)\]", " ", mask_pii(text))
