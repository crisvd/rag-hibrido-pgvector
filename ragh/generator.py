"""Answer generation. The default generator is extractive (copies the best sentences of permitted chunks, with citations),
so it cannot invent anything. Same behaviour as rag-gobernado, adapted to this repo's Candidate objects.
"""
from __future__ import annotations

import re
from dataclasses import replace

from .guard import strip_injected_sentences
from .retrieval import Candidate
from .text import split_sentences, tokens


def sanitize(candidates: list[Candidate]) -> tuple[list[Candidate], int]:
    """Remove instruction-like sentences from retrieved text (indirect prompt injection). A chunk left empty is dropped,
    so a poisoned chunk can never anchor an answer."""
    clean, removed_total = [], 0
    for c in candidates:
        sentences, removed = strip_injected_sentences(split_sentences(c.text))
        removed_total += removed
        if sentences:
            clean.append(replace(c, text=" ".join(sentences)))
    return clean, removed_total


class ExtractiveGenerator:
    name = "extractive-v1"

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, question: str, candidates: list[Candidate]) -> str:
        q = set(tokens(question))
        scored, first = [], None
        for i, cand in enumerate(candidates, start=1):
            sentences = split_sentences(cand.text)
            if i == 1 and sentences:
                first = sentences[0]
            for pos, s in enumerate(sentences):
                overlap = len(q & set(tokens(s)))
                if overlap:
                    scored.append((overlap, i, pos, s))
        if not scored:
            # Semantic match without shared words (a synonym): answer with the opening of the best section.
            return f"{first} [1]" if first else ""
        best = max(s[0] for s in scored)
        keep = [s for s in scored if s[0] >= max(1, (best + 1) // 2)]
        keep.sort(key=lambda s: (-s[0], s[1], s[2]))
        keep = sorted(keep[: self.max_sentences], key=lambda s: (s[1], s[2]))
        return " ".join(f"{s} [{i}]" for _, i, _, s in keep)


def citations_are_valid(answer: str, n_sources: int) -> bool:
    """The answer must cite at least one existing source and none that do not exist."""
    cited = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    return bool(cited) and all(1 <= c <= n_sources for c in cited)
