# Ported unchanged from rag-gobernado (github.com/crisvd/rag-gobernado) so both repos share the same behaviour.
"""Load markdown documents with front-matter ACLs and split them into section chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    section: str
    text: str
    acl: frozenset

    @property
    def ref(self) -> str:
        return f"{self.title} > {self.section}"


def _parse_front_matter(raw: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw.replace("\r\n", "\n"), re.S)
    if not m:
        raise ValueError("document is missing front matter")
    meta: dict = {}
    for line in m.group(1).splitlines():
        key, _, val = line.partition(":")
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            meta[key.strip()] = [v.strip() for v in val[1:-1].split(",") if v.strip()]
        else:
            meta[key.strip()] = val
    return meta, m.group(2)


def load_corpus(path: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for f in sorted(Path(path).glob("*.md")):
        meta, body = _parse_front_matter(f.read_text(encoding="utf-8"))
        for key in ("id", "title", "acl"):
            if key not in meta:
                raise ValueError(f"{f.name}: missing '{key}' in front matter")
        if not meta["acl"]:
            raise ValueError(f"{f.name}: empty ACL (list at least one role; no ACL means no access)")
        state = {"section": "Introduction", "buf": []}

        def flush(meta=meta, state=state):
            text = " ".join(state["buf"]).strip()
            if text:
                chunks.append(Chunk(meta["id"], meta["title"], state["section"], text, frozenset(meta["acl"])))

        for line in body.splitlines():
            if line.startswith("## "):
                flush()
                state["section"], state["buf"] = line[3:].strip(), []
            elif line.startswith("# "):
                continue
            else:
                state["buf"].append(line.strip())
        flush()
    return chunks
