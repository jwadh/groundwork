"""Load documents and their metadata (title, permission space, last updated)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"


@dataclass
class Document:
    doc_id: str      # file name without .md
    title: str
    space: str       # permission space: company | sales | hr
    updated: str
    text: str        # body without the metadata header


def load_documents(folder: Path = DOCS_DIR) -> list[Document]:
    docs = []
    for path in sorted(folder.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = {}, raw
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)   # the block between the --- lines
        if m:
            for line in m.group(1).splitlines():
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip()
            body = m.group(2).strip()
        docs.append(Document(path.stem, meta.get("title", path.stem), meta.get("space", "company"),
                             meta.get("updated", ""), body))
    return docs
