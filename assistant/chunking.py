"""Step 2: cut documents into chunks: the pieces that search will look through.

Two strategies, so you can compare them:

  chunk_fixed()       Naive: cut every N words, no matter what's there.
                      Simple, but it can split a table or separate a rule
                      from its exception.

  chunk_by_section()  Structure-aware: cut at headings, never split a table
                      or list, and prefix each chunk with "Title > Heading"
                      so it still makes sense on its own.

Every chunk keeps the document's permission `space`. Step 5 relies on that:
permissions must travel with the text, all the way into search.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import Document


@dataclass
class Chunk:
    chunk_id: str     # e.g. "return-policy#2"
    doc_id: str
    title: str        # document title, used for citations
    heading: str      # section heading this chunk came from
    space: str        # permission space, copied from the document
    text: str         # the text that gets searched and sent to the LLM

    def words(self) -> int:
        return len(self.text.split())


# ---------- Strategy A: fixed size (the naive baseline) ----------

def chunk_fixed(doc: Document, size: int = 40, overlap: int = 10) -> list[Chunk]:
    """Cut every `size` words. `overlap` repeats the last few words in the next chunk
    so a sentence cut at the boundary isn't completely lost."""
    words = doc.text.split()
    step = max(1, size - overlap)
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        piece = " ".join(words[start:start + size])
        chunks.append(Chunk(f"{doc.doc_id}#f{i}", doc.doc_id, doc.title, "(none)", doc.space, piece))
        if start + size >= len(words):
            break
    return chunks


# ---------- Strategy B: structure-aware (what we'll actually use) ----------

def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) pairs at '## ' headings."""
    sections, heading, buf = [], "Overview", []
    for line in text.splitlines():
        if line.startswith("# "):            # the document title line: skip it
            continue
        if line.startswith("## "):
            if any(l.strip() for l in buf):
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if any(l.strip() for l in buf):
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def _blocks(body: str) -> list[str]:
    """Group lines into blocks that must stay whole: a paragraph, a whole table,
    or a whole bullet list."""
    blocks, buf, kind = [], [], None
    for line in body.splitlines():
        if not line.strip():
            if buf:
                blocks.append("\n".join(buf)); buf, kind = [], None
            continue
        this = "table" if line.strip().startswith("|") else "list" if re.match(r"\s*[-*\d]+[.)]?\s", line) else "text"
        if buf and this != kind and not (kind == "text" and this == "text"):
            blocks.append("\n".join(buf)); buf = []
        buf.append(line); kind = this
    if buf:
        blocks.append("\n".join(buf))
    return blocks


def chunk_by_section(doc: Document, max_words: int = 150) -> list[Chunk]:
    """One chunk per section. If a section is longer than max_words, split it
    between blocks: never through the middle of a table or list."""
    chunks = []
    for heading, body in _split_sections(doc.text):
        groups, cur = [], []
        for block in _blocks(body):
            if cur and len(" ".join(cur + [block]).split()) > max_words:
                groups.append(cur); cur = []
            cur.append(block)
        if cur:
            groups.append(cur)
        for g in groups:
            # The prefix gives each chunk context, e.g. "Customer Return Policy > Business customers".
            # Without it, a chunk saying "The 30-day window does not apply" doesn't say to what.
            text = f"{doc.title} > {heading}\n" + "\n\n".join(g)
            chunks.append(Chunk(f"{doc.doc_id}#{len(chunks)}", doc.doc_id, doc.title, heading, doc.space, text))
    return chunks


def chunk_all(docs: list[Document], strategy: str = "section", **kwargs) -> list[Chunk]:
    fn = chunk_by_section if strategy == "section" else chunk_fixed
    return [c for d in docs for c in fn(d, **kwargs)]
