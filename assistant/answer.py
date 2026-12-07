"""Steps 4-5: turn search results into a safe answer with citations.

The flow (this is "RAG": Retrieval-Augmented Generation):

    question + user
      -> [Step 5] look up which permission spaces the user may see
      -> search (Step 3) the user's chunks ONLY, take the top few
      -> [Step 5] if even the best match is weak, decline WITHOUT calling the LLM
      -> number the chunks [1], [2], [3] and put them in the prompt
      -> the LLM answers ONLY from those sources, citing [n]
      -> turn the [n] markers back into document titles and sections
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chunking import Chunk
from .llm import LLM
from .permissions import allowed_spaces
from .search import SearchIndex

SYSTEM_PROMPT = """You are the internal help assistant for Trailhead Outfitters.

Rules:
1. Answer ONLY using the numbered sources provided. Do not use outside knowledge.
2. After every sentence that uses a source, cite it like [1] or [2][3].
3. If the sources do not contain the answer, reply exactly:
   "I couldn't find this in the documents available to you."
4. If the sources include an exception or condition (for example, a rule that
   doesn't apply to some customers), include it.
5. Be concise: 1-4 sentences, plain language."""

DECLINE_MESSAGE = "I couldn't find this in the documents available to you."


@dataclass
class Answer:
    question: str
    text: str                                            # the answer shown to the user
    sources: list[Chunk] = field(default_factory=list)   # chunks sent to the LLM, in [n] order
    cited: list[int] = field(default_factory=list)       # which [n] numbers the answer used
    user: str | None = None
    declined: bool = False                               # True if we stopped before calling the LLM
    reason: str = ""                                     # why we declined (for logs / evals)
    top_score: float = 0.0                               # best meaning-search similarity

    def citations(self) -> list[str]:
        """Human-readable list of the sources the answer actually cited."""
        return [f"[{n}] {self.sources[n - 1].title} > {self.sources[n - 1].heading}"
                for n in self.cited if 0 < n <= len(self.sources)]


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    """Number each chunk so the model can point to it."""
    blocks = [f"[{i}] (from: {c.title} > {c.heading})\n{c.text}" for i, c in enumerate(chunks, start=1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def find_citations(text: str) -> list[int]:
    """Pull out [1], [2] ... markers in the order they first appear."""
    seen = []
    for n in map(int, re.findall(r"\[(\d+)\]", text)):
        if n not in seen:
            seen.append(n)
    return seen


class Assistant:
    def __init__(self, index: SearchIndex, llm: LLM | None = None, top_k: int = 5,
                 min_similarity: float = 0.60, use_reranker: bool = True):
        self.index = index
        self.llm = llm or LLM()
        self.top_k = top_k                    # how many chunks to send to the LLM
        # Step 5: if the best meaning-search match is below this, decline without
        # calling the LLM. Too high = refuses good questions. Too low = sends junk to
        # the LLM. Step 6 measures the right value instead of guessing.
        self.min_similarity = min_similarity
        # Step 6 fix: re-rank hybrid's top candidates before sending them to the LLM.
        self.use_reranker = use_reranker

    def ask(self, question: str, user: str | None = None) -> Answer:
        # Step 5: permissions. user=None means no filter (only for the Step 4 demo).
        allowed = allowed_spaces(user) if user is not None else None
        if allowed is not None and not allowed:
            return Answer(question, DECLINE_MESSAGE, user=user, declined=True, reason="unknown user / no access")

        # Confidence check, using meaning search (its scores have a fixed -1..1 scale).
        best = self.index.semantic(question, k=1, allowed=allowed)
        top_score = best[0][1] if best else 0.0
        if top_score < self.min_similarity:
            return Answer(question, DECLINE_MESSAGE, user=user, declined=True, top_score=top_score,
                          reason=f"best match {top_score:.2f} < threshold {self.min_similarity:.2f}")

        search = self.index.hybrid_rerank if self.use_reranker else self.index.hybrid
        chunks = [c for c, _ in search(question, k=self.top_k, allowed=allowed)]

        if not self.llm.available():
            # Offline fallback: no LLM, so just show the best chunk. Not a real answer.
            text = f"(No LLM configured. Best matching source:)\n{chunks[0].text}"
            return Answer(question, text, chunks, [1], user=user, top_score=top_score)

        text = self.llm.complete(SYSTEM_PROMPT, build_prompt(question, chunks), max_tokens=2000)
        return Answer(question, text.strip(), chunks, find_citations(text), user=user, top_score=top_score)
