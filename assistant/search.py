"""Step 3: find the chunks most related to a question.

Three ways to search, so you can compare them:

  keyword()   BM25: scores chunks by shared words, weighting rare words more.
              Great at exact terms like "TENT-SUM-2P". Blind to synonyms.

  semantic()  Embeddings: turns text into lists of numbers ("vectors") where
              similar MEANING lands close together. "how heavy" finds
              "packed weight". Weaker at exact codes.

  hybrid()    Runs both and merges the two rankings with Reciprocal Rank
              Fusion (RRF). Usually the best of both.

  hybrid_rerank()  Hybrid finds ~10 candidates, then a RE-RANKER reads the
              question and each candidate TOGETHER and reorders them.
              Slower, but much better at "does this chunk answer this question?"

Step 5 added `allowed`: a set of permission spaces. Chunks outside those
spaces are removed BEFORE ranking, so they can never be returned.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .chunking import Chunk

# ---------- Keyword search (BM25) ----------

# Keeps codes like "TENT-SUM-2P", "3000mm" or "FY2026" together as one word.
TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
STOPWORDS = set("a an the is are was were to of in on for and or with how do does i my me what why when "
                "can it this that be by at as from our we you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """The classic keyword-ranking formula used by search engines for decades.
    A chunk scores higher when it contains the question's words, especially RARE
    words (a word in every chunk, like 'policy', tells you little)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b                      # standard default settings
        self.term_counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.term_counts]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        n = len(texts)
        doc_freq = Counter(word for c in self.term_counts for word in c)
        # IDF = "inverse document frequency": high for rare words, low for common ones
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in doc_freq.items()}

    def scores(self, query: str) -> list[float]:
        words = set(tokenize(query))
        out = []
        for counts, length in zip(self.term_counts, self.lengths):
            s = 0.0
            for w in words:
                if w in counts:
                    tf = counts[w]                   # how often the word appears in this chunk
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(s)
        return out


# ---------- Meaning search (embeddings) ----------

class Embedder:
    """Turns text into vectors. Uses a small free model (BGE-small, ~70 MB, downloaded
    once on first run) through the fastembed library. If that isn't available, it falls
    back to a simple word-overlap method, so the code still runs, just with weaker
    'meaning' matching."""

    def __init__(self):
        try:
            from fastembed import TextEmbedding
            self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
            self.name = "BGE-small (real embeddings)"
        except Exception as e:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = None
            self.tfidf = TfidfVectorizer(sublinear_tf=True)
            self.name = f"TF-IDF fallback (no real meaning matching: {type(e).__name__})"

    def embed_chunks(self, texts: list[str]) -> np.ndarray:
        if self.model:
            vecs = np.array(list(self.model.passage_embed(texts)))
        else:
            vecs = self.tfidf.fit_transform(texts).toarray()
        return self._normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        if self.model:
            vec = np.array(list(self.model.query_embed([text]))[0])
        else:
            vec = self.tfidf.transform([text]).toarray()[0]
        return self._normalize(vec[None, :])[0]

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        # Scale every vector to length 1, so a dot product = cosine similarity (-1 to 1).
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)


# ---------- Re-ranker (cross-encoder) ----------

class Reranker:
    """Embeddings score the question and each chunk SEPARATELY, then compare.
    A cross-encoder reads (question, chunk) as ONE input and scores the pair,
    so it understands that "bring back a jacket I already wore" is about
    returning a USED item. Too slow to run on every chunk, so we only use it
    on the top candidates from hybrid search."""

    def __init__(self):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self.model = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")
            self.name = "MiniLM cross-encoder"
        except Exception as e:
            self.model = None
            self.name = f"unavailable ({type(e).__name__})"

    def available(self) -> bool:
        return self.model is not None

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, texts)]


# ---------- The search index ----------

class SearchIndex:
    """Build once from all chunks, then ask questions."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])
        self.embedder = Embedder()
        self.vectors = self.embedder.embed_chunks([c.text for c in chunks])
        self.reranker = Reranker()

    def _visible(self, allowed: set[str] | None) -> list[int]:
        """Positions of the chunks this user may see. None = no filter (demo/admin only)."""
        return [i for i, c in enumerate(self.chunks) if allowed is None or c.space in allowed]

    def keyword(self, query: str, k: int = 5, allowed: set[str] | None = None) -> list[tuple[Chunk, float]]:
        scores = self.bm25.scores(query)
        ranked = sorted(self._visible(allowed), key=lambda i: -scores[i])
        return [(self.chunks[i], round(scores[i], 2)) for i in ranked[:k] if scores[i] > 0]

    def semantic(self, query: str, k: int = 5, allowed: set[str] | None = None) -> list[tuple[Chunk, float]]:
        sims = self.vectors @ self.embedder.embed_query(query)   # one similarity per chunk
        ranked = sorted(self._visible(allowed), key=lambda i: -sims[i])[:k]
        return [(self.chunks[i], round(float(sims[i]), 3)) for i in ranked]

    def hybrid(self, query: str, k: int = 5, rrf_k: int = 60, pool: int = 20,
               allowed: set[str] | None = None) -> list[tuple[Chunk, float]]:
        """Reciprocal Rank Fusion: each chunk gets 1/(rrf_k + rank) from each list, summed.
        Chunks that BOTH methods rank highly win. Uses ranks, not raw scores, because
        BM25 scores and similarity scores are on completely different scales."""
        fused: dict[str, float] = {}
        by_id = {c.chunk_id: c for c in self.chunks}
        for results in (self.keyword(query, pool, allowed), self.semantic(query, pool, allowed)):
            for rank, (chunk, _) in enumerate(results, start=1):
                fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1 / (rrf_k + rank)
        ranked = sorted(fused, key=lambda cid: -fused[cid])[:k]
        return [(by_id[cid], round(fused[cid], 4)) for cid in ranked]

    def hybrid_rerank(self, query: str, k: int = 5, candidates: int = 10,
                      allowed: set[str] | None = None) -> list[tuple[Chunk, float]]:
        """Hybrid finds `candidates` chunks; the re-ranker reorders them; keep the top k.
        If the re-ranker isn't available, fall back to plain hybrid."""
        pool = self.hybrid(query, k=candidates, allowed=allowed)
        if not self.reranker.available() or not pool:
            return pool[:k]
        scores = self.reranker.scores(query, [c.text for c, _ in pool])
        ranked = sorted(zip(pool, scores), key=lambda x: -x[1])[:k]
        return [(chunk, round(score, 3)) for (chunk, _), score in ranked]
