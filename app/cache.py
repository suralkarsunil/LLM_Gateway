import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class CacheEntry:
    query: str
    response: dict


class SemanticCache:
    """Cosine-similarity cache. Uses FAISS if installed, else a numpy matrix."""

    def __init__(self, embedder, threshold: float = 0.92):
        self.embedder = embedder
        self.threshold = threshold
        self.entries: list[CacheEntry] = []
        self._lock = threading.Lock()
        try:
            import faiss  # type: ignore
            self._index = faiss.IndexFlatIP(embedder.dim)  # inner product = cosine on unit vectors
            self._faiss = True
        except ImportError:
            self._index = np.zeros((0, embedder.dim), dtype="float32")
            self._faiss = False

    def lookup(self, query: str):
        """Return (entry, score) if a similar-enough query is cached, else None."""
        if not self.entries:
            return None
        q = self.embedder.encode([query])
        with self._lock:
            if self._faiss:
                scores, ids = self._index.search(q, 1)
                score, idx = float(scores[0][0]), int(ids[0][0])
            else:
                sims = self._index @ q[0]
                idx = int(np.argmax(sims))
                score = float(sims[idx])
            if idx >= 0 and score >= self.threshold:
                return self.entries[idx], score
        return None

    def add(self, query: str, response: dict) -> None:
        q = self.embedder.encode([query])
        with self._lock:
            if self._faiss:
                self._index.add(q)
            else:
                self._index = np.vstack([self._index, q])
            self.entries.append(CacheEntry(query, response))

    def __len__(self):
        return len(self.entries)
