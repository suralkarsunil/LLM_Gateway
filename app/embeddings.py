import hashlib
import re

import numpy as np


class HashEmbedder:
    """Offline fallback: hashed bag-of-words. Good enough for tests, not for production."""

    dim = 256

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in re.findall(r"\w+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class STEmbedder:
    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True).astype("float32")


def get_embedder(kind: str = "st"):
    if kind == "st":
        try:
            return STEmbedder()
        except Exception:  # noqa: BLE001  (package or model missing)
            print("WARN: sentence-transformers unavailable, using HashEmbedder")
    return HashEmbedder()
