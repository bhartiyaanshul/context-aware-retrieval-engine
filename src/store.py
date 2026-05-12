"""FAISS-backed in-memory vector store.

We use `IndexFlatIP` (inner product) over L2-normalized embeddings,
which is mathematically equivalent to cosine similarity but cheaper
and bounded to [-1, 1]. This matches the `DOT_PRODUCT_DISTANCE` setting
used by Vertex AI Matching Engine in production, so a swap is a
configuration change rather than a code change.

`IndexFlatL2` would compute Euclidean distance; on L2-normalized
vectors the ranking is identical (||a-b||^2 = 2 - 2*cos(a,b)), but
the score is less interpretable. We pick IP for clarity.
"""

from __future__ import annotations

import logging

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """In-memory FAISS index plus parallel list of original chunk texts."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[str] = []

    def __len__(self) -> int:
        return self.index.ntotal

    def add(self, embeddings: np.ndarray, chunks: list[str]) -> None:
        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"embeddings ({embeddings.shape[0]}) and chunks ({len(chunks)}) length mismatch"
            )
        if embeddings.shape[0] == 0:
            return
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {embeddings.shape[1]}")

        self.index.add(embeddings.astype(np.float32))
        self.chunks.extend(chunks)
        logger.debug("Added %d chunks; total now %d", len(chunks), len(self.chunks))

    def search(self, query_embedding: np.ndarray, k: int) -> list[tuple[str, float, int]]:
        if self.index.ntotal == 0:
            raise ValueError("VectorStore is empty; nothing to search")

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(query_embedding.astype(np.float32), k)

        out: list[tuple[str, float, int]] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            out.append((self.chunks[idx], float(score), int(idx)))
        return out
