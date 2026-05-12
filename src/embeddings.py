"""Embedding service with a pluggable backend.

Default backend is `sentence-transformers/all-MiniLM-L6-v2` (384 dims).
The same class works with a Vertex-style mock that exposes
`get_embeddings(texts) -> [obj.values]` — see `src/mocks/vertex_embedding.py`.
All outputs are L2-normalized so that inner product equals cosine
similarity downstream.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_EMBED_DIM = 384


class EmbeddingService:
    """Wraps either a SentenceTransformer or a Vertex-style embedding model."""

    def __init__(self, model: Any | None = None, model_name: str = _DEFAULT_MODEL_NAME):
        if model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", model_name)
            model = SentenceTransformer(model_name)
        self.model = model
        self.model_name = model_name

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts. Returns (n, dim) float32, L2-normalized."""
        if not texts:
            return np.zeros((0, _EMBED_DIM), dtype=np.float32)

        if hasattr(self.model, "get_embeddings"):
            raw = self.model.get_embeddings(texts)
            vectors = np.asarray([np.asarray(r.values, dtype=np.float32) for r in raw])
        else:
            vectors = np.asarray(
                self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False),
                dtype=np.float32,
            )

        # Defensive 2D reshape
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        """Embed a single text. Returns (1, dim)."""
        return self.embed([text])
