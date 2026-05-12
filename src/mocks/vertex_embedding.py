"""Structural mock of `vertexai.language_models.TextEmbeddingModel`.

The mock has the same `from_pretrained` / `get_embeddings` interface
and returns objects with a `.values` attribute, matching the real SDK.
Internally it uses sentence-transformers so retrieval works end-to-end.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MockEmbedding:
    """Structural twin of `TextEmbedding` (real SDK has `.values: list[float]`)."""

    values: list[float] = field(default_factory=list)


class MockTextEmbeddingModel:
    """Drop-in for `TextEmbeddingModel.from_pretrained(...).get_embeddings(...)`."""

    _backend = None  # lazily-instantiated shared SentenceTransformer

    def __init__(self, model_name: str):
        self.model_name = model_name

    @classmethod
    def from_pretrained(cls, model_name: str) -> "MockTextEmbeddingModel":
        return cls(model_name)

    @classmethod
    def _get_backend(cls):
        if cls._backend is None:
            from sentence_transformers import SentenceTransformer

            cls._backend = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return cls._backend

    def get_embeddings(self, texts: list[str]) -> list[MockEmbedding]:
        backend = self._get_backend()
        vectors = backend.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return [MockEmbedding(values=[float(x) for x in row]) for row in vectors]
