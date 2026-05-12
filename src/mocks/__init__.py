"""Structural mocks of Vertex AI SDK objects for offline development.

The shapes (attribute names, nesting, return types) match the real
google-cloud-aiplatform SDK closely enough that the migration documented
in `docs/vertex_migration.md` is a SDK-import swap, not a refactor.
"""

from src.mocks.vertex_embedding import MockEmbedding, MockTextEmbeddingModel
from src.mocks.vertex_generative import (
    MockCandidate,
    MockContent,
    MockGenerativeModel,
    MockPart,
    MockResponse,
)

__all__ = [
    "MockEmbedding",
    "MockTextEmbeddingModel",
    "MockCandidate",
    "MockContent",
    "MockGenerativeModel",
    "MockPart",
    "MockResponse",
]
