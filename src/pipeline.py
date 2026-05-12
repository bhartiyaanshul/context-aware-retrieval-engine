"""High-level RAG pipeline orchestrating embedding, storage, and retrieval."""

from __future__ import annotations

import logging
from typing import Any

from src.embeddings import EmbeddingService
from src.mocks.vertex_generative import MockGenerativeModel
from src.query_expander import QueryExpander
from src.retriever import (
    ExpandedQueryStrategy,
    RawVectorStrategy,
    RetrievalStrategy,
)
from src.schemas import RetrievalResult
from src.store import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end pipeline. Strategies are instantiated lazily on first use."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        store: VectorStore | None = None,
        expander: QueryExpander | None = None,
        generative_model: Any | None = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.store = store or VectorStore(dim=384)
        if expander is None:
            gen_model = generative_model or MockGenerativeModel("mock-generative-1")
            expander = QueryExpander(gen_model)
        self.expander = expander

        self._strategy_a: RawVectorStrategy | None = None
        self._strategy_b: ExpandedQueryStrategy | None = None

    def ingest(self, documents: list[str]) -> None:
        if not documents:
            logger.warning("ingest() called with empty document list")
            return
        embeddings = self.embedding_service.embed(documents)
        self.store.add(embeddings, documents)
        logger.info("Ingested %d documents", len(documents))

    def _get_strategy(self, name: str) -> RetrievalStrategy:
        if name == "A":
            if self._strategy_a is None:
                self._strategy_a = RawVectorStrategy(self.embedding_service, self.store)
            return self._strategy_a
        if name == "B":
            if self._strategy_b is None:
                self._strategy_b = ExpandedQueryStrategy(
                    self.embedding_service, self.store, self.expander
                )
            return self._strategy_b
        raise ValueError(f"Unknown strategy {name!r}; expected 'A' or 'B'")

    def search(
        self, query: str, k: int = 3, strategy: str = "A"
    ) -> list[RetrievalResult]:
        return self._get_strategy(strategy).retrieve(query, k=k)
