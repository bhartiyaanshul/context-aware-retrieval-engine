"""Retrieval strategies.

Two strategies share the same Protocol:

* `RawVectorStrategy` (A) — embed the user query directly.
* `ExpandedQueryStrategy` (B) — expand the query through an LLM /
  rule-based synonym table first, then embed and search.

A cross-encoder re-ranker (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`)
would plug in here as a post-processing wrapper over any
`RetrievalStrategy`: take its top-k, rescore each (query, chunk) pair
with the cross-encoder, and resort. The wrapper would itself implement
`RetrievalStrategy`, so the rest of the pipeline is unaffected.
"""

from __future__ import annotations

from typing import Protocol

from src.embeddings import EmbeddingService
from src.query_expander import QueryExpander
from src.schemas import RetrievalResult
from src.store import VectorStore


class RetrievalStrategy(Protocol):
    def retrieve(self, query: str, k: int) -> list[RetrievalResult]: ...


class RawVectorStrategy:
    """Strategy A: embed raw query, search vector store."""

    name = "A"

    def __init__(self, embedding_service: EmbeddingService, store: VectorStore):
        self.embedding_service = embedding_service
        self.store = store

    def retrieve(self, query: str, k: int) -> list[RetrievalResult]:
        q_emb = self.embedding_service.embed_one(query)
        hits = self.store.search(q_emb, k=k)
        return [
            RetrievalResult(
                chunk=chunk,
                score=score,
                rank=rank,
                chunk_id=chunk_id,
                strategy="A",
                expanded_query=None,
            )
            for rank, (chunk, score, chunk_id) in enumerate(hits, start=1)
        ]


class ExpandedQueryStrategy:
    """Strategy B: expand query via LLM, then embed and search."""

    name = "B"

    def __init__(
        self,
        embedding_service: EmbeddingService,
        store: VectorStore,
        expander: QueryExpander,
    ):
        self.embedding_service = embedding_service
        self.store = store
        self.expander = expander

    def retrieve(self, query: str, k: int) -> list[RetrievalResult]:
        expanded = self.expander.expand(query)
        q_emb = self.embedding_service.embed_one(expanded)
        hits = self.store.search(q_emb, k=k)
        return [
            RetrievalResult(
                chunk=chunk,
                score=score,
                rank=rank,
                chunk_id=chunk_id,
                strategy="B",
                expanded_query=expanded,
            )
            for rank, (chunk, score, chunk_id) in enumerate(hits, start=1)
        ]
