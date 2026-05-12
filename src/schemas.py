"""Pydantic v2 result schemas used across the retrieval pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RetrievalResult(BaseModel):
    """A single ranked retrieval hit."""

    chunk: str
    score: float
    rank: int = Field(ge=1)
    chunk_id: int = Field(ge=0)
    strategy: Literal["A", "B"]
    expanded_query: str | None = None


class BenchmarkRow(BaseModel):
    """One row of the side-by-side strategy benchmark."""

    query: str
    strategy_a: list[RetrievalResult]
    strategy_b: list[RetrievalResult]
    expanded_query: str
    jaccard_overlap: float
    notes: str
