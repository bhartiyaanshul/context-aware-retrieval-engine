"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.pipeline import RAGPipeline


CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "corpus.txt"


def _load_corpus() -> list[str]:
    text = CORPUS_PATH.read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return paragraphs


@pytest.fixture(scope="session")
def corpus() -> list[str]:
    return _load_corpus()


@pytest.fixture(scope="session")
def pipeline(corpus: list[str]) -> RAGPipeline:
    pipe = RAGPipeline()
    pipe.ingest(corpus)
    return pipe
