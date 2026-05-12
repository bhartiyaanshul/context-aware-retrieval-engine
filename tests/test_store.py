import numpy as np
import pytest

from src.store import VectorStore


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def test_results_in_descending_score_order():
    store = VectorStore(dim=4)
    vecs = _unit(np.array([[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 1, 0, 0]], dtype=np.float32))
    store.add(vecs, ["a", "b", "c"])
    query = _unit(np.array([[1, 0, 0, 0]], dtype=np.float32))
    hits = store.search(query, k=3)
    scores = [h[1] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0][0] == "a"


def test_k_is_respected():
    store = VectorStore(dim=4)
    vecs = _unit(np.eye(4, dtype=np.float32))
    store.add(vecs, ["a", "b", "c", "d"])
    query = _unit(np.array([[1, 0, 0, 0]], dtype=np.float32))
    assert len(store.search(query, k=2)) == 2
    assert len(store.search(query, k=10)) == 4  # capped at index size


def test_empty_store_search_raises():
    store = VectorStore(dim=4)
    query = _unit(np.array([[1, 0, 0, 0]], dtype=np.float32))
    with pytest.raises(ValueError):
        store.search(query, k=3)
