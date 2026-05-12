import numpy as np

from src.embeddings import EmbeddingService


def test_embed_shape_and_dtype():
    svc = EmbeddingService()
    out = svc.embed(["hello world", "another sentence"])
    assert out.shape == (2, 384)
    assert out.dtype == np.float32


def test_embed_is_l2_normalized():
    svc = EmbeddingService()
    out = svc.embed(["the quick brown fox", "lazy dogs sleep"])
    norms = np.linalg.norm(out, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_embed_is_deterministic():
    svc = EmbeddingService()
    a = svc.embed(["repeatable input"])
    b = svc.embed(["repeatable input"])
    assert np.allclose(a, b, atol=1e-6)


def test_embed_one_returns_2d():
    svc = EmbeddingService()
    out = svc.embed_one("single string")
    assert out.shape == (1, 384)
