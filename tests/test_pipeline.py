from src.schemas import RetrievalResult


def test_ingest_and_search_end_to_end(pipeline):
    results = pipeline.search("How does the system handle peak load?", k=3, strategy="A")
    assert len(results) == 3
    assert all(isinstance(r, RetrievalResult) for r in results)


def test_peak_load_top_hit_relevant(pipeline):
    results = pipeline.search("How does the system handle peak load?", k=3, strategy="A")
    top_chunk = results[0].chunk.lower()
    assert (
        "autoscaling" in top_chunk
        or "horizontal scaling" in top_chunk
        or "load balancer" in top_chunk
    )


def test_both_strategies_work(pipeline):
    a = pipeline.search("How are credentials managed?", k=2, strategy="A")
    b = pipeline.search("How are credentials managed?", k=2, strategy="B")
    assert len(a) == 2 and a[0].strategy == "A"
    assert len(b) == 2 and b[0].strategy == "B"
    assert b[0].expanded_query is not None
