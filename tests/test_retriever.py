from src.retriever import ExpandedQueryStrategy, RawVectorStrategy
from src.schemas import RetrievalResult


def test_strategies_return_list_of_retrieval_result(pipeline):
    a = RawVectorStrategy(pipeline.embedding_service, pipeline.store).retrieve(
        "How does the system handle peak load?", k=3
    )
    b = ExpandedQueryStrategy(
        pipeline.embedding_service, pipeline.store, pipeline.expander
    ).retrieve("How does the system handle peak load?", k=3)
    assert isinstance(a, list) and all(isinstance(r, RetrievalResult) for r in a)
    assert isinstance(b, list) and all(isinstance(r, RetrievalResult) for r in b)


def test_strategy_a_and_b_differ_on_peak_load(pipeline):
    """A and B can legitimately retrieve the same paragraphs, but their
    scores must differ — equal scores would prove expansion is a no-op
    (the same query reached the store both times).
    """
    query = "How does the system handle peak load?"
    a = RawVectorStrategy(pipeline.embedding_service, pipeline.store).retrieve(query, k=3)
    b = ExpandedQueryStrategy(
        pipeline.embedding_service, pipeline.store, pipeline.expander
    ).retrieve(query, k=3)
    a_scores = [round(r.score, 4) for r in a]
    b_scores = [round(r.score, 4) for r in b]
    assert a_scores != b_scores, (
        "Strategy A and B produced identical scores — expansion is likely a no-op"
    )


def test_strategy_b_populates_expanded_query(pipeline):
    b = ExpandedQueryStrategy(
        pipeline.embedding_service, pipeline.store, pipeline.expander
    ).retrieve("How are credentials managed?", k=2)
    assert all(r.expanded_query for r in b)
    assert all(r.strategy == "B" for r in b)
