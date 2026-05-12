from src.mocks.vertex_embedding import MockTextEmbeddingModel
from src.mocks.vertex_generative import MockGenerativeModel


def test_embedding_mock_shape_matches_vertex():
    model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
    out = model.get_embeddings(["hello"])
    assert isinstance(out, list)
    values = out[0].values
    assert isinstance(values, list)
    assert len(values) == 384
    assert all(isinstance(v, float) for v in values)


def test_generative_mock_text_field():
    resp = MockGenerativeModel("gemini-mock").generate_content("hello world")
    assert isinstance(resp.text, str)
    assert len(resp.text) > 0


def test_generative_mock_candidates_mirror_text():
    resp = MockGenerativeModel("gemini-mock").generate_content("peak load query")
    assert resp.candidates
    inner = resp.candidates[0].content.parts[0].text
    assert inner == resp.text
