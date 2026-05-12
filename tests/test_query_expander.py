from unittest.mock import MagicMock

from src.mocks.vertex_generative import MockGenerativeModel
from src.query_expander import QueryExpander


def test_expansion_is_non_empty():
    expander = QueryExpander(MockGenerativeModel("mock"))
    out = expander.expand("How do we deploy a new version?")
    assert isinstance(out, str)
    assert len(out) > 0


def test_peak_load_expansion_contains_expected_synonyms():
    expander = QueryExpander(MockGenerativeModel("mock"))
    out = expander.expand("How does the system handle peak load?").lower()
    assert "autoscaling" in out or "surge" in out


def test_generate_content_called_once_per_expand():
    model = MagicMock()
    model.generate_content.return_value = MagicMock(text="expanded text")
    expander = QueryExpander(model)
    expander.expand("any query")
    assert model.generate_content.call_count == 1
