"""Rule-based / LLM-backed query expansion.

The expander is generative-model-agnostic: any object exposing
`generate_content(prompt) -> obj_with_.text` works. Locally we wire
in `MockGenerativeModel` for deterministic offline behavior; in
production this slot is `vertexai.generative_models.GenerativeModel`.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


PROMPT_TEMPLATE = (
    "Rewrite the following user query to include synonyms, related "
    "technical terms, and expanded abbreviations to improve semantic "
    "retrieval. Do not answer the question. Do not invent facts.\n\n"
    "Query: {query}\n\n"
    "Expanded query:"
)


class QueryExpander:
    """Wraps any model with a `generate_content` method."""

    def __init__(self, model: Any):
        self.model = model

    def expand(self, query: str) -> str:
        prompt = PROMPT_TEMPLATE.format(query=query)
        response = self.model.generate_content(prompt)
        expanded = (response.text or "").strip()
        if not expanded:
            logger.warning("Expander returned empty text; falling back to original query")
            return query
        return expanded
