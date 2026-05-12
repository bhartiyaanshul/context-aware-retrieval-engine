"""Structural mock of `vertexai.generative_models.GenerativeModel`.

`generate_content(prompt)` returns an object whose shape mirrors the
real SDK: top-level `.text` plus `.candidates[0].content.parts[0].text`.

The "model" itself is a deterministic rule-based query expander that
looks up vocabulary in a synonym table. This keeps tests fast and
reproducible without any network calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field


SYNONYM_TABLE: dict[str, list[str]] = {
    # Multi-word keys are scanned first so "peak load" wins over "load".
    "peak load": [
        "high traffic",
        "spike",
        "surge",
        "autoscaling",
        "horizontal scaling",
        "load balancer",
        "traffic distribution",
    ],
    "message queue": ["kafka", "broker", "async", "queue"],
    "response time": ["latency", "p99", "tail latency"],
    # Single-word keys
    "db": ["database", "persistence layer", "data store"],
    "database": ["db", "persistence", "data store"],
    "down": ["failure", "outage", "unavailable", "crash"],
    "credentials": ["secrets", "api keys", "tokens", "auth"],
    "secrets": ["credentials", "api keys", "tokens"],
    "logs": ["logging", "observability", "telemetry", "traces"],
    "deploy": ["release", "rollout", "ship", "CI/CD pipeline"],
    "deployment": ["release", "rollout", "ci/cd"],
    "scaling": ["autoscaling", "horizontal scaling", "capacity"],
    "cache": ["caching", "memoization", "redis"],
    "queue": ["message queue", "kafka", "broker", "async"],
    "latency": ["response time", "p99", "tail latency"],
    "error": ["exception", "failure", "fault"],
    "monitor": ["observability", "metrics", "alerting"],
}


@dataclass
class MockPart:
    text: str = ""


@dataclass
class MockContent:
    parts: list[MockPart] = field(default_factory=list)


@dataclass
class MockCandidate:
    content: MockContent = field(default_factory=MockContent)


@dataclass
class MockResponse:
    """Mirrors `GenerationResponse`: top-level `.text` plus structured candidates."""

    text: str = ""
    candidates: list[MockCandidate] = field(default_factory=list)


def _extract_query(prompt: str) -> str:
    """Pull the user query out of the templated prompt."""
    marker = "Query:"
    if marker in prompt:
        after = prompt.split(marker, 1)[1]
        # Stop at the next labeled section if present.
        for stop in ("\nExpanded query:", "Expanded query:"):
            if stop in after:
                after = after.split(stop, 1)[0]
                break
        return after.strip()
    # Fallback: last non-empty line of the prompt.
    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    return lines[-1] if lines else prompt.strip()


def _expand_query(query: str) -> str:
    """Append deduped synonyms for every matching key in the query."""
    lower = query.lower()
    seen: set[str] = set()
    additions: list[str] = []

    # Multi-word keys first so they match before their constituent words.
    keys_sorted = sorted(SYNONYM_TABLE.keys(), key=lambda k: -len(k))
    for key in keys_sorted:
        if key in lower:
            for syn in SYNONYM_TABLE[key]:
                s = syn.strip()
                if s and s.lower() not in seen:
                    seen.add(s.lower())
                    additions.append(s)

    if not additions:
        return query
    return f"{query} " + " ".join(additions)


class MockGenerativeModel:
    """Drop-in for `GenerativeModel(model_name).generate_content(prompt)`."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    def generate_content(self, prompt: str) -> MockResponse:
        query = _extract_query(prompt)
        expanded = _expand_query(query)
        part = MockPart(text=expanded)
        candidate = MockCandidate(content=MockContent(parts=[part]))
        return MockResponse(text=expanded, candidates=[candidate])
