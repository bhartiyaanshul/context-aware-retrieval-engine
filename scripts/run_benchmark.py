"""Benchmark: compare Strategy A (raw) vs. Strategy B (expanded) on five queries.

Run from repo root:
    python scripts/run_benchmark.py

Writes:
    benchmark_results.json   — full structured output
    retrieval_benchmark.md   — human-readable side-by-side analysis
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Make `src` importable when running this file directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import RAGPipeline  # noqa: E402
from src.schemas import BenchmarkRow, RetrievalResult  # noqa: E402

logger = logging.getLogger("benchmark")


QUERIES: list[str] = [
    "How does the system handle peak load?",
    "What happens when the DB goes down?",
    "How are credentials managed?",
    "Show me logs",
    "How do we deploy a new version?",
]


def _jaccard(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def _winner(jaccard: float, a: list[RetrievalResult], b: list[RetrievalResult]) -> str:
    if jaccard == 1.0:
        return "Tie"
    a_top = a[0].score if a else 0.0
    b_top = b[0].score if b else 0.0
    if abs(a_top - b_top) < 1e-4:
        return "Tie"
    return "B" if b_top > a_top else "A"


def _notes(query: str, jaccard: float, a: list[RetrievalResult], b: list[RetrievalResult]) -> str:
    a_ids = [r.chunk_id for r in a]
    b_ids = [r.chunk_id for r in b]
    new_in_b = sorted(set(b_ids) - set(a_ids))
    dropped = sorted(set(a_ids) - set(b_ids))
    parts = [f"Jaccard(A,B)={jaccard:.2f}."]
    if new_in_b:
        parts.append(f"B surfaces new chunk_ids {new_in_b}.")
    if dropped:
        parts.append(f"B drops chunk_ids {dropped} from A.")
    if jaccard == 1.0:
        parts.append("Expansion did not change retrieval — synonyms add semantic noise without changing neighbors.")
    elif jaccard >= 0.5:
        parts.append("Expansion adjusts neighbors but keeps most of A's hits.")
    else:
        parts.append("Expansion meaningfully reshapes the neighborhood.")
    return " ".join(parts)


def _load_corpus(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def _render_results_table(a: list[RetrievalResult], b: list[RetrievalResult]) -> str:
    rows = ["| Rank | Strategy A (chunk_id, snippet) | Score | Strategy B (chunk_id, snippet) | Score |",
            "| ---: | --- | ---: | --- | ---: |"]
    k = max(len(a), len(b))
    for i in range(k):
        ra = a[i] if i < len(a) else None
        rb = b[i] if i < len(b) else None
        a_cell = f"{ra.chunk_id}: {ra.chunk[:90].replace(chr(10), ' ')}…" if ra else "—"
        a_score = f"{ra.score:.3f}" if ra else "—"
        b_cell = f"{rb.chunk_id}: {rb.chunk[:90].replace(chr(10), ' ')}…" if rb else "—"
        b_score = f"{rb.score:.3f}" if rb else "—"
        rows.append(f"| {i + 1} | {a_cell} | {a_score} | {b_cell} | {b_score} |")
    return "\n".join(rows)


def run_benchmark(pipeline: RAGPipeline, queries: list[str], k: int = 3) -> list[BenchmarkRow]:
    rows: list[BenchmarkRow] = []
    for q in queries:
        logger.info("Benchmarking query: %s", q)
        a = pipeline.search(q, k=k, strategy="A")
        b = pipeline.search(q, k=k, strategy="B")
        expanded = b[0].expanded_query if b else pipeline.expander.expand(q)
        jaccard = _jaccard([r.chunk_id for r in a], [r.chunk_id for r in b])
        rows.append(
            BenchmarkRow(
                query=q,
                strategy_a=a,
                strategy_b=b,
                expanded_query=expanded or q,
                jaccard_overlap=jaccard,
                notes=_notes(q, jaccard, a, b),
            )
        )
    return rows


def write_json(rows: list[BenchmarkRow], path: Path) -> None:
    payload = [row.model_dump() for row in rows]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_markdown(rows: list[BenchmarkRow], path: Path) -> None:
    lines: list[str] = []
    lines.append("# Retrieval Benchmark: Raw vs. Expanded Query\n")
    lines.append(
        "This benchmark compares two retrieval strategies over the same FAISS "
        "index. Strategy A embeds the user's query verbatim. Strategy B first "
        "expands the query with synonyms and related technical terms through a "
        "deterministic rule-based mock of a Vertex Generative model, then "
        "embeds the expanded form. All scores are cosine similarity (inner "
        "product on L2-normalized embeddings).\n"
    )

    for i, row in enumerate(rows, start=1):
        lines.append(f"## Query {i}: {row.query}\n")
        lines.append(f"**Expanded query:** `{row.expanded_query}`\n")
        lines.append(_render_results_table(row.strategy_a, row.strategy_b))
        lines.append("")
        lines.append(f"**Jaccard overlap (chunk_id sets):** {row.jaccard_overlap:.2f}\n")
        lines.append(f"**Analysis:** {row.notes}\n")

    # Summary
    lines.append("## Summary\n")
    lines.append("| Query | A top-1 | B top-1 | Overlap | Winner |")
    lines.append("| --- | ---: | ---: | ---: | :---: |")
    for row in rows:
        a_top = row.strategy_a[0].score if row.strategy_a else 0.0
        b_top = row.strategy_b[0].score if row.strategy_b else 0.0
        winner = _winner(row.jaccard_overlap, row.strategy_a, row.strategy_b)
        lines.append(
            f"| {row.query} | {a_top:.3f} | {b_top:.3f} | {row.jaccard_overlap:.2f} | {winner} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    corpus_path = REPO_ROOT / "data" / "corpus.txt"
    json_out = REPO_ROOT / "benchmark_results.json"
    md_out = REPO_ROOT / "retrieval_benchmark.md"

    logger.info("Loading corpus from %s", corpus_path)
    corpus = _load_corpus(corpus_path)
    logger.info("Loaded %d paragraphs", len(corpus))

    logger.info("Initializing pipeline")
    pipe = RAGPipeline()
    pipe.ingest(corpus)

    rows = run_benchmark(pipe, QUERIES, k=3)
    write_json(rows, json_out)
    write_markdown(rows, md_out)

    print(f"Wrote {json_out.relative_to(REPO_ROOT)}, {md_out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
