# context-aware-retrieval

Local RAG pipeline with two retrieval strategies (raw embedding vs.
LLM-expanded query) and a side-by-side benchmark. Runs fully offline
with structural mocks of the Vertex AI SDK; see
[`docs/vertex_migration.md`](docs/vertex_migration.md) for the swap.

## Install

```bash
pip install -e .
# or, with dev deps
pip install -e ".[dev]"
```

Requires Python 3.11+. The first run downloads the
`sentence-transformers/all-MiniLM-L6-v2` weights (~90 MB) into the
Hugging Face cache.

## Run tests

```bash
pytest
```

Roughly 20 tests, all offline, <30 s on a laptop after the model
weights are cached.

## Run the benchmark

```bash
python scripts/run_benchmark.py
```

Writes:

- `benchmark_results.json` — structured output (every retrieval hit,
  expanded query, Jaccard overlap)
- `retrieval_benchmark.md` — human-readable report with per-query
  tables and a summary

## Architecture

```
                                ┌──────────────────────────┐
                                │     QueryExpander         │
                                │  (MockGenerativeModel)    │
                                └────────────┬─────────────┘
                                             │ expanded text
                                             ▼
       raw query                    ┌──────────────────────┐
        ┌────────┐  ─────────────►  │   EmbeddingService    │
        │ user Q │                  │  MiniLM-L6 (384-dim)  │
        └────────┘  ─────────────►  └──────────┬───────────┘
                                               │ L2-normalized vectors
                                               ▼
                                    ┌─────────────────────┐
                                    │     VectorStore      │
                                    │  FAISS IndexFlatIP   │
                                    └──────────┬──────────┘
                                               │ top-k (chunk, score, id)
                                               ▼
                                    ┌─────────────────────┐
                                    │  RetrievalStrategy   │
                                    │   A: raw    B: exp.  │
                                    └─────────────────────┘
```

## Decision log

- **FAISS over Chroma.** Single-process, in-memory, no server. The
  index is `faiss.IndexFlatIP` so we get exact search; the corpus is
  small enough that approximate indices would only add complexity.
- **`IndexFlatIP` over `IndexFlatL2`.** On L2-normalized vectors
  these produce identical rankings, but inner product is cheaper, the
  scores are bounded in `[-1, 1]`, and the operation matches Vertex
  AI Matching Engine's `DOT_PRODUCT_DISTANCE`. Full reasoning in
  [`docs/similarity_metric.md`](docs/similarity_metric.md).
- **MiniLM-L6 over gecko@003 locally.** 384-dim, ~90 MB,
  CPU-friendly, gives the reviewer a one-command install. The
  `EmbeddingService` abstraction makes gecko a model-name swap;
  see migration doc.
- **Rule-based mock expansion for determinism.** The "LLM" is a
  deterministic synonym table so tests are reproducible and the
  benchmark output is stable across runs. The real Gemini call
  drops in at the same `generate_content(prompt) → response.text`
  seam.
- **Pydantic v2 for result schemas.** Catches shape drift between
  retrieval, the benchmark, and JSON serialization at the type
  boundary instead of in production.

## Further reading

- [`docs/similarity_metric.md`](docs/similarity_metric.md) — why
  cosine for text embeddings, where inner product fits, when to
  deviate.
- [`docs/vertex_migration.md`](docs/vertex_migration.md) — code-level
  diff to swap in Vertex AI embeddings, Matching Engine, and Gemini,
  plus production concerns (caching, retries, quotas, evaluation).
