# Migrating to Vertex AI

The local stack is structured so the migration is a series of small,
isolated swaps rather than a refactor. Each section below shows the
exact change and the corresponding production concerns that don't
exist locally.

## 1. Embedding SDK swap

Local (current):

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode(texts, convert_to_numpy=True)
```

Vertex (production):

```python
from vertexai.language_models import TextEmbeddingModel
model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
embeddings = model.get_embeddings(texts)
vectors = np.asarray([e.values for e in embeddings])
```

Because `EmbeddingService` accepts any object that exposes either
`encode()` or `get_embeddings()`, calling code does not change. The
only follow-up is **dimension**: gecko@003 emits 768-dim vectors
where MiniLM emits 384, so the FAISS / Matching Engine index must be
created at the new dimension, and any pinned `_EMBED_DIM` is updated.

## 2. Matching Engine index

The local FAISS `IndexFlatIP` becomes a Matching Engine tree-AH
index with `distance_measure_type="DOT_PRODUCT_DISTANCE"`. That
setting performs an inner product on the stored vectors and is the
direct equivalent of our local choice, so ranking behavior is
preserved when the inputs remain L2-normalized.

```python
from google.cloud import aiplatform

index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name="rag-corpus-v1",
    contents_delta_uri="gs://my-bucket/embeddings/",
    dimensions=768,
    approximate_neighbors_count=50,
    distance_measure_type="DOT_PRODUCT_DISTANCE",
    leaf_node_embedding_count=500,
)
```

Each line of the GCS manifest is one JSONL record:

```json
{"id": "doc_0", "embedding": [0.12, -0.34, 0.07, ...]}
{"id": "doc_1", "embedding": [-0.05, 0.21, 0.11, ...]}
```

The index is deployed to an `IndexEndpoint`, and queries become:

```python
endpoint = aiplatform.MatchingEngineIndexEndpoint(endpoint_name)
results = endpoint.match(
    deployed_index_id="rag_corpus_v1",
    queries=[query_vector.tolist()],
    num_neighbors=k,
)
```

`VectorStore` is then a thin wrapper that calls `endpoint.match`
instead of `index.search`.

## 3. Generative SDK swap

Local (current):

```python
from src.mocks.vertex_generative import MockGenerativeModel
gen = MockGenerativeModel("gemini-mock")
```

Vertex (production):

```python
from vertexai.generative_models import GenerativeModel
gen = GenerativeModel("gemini-1.5-flash")
```

`QueryExpander` is unchanged — it only needs `generate_content(prompt)`
returning an object with a `.text` attribute. The prompt template
also stays the same.

What needs to be added around the real call:

- **Retries with exponential backoff** on 429 and 5xx. `tenacity` with
  `wait_exponential(max=30)` and a 3-attempt cap is the usual pattern.
- **Timeout** (`request_options={"timeout": 5}`) so a stuck call
  doesn't blow the request budget.
- **Token usage logging.** `response.usage_metadata` carries
  `prompt_token_count` and `candidates_token_count` — these go to
  metrics for cost tracking.

## 4. Production concerns absent locally

- **Streaming vs batch index updates.** Locally we rebuild the
  in-memory index on every process start. In production, Matching
  Engine supports both streaming updates (single-vector upserts via
  `upsert_datapoints`, used for fresh content) and batch updates
  (rebuild from GCS, used for full corpus refreshes). Pick streaming
  for low-latency ingestion paths and batch for nightly rebuilds.
- **Index versioning and rollback.** Each index revision should be
  deployable side-by-side on the same endpoint with traffic splits,
  so a bad rebuild can be rolled back by shifting the split rather
  than re-running ingestion. Pin the deployed index ID in config and
  treat it like any other deployable.
- **Cost of generative expansion.** A Gemini call per query at scale
  is the dominant line item. Cache expansions in Redis keyed by a
  hash of the normalized query, with a 24-hour TTL. For traffic
  with long-tail queries the hit rate is modest; for chat-like
  workloads where the same intent appears repeatedly the hit rate
  approaches 70% in practice.
- **Latency budget.** Matching Engine p50 is roughly 10 ms; Gemini
  Flash p50 is 200–500 ms. The expansion call dominates the request,
  so the cache above also pays for itself in latency. For very short
  or known-pattern queries, skip expansion entirely and serve
  Strategy A — the benchmark in `retrieval_benchmark.md` shows that
  short queries can be a net loss for B.
- **Evaluation in production.** Offline benchmarks are necessary but
  not sufficient. Shadow traffic (route N% of real queries through
  both strategies, log both result sets) and A/B testing on a
  downstream success metric (click-through, conversion, "was this
  helpful?") catch real-world drift. Maintain a small labeled set
  for Recall@k and MRR so regressions are detectable before
  shipping.
- **Authentication and quotas.** Vertex uses Application Default
  Credentials in production via workload identity. Quotas are
  per-region and per-model; alert at 70% of quota and document the
  fallback (cached expansion, or skip-expansion).
