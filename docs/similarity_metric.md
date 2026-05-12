# Why cosine similarity for text embeddings

## Cosine over Euclidean

Transformer text embeddings encode meaning into direction, not magnitude.
The norm of a hidden-state vector correlates with token frequency,
sequence length, and other artifacts of the encoder — it carries
almost no semantic signal. Two paraphrases of "the database is down"
can have appreciably different norms while pointing the same way; a
distance metric that includes magnitude (Euclidean) will penalize that
difference and rank one above the other for spurious reasons.

Cosine similarity, `cos(a, b) = (a · b) / (‖a‖ ‖b‖)`, factors magnitude
out entirely. It measures only the angle between two vectors, which is
what we actually want from semantic search.

## Algebraic equivalence on unit vectors

On L2-normalized vectors (`‖a‖ = ‖b‖ = 1`), Euclidean and cosine give
the same ranking. The identity is one line:

```
‖a − b‖² = ‖a‖² + ‖b‖² − 2 a · b = 2 − 2·cos(a, b)
```

Larger cosine ⇔ smaller Euclidean. Sorting by either produces the same
ordered list. So once we normalize, the choice between `IndexFlatIP`
(inner product) and `IndexFlatL2` (squared Euclidean) is about
ergonomics and cost, not correctness.

## Why inner product wins in practice

On unit vectors, `a · b = cos(a, b)`. Inner product is then:

- **Cheaper.** One multiply-add per dimension; no subtraction, no
  square-root, no per-vector norm. FAISS exploits SIMD effectively
  here.
- **Bounded and interpretable.** Scores sit in `[-1, 1]`. Thresholding,
  reranking, and reporting (`top1_score = 0.74`) are immediately
  meaningful. Euclidean distances on unit vectors live in `[0, 2]` and
  invert the "higher is better" convention most callers expect.
- **Matches production.** Vertex AI Matching Engine's
  `DOT_PRODUCT_DISTANCE` is the same operation. Picking IP locally
  means the local results and the cloud results are scored on the
  same scale.

## When you'd choose differently

- **Magnitude carries signal.** In recommender systems where item
  vectors encode popularity (CTR-weighted embeddings, ALS factors),
  dropping magnitude throws away the prior. Use raw dot product
  without normalization.
- **You need a metric space.** Some clustering algorithms (k-means
  proper, DBSCAN with metric=`euclidean`) assume a true distance.
  Cosine isn't a metric — it fails the triangle inequality — though
  `1 − cos` on unit vectors is. If you must use a true metric,
  Euclidean over normalized vectors is the standard workaround.
- **Asymmetric similarity.** When query and document distributions
  differ substantially (cross-encoder rerank, late-interaction
  ColBERT), a learned similarity outperforms cosine. Cosine remains
  the right cheap first-stage filter.

For this project the embeddings are bi-encoder transformer outputs
used for symmetric retrieval — cosine via inner product on
L2-normalized vectors is the default and the right call.
