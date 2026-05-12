# Retrieval Benchmark: Raw vs. Expanded Query

This benchmark compares two retrieval strategies over the same FAISS index. Strategy A embeds the user's query verbatim. Strategy B first expands the query with synonyms and related technical terms through a deterministic rule-based mock of a Vertex Generative model, then embeds the expanded form. All scores are cosine similarity (inner product on L2-normalized embeddings).

## Query 1: How does the system handle peak load?

**Expanded query:** `How does the system handle peak load? high traffic spike surge autoscaling horizontal scaling load balancer traffic distribution`

| Rank | Strategy A (chunk_id, snippet) | Score | Strategy B (chunk_id, snippet) | Score |
| ---: | --- | ---: | --- | ---: |
| 1 | 2: A global load balancer sits in front of every public endpoint and is responsible for traff… | 0.535 | 2: A global load balancer sits in front of every public endpoint and is responsible for traff… | 0.653 |
| 2 | 1: Every API tier in the fleet is designed as a stateless component, with no server-side sess… | 0.361 | 1: Every API tier in the fleet is designed as a stateless component, with no server-side sess… | 0.418 |
| 3 | 0: Service replica counts are governed by the Kubernetes HPA controller. Each workload declar… | 0.351 | 0: Service replica counts are governed by the Kubernetes HPA controller. Each workload declar… | 0.325 |

**Jaccard overlap (chunk_id sets):** 1.00

**Analysis:** Jaccard(A,B)=1.00. Expansion did not change retrieval — synonyms add semantic noise without changing neighbors.

## Query 2: What happens when the DB goes down?

**Expanded query:** `What happens when the DB goes down? failure outage unavailable crash database persistence layer data store`

| Rank | Strategy A (chunk_id, snippet) | Score | Strategy B (chunk_id, snippet) | Score |
| ---: | --- | ---: | --- | ---: |
| 1 | 5: Each primary database has at least two synchronous replicas in separate availability zones… | 0.381 | 5: Each primary database has at least two synchronous replicas in separate availability zones… | 0.498 |
| 2 | 2: A global load balancer sits in front of every public endpoint and is responsible for traff… | 0.265 | 4: Releases flow through a CI/CD pipeline that builds an immutable container image, runs unit… | 0.289 |
| 3 | 4: Releases flow through a CI/CD pipeline that builds an immutable container image, runs unit… | 0.261 | 3: The caching layer is built on Redis clusters with per-key TTL policies tuned to the freshn… | 0.251 |

**Jaccard overlap (chunk_id sets):** 0.50

**Analysis:** Jaccard(A,B)=0.50. B surfaces new chunk_ids [3]. B drops chunk_ids [2] from A. Expansion adjusts neighbors but keeps most of A's hits.

## Query 3: How are credentials managed?

**Expanded query:** `How are credentials managed? secrets api keys tokens auth`

| Rank | Strategy A (chunk_id, snippet) | Score | Strategy B (chunk_id, snippet) | Score |
| ---: | --- | ---: | --- | ---: |
| 1 | 6: Secrets management is centralized in HashiCorp Vault, fronted by a sidecar that injects cr… | 0.570 | 6: Secrets management is centralized in HashiCorp Vault, fronted by a sidecar that injects cr… | 0.644 |
| 2 | 8: Infrastructure is defined entirely in Terraform, with modules per service and environments… | 0.201 | 3: The caching layer is built on Redis clusters with per-key TTL policies tuned to the freshn… | 0.234 |
| 3 | 7: Observability rests on three pillars: structured logs, metrics, and distributed traces. Ap… | 0.175 | 8: Infrastructure is defined entirely in Terraform, with modules per service and environments… | 0.167 |

**Jaccard overlap (chunk_id sets):** 0.50

**Analysis:** Jaccard(A,B)=0.50. B surfaces new chunk_ids [3]. B drops chunk_ids [7] from A. Expansion adjusts neighbors but keeps most of A's hits.

## Query 4: Show me logs

**Expanded query:** `Show me logs logging observability telemetry traces`

| Rank | Strategy A (chunk_id, snippet) | Score | Strategy B (chunk_id, snippet) | Score |
| ---: | --- | ---: | --- | ---: |
| 1 | 7: Observability rests on three pillars: structured logs, metrics, and distributed traces. Ap… | 0.332 | 7: Observability rests on three pillars: structured logs, metrics, and distributed traces. Ap… | 0.600 |
| 2 | 6: Secrets management is centralized in HashiCorp Vault, fronted by a sidecar that injects cr… | 0.144 | 6: Secrets management is centralized in HashiCorp Vault, fronted by a sidecar that injects cr… | 0.203 |
| 3 | 5: Each primary database has at least two synchronous replicas in separate availability zones… | 0.095 | 4: Releases flow through a CI/CD pipeline that builds an immutable container image, runs unit… | 0.187 |

**Jaccard overlap (chunk_id sets):** 0.50

**Analysis:** Jaccard(A,B)=0.50. B surfaces new chunk_ids [4]. B drops chunk_ids [5] from A. Expansion adjusts neighbors but keeps most of A's hits.

## Query 5: How do we deploy a new version?

**Expanded query:** `How do we deploy a new version? release rollout ship CI/CD pipeline`

| Rank | Strategy A (chunk_id, snippet) | Score | Strategy B (chunk_id, snippet) | Score |
| ---: | --- | ---: | --- | ---: |
| 1 | 4: Releases flow through a CI/CD pipeline that builds an immutable container image, runs unit… | 0.456 | 4: Releases flow through a CI/CD pipeline that builds an immutable container image, runs unit… | 0.619 |
| 2 | 8: Infrastructure is defined entirely in Terraform, with modules per service and environments… | 0.291 | 8: Infrastructure is defined entirely in Terraform, with modules per service and environments… | 0.223 |
| 3 | 5: Each primary database has at least two synchronous replicas in separate availability zones… | 0.192 | 5: Each primary database has at least two synchronous replicas in separate availability zones… | 0.206 |

**Jaccard overlap (chunk_id sets):** 1.00

**Analysis:** Jaccard(A,B)=1.00. Expansion did not change retrieval — synonyms add semantic noise without changing neighbors.

## Summary

| Query | A top-1 | B top-1 | Overlap | Winner |
| --- | ---: | ---: | ---: | :---: |
| How does the system handle peak load? | 0.535 | 0.653 | 1.00 | Tie |
| What happens when the DB goes down? | 0.381 | 0.498 | 0.50 | B |
| How are credentials managed? | 0.570 | 0.644 | 0.50 | B |
| Show me logs | 0.332 | 0.600 | 0.50 | B |
| How do we deploy a new version? | 0.456 | 0.619 | 1.00 | Tie |
