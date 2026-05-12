# Retrieval Benchmark Report

> Generated: 2026-05-12 08:58 UTC  |  Model: `all-MiniLM-L6-v2`  |  Metric: `cosine (IndexFlatIP on L2-normalised vectors)`  |  Corpus: 10 chunks  |  Top-K: 3

---

## Executive Summary

| Strategy | Description |
| --- | --- |
| **Strategy A** | Embeds the raw user query and performs direct cosine similarity search. |
| **Strategy B** | Passes the query through a `GenerativeModel` for keyword expansion, then embeds the enriched string before searching. |

Query expansion (Strategy B) broadens semantic coverage, retrieving chunks that share conceptual overlap with the query even when the exact vocabulary differs. The trade-off is a small increase in latency for the expansion step.

---

## Query 1: _How does the system handle peak load?_

**Strategy A — Raw Vector Search**

|   Rank | Chunk ID   |   Score | Snippet                                                                                |
|--------|------------|---------|----------------------------------------------------------------------------------------|
|      1 | chunk_001  |  0.4894 | Horizontal scaling is the primary strategy for handling peak load in distributed [...] |
|      2 | chunk_009  |  0.3204 | GKE Cluster Autoscaler monitors pending pod scheduling events and automatically [...]  |
|      3 | chunk_007  |  0.3004 | Google Cloud Monitoring provides a full-stack observability platform integrating [...] |

**Strategy B — AI-Enhanced (Query Expansion)**

> _Expanded query:_ `How does the system handle peak load? | horizontal scaling autoscaling load balancing traffic spike burst capacity [...]`

|   Rank | Chunk ID   |   Score | Snippet                                                                                |
|--------|------------|---------|----------------------------------------------------------------------------------------|
|      1 | chunk_001  |  0.8293 | Horizontal scaling is the primary strategy for handling peak load in distributed [...] |
|      2 | chunk_009  |  0.595  | GKE Cluster Autoscaler monitors pending pod scheduling events and automatically [...]  |
|      3 | chunk_002  |  0.4871 | Google Cloud Pub/Sub provides a fully managed messaging service that decouples [...]   |

**Divergence:** _(different ranking — expansion shifted results)_

---

## Query 2: _What are the consistency guarantees in distributed storage?_

**Strategy A — Raw Vector Search**

|   Rank | Chunk ID   |   Score | Snippet                                                                                    |
|--------|------------|---------|--------------------------------------------------------------------------------------------|
|      1 | chunk_003  |  0.6948 | Cloud Spanner provides externally consistent, globally distributed ACID transactions [...] |
|      2 | chunk_004  |  0.5488 | Cloud Bigtable is a wide-column NoSQL store optimised for high-throughput, low- [...]      |
|      3 | chunk_008  |  0.3622 | Cloud Dataflow is a fully managed Apache Beam runner for both bounded batch and [...]      |

**Strategy B — AI-Enhanced (Query Expansion)**

> _Expanded query:_ `What are the consistency guarantees in distributed storage? | ACID transactions strong consistency eventual [...]`

|   Rank | Chunk ID   |   Score | Snippet                                                                                    |
|--------|------------|---------|--------------------------------------------------------------------------------------------|
|      1 | chunk_003  |  0.7228 | Cloud Spanner provides externally consistent, globally distributed ACID transactions [...] |
|      2 | chunk_004  |  0.6277 | Cloud Bigtable is a wide-column NoSQL store optimised for high-throughput, low- [...]      |
|      3 | chunk_008  |  0.3948 | Cloud Dataflow is a fully managed Apache Beam runner for both bounded batch and [...]      |

**Divergence:** _(same ranking as Strategy A)_

---

## Query 3: _How is authentication managed across microservices?_

**Strategy A — Raw Vector Search**

|   Rank | Chunk ID   |   Score | Snippet                                                                                   |
|--------|------------|---------|-------------------------------------------------------------------------------------------|
|      1 | chunk_005  |  0.5559 | Google Cloud IAM uses a hierarchical resource model — Organisation → Folder → [...]       |
|      2 | chunk_006  |  0.4532 | Anthos Service Mesh (built on Istio) provides transparent mutual TLS (mTLS) between [...] |
|      3 | chunk_001  |  0.217  | Horizontal scaling is the primary strategy for handling peak load in distributed [...]    |

**Strategy B — AI-Enhanced (Query Expansion)**

> _Expanded query:_ `How is authentication managed across microservices? | IAM identity access management Workload Identity JWT OIDC [...]`

|   Rank | Chunk ID   |   Score | Snippet                                                                                   |
|--------|------------|---------|-------------------------------------------------------------------------------------------|
|      1 | chunk_005  |  0.7039 | Google Cloud IAM uses a hierarchical resource model — Organisation → Folder → [...]       |
|      2 | chunk_006  |  0.6058 | Anthos Service Mesh (built on Istio) provides transparent mutual TLS (mTLS) between [...] |
|      3 | chunk_001  |  0.2836 | Horizontal scaling is the primary strategy for handling peak load in distributed [...]    |

**Divergence:** _(same ranking as Strategy A)_

---

## Similarity Metric: Cosine vs Euclidean

| Criterion | Cosine Similarity ✓ | Euclidean Distance ✗ |
| --- | --- | --- |
| Scale invariance | Yes — direction only, ignores magnitude | No — penalises different-length texts |
| High-dimensional stability | Stable at 384 dims | Curse of dimensionality degrades signal |
| Semantic encoding | Meaning lives in vector direction | Meaning conflated with magnitude |
| Industry standard | Used by gecko, OpenAI, Cohere | Rarely used for semantic text search |

**Implementation:** `faiss.IndexFlatIP` on L2-normalised vectors.  When all vectors are unit length, inner product equals cosine similarity exactly, so no explicit normalisation is needed at query time — giving ~2× throughput vs computing cosine scores directly.

---

## Production Migration: Vertex AI Vector Search (Matching Engine)

| Component | Local (this repo) | Production (GCP) |
| --- | --- | --- |
| Embedding model | `LocalEmbeddingModel` (sentence-transformers) | `TextEmbeddingModel.from_pretrained('textembedding-gecko@003')` |
| Vector store | `FAISSVectorStore` (in-memory) | `MatchingEngineIndex` + `MatchingEngineIndexEndpoint` |
| Generative model | `MockGenerativeModel` | `GenerativeModel('gemini-1.5-pro')` |
| Corpus storage | In-memory Python list | Cloud Storage bucket (JSONL) |
| Serving | Local Python process | Cloud Run / GKE (private VPC endpoint) |

**Migration steps:**

```python
# 1. Swap embedding model
from vertexai.language_models import TextEmbeddingModel
embed_model = TextEmbeddingModel.from_pretrained('textembedding-gecko@003')

# 2. Create Matching Engine index (run once)
from google.cloud import aiplatform
index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name='rag-index',
    dimensions=768,          # gecko@003 outputs 768-dim
    approximate_neighbors_count=150,
    distance_measure_type='DOT_PRODUCT_DISTANCE',  # cosine on normalised vecs
)

# 3. Deploy endpoint and upsert vectors
endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
    display_name='rag-endpoint', public_endpoint_enabled=True
)
endpoint.deploy_index(index=index, deployed_index_id='rag_deployed')
index.upsert_datapoints(datapoints=[...])   # list of IndexDatapoint

# 4. Query at runtime
neighbours = endpoint.find_neighbors(
    deployed_index_id='rag_deployed',
    queries=[query_embedding],
    num_neighbors=3,
)
```

Key considerations:
- Use **VPC peering** for the index endpoint to keep data off the public internet.
- Store corpus JSONL in GCS; trigger re-indexing via a Cloud Run Job on update.
- Replace `MockGenerativeModel` with the real `GenerativeModel` — the expansion   prompt template requires no changes.
- gecko@003 outputs 768-dim vectors; update `FAISSVectorStore(dimension=768)`   and the Matching Engine `dimensions` parameter accordingly.