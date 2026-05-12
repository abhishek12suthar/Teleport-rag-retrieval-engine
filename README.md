# Context-Aware Retrieval Engine

> Senior Gen AI Assessment — Semantic RAG & Vector Search  
> Focus: Embeddings · Vector Databases · Retrieval Logic · Benchmarking

---

## Overview

This project implements a local **Retrieval-Augmented Generation (RAG)** pipeline
that ingests raw text, generates embeddings, and performs semantic similarity
search.  Two retrieval strategies are benchmarked head-to-head:

| Strategy | Method |
| --- | --- |
| **A — Raw Vector Search** | Embeds the user query verbatim; finds nearest corpus chunks via cosine similarity. |
| **B — AI-Enhanced Retrieval** | Passes the query through a `GenerativeModel` for keyword expansion before embedding and searching. |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         RAGPipeline                              │
│                                                                  │
│  ingest(corpus)                                                  │
│    └─▶  LocalEmbeddingModel.encode()  ──▶  FAISSVectorStore      │
│                                                                  │
│  query_strategy_a(query)                                         │
│    └─▶  embed(query)  ──▶  FAISS.search()  ──▶  SearchResult[]  │
│                                                                  │
│  query_strategy_b(query)                                         │
│    └─▶  GenerativeModel.expand(query)                            │
│         └─▶  embed(expanded_query)  ──▶  FAISS.search()         │
│                                          └─▶  SearchResult[]    │
└──────────────────────────────────────────────────────────────────┘
```

### Module Map

```
rag-retrieval-engine/
├── data/
│   └── corpus.py               10 GCP/distributed-systems paragraphs
├── src/
│   ├── embeddings/
│   │   ├── local_model.py      sentence-transformers wrapper (gecko simulator)
│   │   └── vertex_mock.py      Mock TextEmbeddingModel + GenerativeModel
│   ├── storage/
│   │   └── vector_store.py     FAISS IndexFlatIP — cosine similarity store
│   ├── retrieval/
│   │   ├── base_retriever.py   Abstract base class
│   │   ├── strategy_a.py       Raw vector search
│   │   └── strategy_b.py       Query expansion + vector search
│   └── pipeline/
│       └── rag_pipeline.py     Orchestrator (ingest / query / benchmark)
├── tests/
│   ├── conftest.py             Shared fixtures
│   ├── test_embeddings.py      Embedding model + Vertex AI mock tests
│   ├── test_storage.py         FAISS store tests (insert / search / persist)
│   ├── test_retrieval.py       Strategy A & B unit + integration tests
│   └── test_pipeline.py        End-to-end pipeline + benchmark structure tests
├── benchmarks/
│   └── run_benchmark.py        Benchmark runner (JSON + Markdown output)
├── retrieval_benchmark.md      Pre-generated A-vs-B comparison report
├── main.py                     Interactive demo entry point
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Clone and enter the project
cd rag-retrieval-engine

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the benchmark (builds index, runs both strategies, writes .md report)
python -m benchmarks.run_benchmark

# 4. Run tests
pytest tests/ -v --tb=short

# 5. Interactive demo
python main.py
```

---

## Vertex AI Mock

The `vertex_mock` module provides drop-in replacements for the real GCP SDK:

```python
# Real Vertex AI SDK
from vertexai.language_models import TextEmbeddingModel
from vertexai.generative_models import GenerativeModel

# This project's mocks — identical API, no GCP credentials required
from src.embeddings.vertex_mock import TextEmbeddingModel, GenerativeModel

# Usage is identical in both cases
embed_model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
embeddings  = embed_model.get_embeddings(["some text"])
vector      = embeddings[0].values   # list[float], len=384

gen_model = GenerativeModel("gemini-1.5-pro")
response  = gen_model.generate_content('Query: "peak load handling"')
expanded  = response.text
```

---

## Similarity Metric: Cosine vs Euclidean

### Why Cosine Similarity?

Sentence embedding models encode semantic meaning in the **direction** of
a vector, not its magnitude.  Two sentences with the same meaning but
different lengths will have embeddings pointing in similar directions,
but with different L2 norms.

| Criterion | Cosine ✓ | Euclidean ✗ |
| --- | --- | --- |
| Scale invariance | Ignores magnitude; direction only | Penalises texts with different norms |
| High-dimensional stability | Stable at 384 dims | Distances concentrate — signal degrades |
| Semantic alignment | Meaning = direction | Meaning conflated with vector magnitude |
| Industry standard | gecko, OpenAI, Cohere all recommend cosine | Rarely used for semantic text retrieval |

### Implementation Detail

```python
# FAISS IndexFlatIP on L2-normalised vectors
# ⟹  inner_product(a, b) == cosine_similarity(a, b)   (when ‖a‖=‖b‖=1)
self._index = faiss.IndexFlatIP(dimension)

# Vectors are normalised before insertion
norms = np.linalg.norm(vectors, axis=1, keepdims=True)
vectors = vectors / norms           # now unit vectors

# Query time: same normalisation, then search
self._index.search(query.reshape(1, -1), top_k)
```

Using inner product on unit vectors is **~2× faster** than explicitly
computing cosine at query time while producing identical results.

---

## Production Migration: Vertex AI Vector Search (Matching Engine)

### Component Mapping

| Local (this repo) | Production (GCP) |
| --- | --- |
| `LocalEmbeddingModel` | `TextEmbeddingModel.from_pretrained('textembedding-gecko@003')` |
| `FAISSVectorStore` (in-memory) | `MatchingEngineIndex` + `MatchingEngineIndexEndpoint` |
| `MockGenerativeModel` | `GenerativeModel('gemini-1.5-pro')` |
| In-memory corpus list | Cloud Storage bucket (JSONL) |
| Local Python process | Cloud Run / GKE via VPC private endpoint |

### Step-by-Step Migration

```python
import vertexai
from vertexai.language_models import TextEmbeddingModel
from vertexai.generative_models import GenerativeModel
from google.cloud import aiplatform

vertexai.init(project="my-project", location="us-central1")

# --- 1. Swap the embedding model ---
embed_model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
# gecko@003 outputs 768-dim vectors (update dimension=768 everywhere)

# --- 2. Create a Matching Engine index (one-time) ---
index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name="rag-prod-index",
    dimensions=768,
    approximate_neighbors_count=150,
    distance_measure_type="DOT_PRODUCT_DISTANCE",   # cosine on normalised vecs
    leaf_node_embedding_count=500,
    leaf_nodes_to_search_percent=7,
)

# --- 3. Deploy an endpoint ---
endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
    display_name="rag-prod-endpoint",
    public_endpoint_enabled=False,   # keep on VPC for security
    network="projects/MY_PROJECT_NUMBER/global/networks/default",
)
endpoint.deploy_index(index=index, deployed_index_id="rag_v1")

# --- 4. Upsert corpus embeddings ---
from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import (
    Namespace,
)
datapoints = [
    aiplatform.MatchingEngineIndex.Datapoint(
        datapoint_id=doc["id"],
        feature_vector=embed_model.get_embeddings([doc["text"]])[0].values,
    )
    for doc in corpus
]
index.upsert_datapoints(datapoints=datapoints)

# --- 5. Query at runtime ---
query_vec = embed_model.get_embeddings([user_query])[0].values
neighbours = endpoint.find_neighbors(
    deployed_index_id="rag_v1",
    queries=[query_vec],
    num_neighbors=3,
)

# --- 6. Query expansion (Strategy B) — no changes to the prompt template ---
gen_model = GenerativeModel("gemini-1.5-pro")
response  = gen_model.generate_content(EXPANSION_PROMPT.format(query=user_query))
expanded  = response.text
```

### Key Production Considerations

- **VPC peering** for the index endpoint — keeps all vector traffic on private Google network.
- **Corpus updates**: store documents in a GCS bucket; trigger re-indexing via a Cloud Run Job on each update using Eventarc.
- **Dimension change**: gecko@003 → 768 dims.  Update `FAISSVectorStore(dimension=768)` locally and `dimensions=768` in the Matching Engine index.
- **Authentication**: use Workload Identity on GKE pods; no long-lived keys in the deployment.
- **Monitoring**: instrument embed latency and retrieval latency as custom Cloud Monitoring metrics; set SLOs on p99 embed time.

---

## Running Tests

```bash
# All tests with coverage
pytest tests/ -v --cov=src --cov-report=term-missing

# Single module
pytest tests/test_retrieval.py -v

# Only fast unit tests (skip session-scoped model loading)
pytest tests/ -v -m "not slow"
```

---

## Benchmark Output

`python -m benchmarks.run_benchmark` produces:

1. **JSON** to stdout — machine-readable comparison for each query.
2. **`retrieval_benchmark.md`** — human-readable Markdown table showing
   Strategy A vs B rankings, cosine scores, and expanded queries.

---

## Design Decisions

| Decision | Rationale |
| --- | --- |
| `all-MiniLM-L6-v2` (384-dim) | Best quality-per-second on CPU; closest open-source analogue to gecko. |
| `faiss.IndexFlatIP` | Exact (no approximation) cosine search; sufficient at < 10 k vectors. |
| Deterministic mock expansion | Makes benchmark results reproducible; no LLM API cost or nondeterminism. |
| Session-scoped model fixture | Avoids reloading the ~80 MB model for each test; full test suite runs in < 60 s. |
| `SearchResult.to_dict()` | Keeps serialisation logic inside the domain object, not in the pipeline. |
