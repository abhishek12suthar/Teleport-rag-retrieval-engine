"""
Shared pytest fixtures for the RAG retrieval engine test suite.

Fixtures are scoped carefully:
  - ``session``-scoped fixtures (model loading, full pipeline) are created
    once to avoid reloading the ~80 MB sentence-transformers model.
  - ``function``-scoped fixtures (stores, pipelines with mutable state)
    are recreated for each test to guarantee isolation.
"""

from __future__ import annotations

import numpy as np
import pytest

from data.corpus import CORPUS
from src.embeddings.local_model import LocalEmbeddingModel
from src.embeddings.vertex_mock import GenerativeModel, TextEmbeddingModel
from src.pipeline.rag_pipeline import RAGPipeline
from src.storage.vector_store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Model fixtures  (session-scoped — expensive to load)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def embedding_model() -> LocalEmbeddingModel:
    """Real sentence-transformers model; loaded once per test session."""
    return LocalEmbeddingModel()


@pytest.fixture(scope="session")
def vertex_embedding_model() -> TextEmbeddingModel:
    return TextEmbeddingModel.from_pretrained("textembedding-gecko@003")


@pytest.fixture(scope="session")
def generative_model() -> GenerativeModel:
    return GenerativeModel("gemini-1.5-pro")


# ---------------------------------------------------------------------------
# Corpus fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def full_corpus():
    return CORPUS


@pytest.fixture
def small_corpus():
    """Three-document subset for fast unit tests."""
    return CORPUS[:3]


@pytest.fixture
def sample_texts(small_corpus):
    return [doc["text"] for doc in small_corpus]


@pytest.fixture
def sample_chunk_ids(small_corpus):
    return [doc["id"] for doc in small_corpus]


# ---------------------------------------------------------------------------
# Vector store fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def empty_store() -> FAISSVectorStore:
    return FAISSVectorStore(dimension=384)


@pytest.fixture
def populated_store(embedding_model, small_corpus) -> FAISSVectorStore:
    """Store pre-loaded with the first three corpus chunks."""
    store = FAISSVectorStore(dimension=384)
    texts = [doc["text"] for doc in small_corpus]
    chunk_ids = [doc["id"] for doc in small_corpus]
    metadata = [{"title": doc["title"]} for doc in small_corpus]
    embeddings = embedding_model.encode(texts, normalize=True)
    store.add_documents(chunk_ids, texts, embeddings, metadata)
    return store


# ---------------------------------------------------------------------------
# Pipeline fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def pipeline_small(embedding_model, small_corpus) -> RAGPipeline:
    """Pipeline ingested with three corpus documents."""
    store = FAISSVectorStore(dimension=embedding_model.dimension)
    pipe = RAGPipeline(embedding_model=embedding_model, vector_store=store)
    pipe.ingest(small_corpus)
    return pipe


@pytest.fixture(scope="session")
def pipeline_full(embedding_model, full_corpus) -> RAGPipeline:
    """Full 10-document pipeline; session-scoped for benchmark tests."""
    store = FAISSVectorStore(dimension=embedding_model.dimension)
    pipe = RAGPipeline(embedding_model=embedding_model, vector_store=store)
    pipe.ingest(full_corpus)
    return pipe


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def random_unit_vector() -> np.ndarray:
    v = np.random.randn(384).astype(np.float32)
    return v / np.linalg.norm(v)
