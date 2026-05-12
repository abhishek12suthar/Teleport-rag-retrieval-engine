from __future__ import annotations

from typing import List

from src.embeddings.local_model import LocalEmbeddingModel
from src.retrieval.base_retriever import BaseRetriever
from src.storage.vector_store import FAISSVectorStore, SearchResult


class StrategyARetriever(BaseRetriever):
    """Raw vector search — embed the query as-is and find nearest chunks."""

    def __init__(self, embedding_model: LocalEmbeddingModel, vector_store: FAISSVectorStore) -> None:
        self._embedding_model = embedding_model
        self._vector_store = vector_store

    @property
    def strategy_name(self) -> str:
        return "Strategy A – Raw Vector Search"

    def retrieve(self, query: str, top_k: int = 3) -> List[SearchResult]:
        embedding = self._embedding_model.encode([query], normalize=True)[0]
        return self._vector_store.search(embedding, top_k=top_k)
