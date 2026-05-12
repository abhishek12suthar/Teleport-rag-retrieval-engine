from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.embeddings.local_model import LocalEmbeddingModel
from src.retrieval.strategy_a import StrategyARetriever
from src.retrieval.strategy_b import StrategyBRetriever
from src.storage.vector_store import FAISSVectorStore, SearchResult


class RAGPipeline:
    """
    Central orchestrator — handles ingestion, querying, and benchmarking.
    """

    def __init__(
        self,
        embedding_model: Optional[LocalEmbeddingModel] = None,
        vector_store: Optional[FAISSVectorStore] = None,
    ) -> None:
        self.embedding_model = embedding_model or LocalEmbeddingModel()
        self.vector_store = vector_store or FAISSVectorStore(dimension=self.embedding_model.dimension)
        self.retriever_a = StrategyARetriever(self.embedding_model, self.vector_store)
        self.retriever_b = StrategyBRetriever(self.embedding_model, self.vector_store)
        self._corpus: List[Dict[str, Any]] = []

    def ingest(self, corpus: List[Dict[str, Any]]) -> None:
        if not corpus:
            raise ValueError("Corpus must contain at least one document.")
        self._corpus = corpus
        texts = [doc["text"] for doc in corpus]
        chunk_ids = [doc["id"] for doc in corpus]
        metadata = [{"title": doc.get("title", ""), "id": doc["id"]} for doc in corpus]
        embeddings = self.embedding_model.encode(texts, normalize=True)
        self.vector_store.add_documents(chunk_ids, texts, embeddings, metadata)

    def query_strategy_a(self, query: str, top_k: int = 3) -> List[SearchResult]:
        return self.retriever_a.retrieve(query, top_k=top_k)

    def query_strategy_b(self, query: str, top_k: int = 3) -> tuple[List[SearchResult], str]:
        return self.retriever_b.retrieve_with_expansion(query, top_k=top_k)

    def benchmark(self, queries: List[str], top_k: int = 3) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "benchmark_id": f"rag-bench-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "embedding_model": self.embedding_model.model_name,
            "similarity_metric": "cosine (IndexFlatIP on L2-normalised vectors)",
            "corpus_size": self.vector_store.size,
            "top_k": top_k,
            "queries": [],
        }

        for idx, query in enumerate(queries, start=1):
            results_a = self.query_strategy_a(query, top_k=top_k)
            results_b, expanded_query = self.query_strategy_b(query, top_k=top_k)

            report["queries"].append({
                "query_id": idx,
                "original_query": query,
                "strategy_a": {
                    "method": self.retriever_a.strategy_name,
                    "results": [r.to_dict() for r in results_a],
                },
                "strategy_b": {
                    "method": self.retriever_b.strategy_name,
                    "expanded_query": expanded_query,
                    "results": [r.to_dict() for r in results_b],
                },
            })

        return report

    def save_index(self, directory: str) -> None:
        self.vector_store.save(directory)

    def load_index(self, directory: str) -> None:
        loaded = FAISSVectorStore.load(directory)
        self.vector_store = loaded
        self.retriever_a._vector_store = loaded
        self.retriever_b._vector_store = loaded

    def __repr__(self) -> str:
        return f"RAGPipeline(model={self.embedding_model.model_name!r}, corpus_size={self.vector_store.size})"
