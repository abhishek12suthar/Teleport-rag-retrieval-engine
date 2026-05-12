from __future__ import annotations

from typing import List, Tuple

from src.embeddings.local_model import LocalEmbeddingModel
from src.embeddings.vertex_mock import GenerativeModel
from src.retrieval.base_retriever import BaseRetriever
from src.storage.vector_store import FAISSVectorStore, SearchResult


_EXPANSION_PROMPT = """\
You are an expert search query optimiser for a GCP infrastructure knowledge base.
Rewrite the query below to maximise semantic retrieval coverage.
Include synonyms, related technical concepts, and GCP-specific terminology.
Return ONLY the expanded query string — no explanation, no bullet points.

Query: "{query}"
"""


class StrategyBRetriever(BaseRetriever):
    """
    AI-enhanced retrieval — expands the query with a generative model
    before embedding so the vector lands closer to relevant corpus chunks.
    """

    def __init__(
        self,
        embedding_model: LocalEmbeddingModel,
        vector_store: FAISSVectorStore,
        generative_model: GenerativeModel | None = None,
    ) -> None:
        self._embedding_model = embedding_model
        self._vector_store = vector_store
        self._generative_model = generative_model or GenerativeModel()
        self.last_expanded_query: str = ""

    @property
    def strategy_name(self) -> str:
        return "Strategy B – AI-Enhanced Retrieval (Query Expansion)"

    def retrieve(self, query: str, top_k: int = 3) -> List[SearchResult]:
        results, _ = self.retrieve_with_expansion(query, top_k=top_k)
        return results

    def retrieve_with_expansion(self, query: str, top_k: int = 3) -> Tuple[List[SearchResult], str]:
        expanded = self._expand(query)
        self.last_expanded_query = expanded
        embedding = self._embedding_model.encode([expanded], normalize=True)[0]
        return self._vector_store.search(embedding, top_k=top_k), expanded

    def _expand(self, query: str) -> str:
        prompt = _EXPANSION_PROMPT.format(query=query)
        return self._generative_model.generate_content(prompt).text
