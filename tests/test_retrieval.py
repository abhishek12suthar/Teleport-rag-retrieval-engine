from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.embeddings.vertex_mock import GenerationResponse, GenerativeModel
from src.retrieval.base_retriever import BaseRetriever
from src.retrieval.strategy_a import StrategyARetriever
from src.retrieval.strategy_b import StrategyBRetriever
from src.storage.vector_store import SearchResult


class TestStrategyARetriever:
    def test_strategy_name(self, pipeline_small):
        assert "Strategy A" in pipeline_small.retriever_a.strategy_name
        assert "Raw" in pipeline_small.retriever_a.strategy_name

    def test_retrieve_returns_list_of_search_results(self, pipeline_small):
        results = pipeline_small.retriever_a.retrieve("cloud infrastructure", top_k=2)
        assert isinstance(results, list)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_retrieve_respects_top_k(self, pipeline_small):
        for k in (1, 2, 3):
            assert len(pipeline_small.retriever_a.retrieve("load balancing", top_k=k)) == min(k, pipeline_small.vector_store.size)

    def test_results_ordered_by_score(self, pipeline_small):
        scores = [r.score for r in pipeline_small.retriever_a.retrieve("autoscaling GKE", top_k=3)]
        assert scores == sorted(scores, reverse=True)

    def test_rank_is_sequential(self, pipeline_small):
        results = pipeline_small.retriever_a.retrieve("consistency", top_k=3)
        assert [r.rank for r in results] == list(range(1, len(results) + 1))

    def test_peak_load_returns_relevant_chunk(self, pipeline_full):
        ids = {r.chunk_id for r in pipeline_full.retriever_a.retrieve("How does the system handle peak load?", top_k=3)}
        assert ids & {"chunk_001", "chunk_002"}, f"Expected load-related chunks in top-3, got {ids}"

    def test_authentication_returns_relevant_chunk(self, pipeline_full):
        ids = {r.chunk_id for r in pipeline_full.retriever_a.retrieve("How is authentication managed across microservices?", top_k=3)}
        assert ids & {"chunk_005", "chunk_006"}

    def test_consistency_returns_relevant_chunk(self, pipeline_full):
        ids = {r.chunk_id for r in pipeline_full.retriever_a.retrieve("What are the consistency guarantees in distributed storage?", top_k=3)}
        assert ids & {"chunk_003", "chunk_004"}

    def test_inherits_base_interface(self, pipeline_small):
        assert isinstance(pipeline_small.retriever_a, BaseRetriever)


class TestStrategyBRetriever:
    def test_strategy_name(self, pipeline_small):
        assert "Strategy B" in pipeline_small.retriever_b.strategy_name
        assert "Expansion" in pipeline_small.retriever_b.strategy_name

    def test_retrieve_returns_list_of_search_results(self, pipeline_small):
        results = pipeline_small.retriever_b.retrieve("cloud infrastructure", top_k=2)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_retrieve_with_expansion_returns_tuple(self, pipeline_small):
        results, expanded = pipeline_small.retriever_b.retrieve_with_expansion("cloud", top_k=1)
        assert isinstance(results, list)
        assert isinstance(expanded, str) and len(expanded) > 0

    def test_expanded_query_longer_than_original(self, pipeline_small):
        query = "How does the system handle peak load?"
        _, expanded = pipeline_small.retriever_b.retrieve_with_expansion(query, top_k=1)
        assert len(expanded) > len(query)

    def test_last_expanded_query_attribute_updated(self, pipeline_small):
        query = "authentication in microservices"
        pipeline_small.retriever_b.retrieve(query, top_k=1)
        assert len(pipeline_small.retriever_b.last_expanded_query) > len(query)

    def test_retrieve_respects_top_k(self, pipeline_small):
        for k in (1, 2, 3):
            assert len(pipeline_small.retriever_b.retrieve("load balancing", top_k=k)) == min(k, pipeline_small.vector_store.size)

    def test_results_ordered_by_score(self, pipeline_small):
        scores = [r.score for r in pipeline_small.retriever_b.retrieve("GCP networking", top_k=3)]
        assert scores == sorted(scores, reverse=True)

    def test_peak_load_returns_relevant_chunk(self, pipeline_full):
        results, _ = pipeline_full.retriever_b.retrieve_with_expansion("How does the system handle peak load?", top_k=3)
        assert {r.chunk_id for r in results} & {"chunk_001", "chunk_002"}

    def test_authentication_returns_relevant_chunk(self, pipeline_full):
        results, _ = pipeline_full.retriever_b.retrieve_with_expansion("How is authentication managed across microservices?", top_k=3)
        assert {r.chunk_id for r in results} & {"chunk_005", "chunk_006"}

    def test_consistency_returns_relevant_chunk(self, pipeline_full):
        results, _ = pipeline_full.retriever_b.retrieve_with_expansion("What are the consistency guarantees in distributed storage?", top_k=3)
        assert {r.chunk_id for r in results} & {"chunk_003", "chunk_004"}

    def test_generative_model_is_called(self, pipeline_small):
        mock = MagicMock(spec=GenerativeModel)
        mock.generate_content.return_value = GenerationResponse(text="expanded autoscaling load")
        pipeline_small.retriever_b._generative_model = mock
        pipeline_small.retriever_b.retrieve("peak load", top_k=1)
        mock.generate_content.assert_called_once()

    def test_expansion_prompt_contains_original_query(self, pipeline_small):
        query = "unique query string xyz123"
        captured = []
        real = GenerativeModel()
        orig = real.generate_content

        def capture(prompt):
            captured.append(prompt)
            return orig(prompt)

        real.generate_content = capture
        pipeline_small.retriever_b._generative_model = real
        pipeline_small.retriever_b.retrieve(query, top_k=1)
        assert captured and query in captured[0]

    def test_inherits_base_interface(self, pipeline_small):
        assert isinstance(pipeline_small.retriever_b, BaseRetriever)


class TestStrategyComparison:
    def test_both_strategies_return_same_count(self, pipeline_full):
        query = "How does the system handle peak load?"
        a = pipeline_full.query_strategy_a(query, top_k=3)
        b, _ = pipeline_full.query_strategy_b(query, top_k=3)
        assert len(a) == len(b) == 3

    def test_strategies_produce_different_rankings(self, pipeline_full):
        queries = [
            "How does the system handle peak load?",
            "What are the consistency guarantees in distributed storage?",
            "How is authentication managed across microservices?",
        ]
        any_diff = any(
            [r.chunk_id for r in pipeline_full.query_strategy_a(q, top_k=3)]
            != [r.chunk_id for r in pipeline_full.query_strategy_b(q, top_k=3)[0]]
            for q in queries
        )
        assert any_diff, "Expected at least one query to rank differently between A and B"
