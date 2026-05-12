from __future__ import annotations

import json
import tempfile

import pytest

from src.pipeline.rag_pipeline import RAGPipeline
from src.storage.vector_store import FAISSVectorStore


BENCHMARK_QUERIES = [
    "How does the system handle peak load?",
    "What are the consistency guarantees in distributed storage?",
    "How is authentication managed across microservices?",
]


class TestIngest:
    def test_vector_store_size_after_ingest(self, pipeline_small, small_corpus):
        assert pipeline_small.vector_store.size == len(small_corpus)

    def test_full_corpus_ingest_size(self, pipeline_full, full_corpus):
        assert pipeline_full.vector_store.size == len(full_corpus)

    def test_ingest_empty_corpus_raises(self, embedding_model):
        with pytest.raises(ValueError):
            RAGPipeline(embedding_model=embedding_model).ingest([])

    def test_ingest_populates_internal_corpus(self, pipeline_small, small_corpus):
        assert len(pipeline_small._corpus) == len(small_corpus)

    def test_repr_reflects_corpus_size(self, pipeline_small, small_corpus):
        assert str(len(small_corpus)) in repr(pipeline_small)


class TestQueryStrategyA:
    def test_returns_non_empty_list(self, pipeline_small):
        assert len(pipeline_small.query_strategy_a("cloud", top_k=2)) > 0

    def test_default_top_k_is_three(self, pipeline_full):
        assert len(pipeline_full.query_strategy_a("load balancer")) == 3

    def test_scores_descending(self, pipeline_full):
        scores = [r.score for r in pipeline_full.query_strategy_a("autoscaling GKE nodes", top_k=5)]
        assert scores == sorted(scores, reverse=True)


class TestQueryStrategyB:
    def test_returns_tuple(self, pipeline_small):
        out = pipeline_small.query_strategy_b("cloud", top_k=1)
        assert isinstance(out, tuple) and len(out) == 2

    def test_expanded_query_non_empty(self, pipeline_small):
        _, expanded = pipeline_small.query_strategy_b("authentication", top_k=1)
        assert isinstance(expanded, str) and len(expanded) > 0

    def test_results_non_empty(self, pipeline_small):
        results, _ = pipeline_small.query_strategy_b("IAM workload identity", top_k=2)
        assert len(results) > 0


class TestBenchmarkReport:
    @pytest.fixture(scope="class")
    def report(self, pipeline_full):
        return pipeline_full.benchmark(BENCHMARK_QUERIES, top_k=3)

    def test_report_has_top_level_keys(self, report):
        for key in ("benchmark_id", "timestamp", "embedding_model", "similarity_metric", "corpus_size", "top_k", "queries"):
            assert key in report

    def test_report_query_count(self, report):
        assert len(report["queries"]) == len(BENCHMARK_QUERIES)

    def test_each_query_entry_has_required_keys(self, report):
        for entry in report["queries"]:
            for key in ("query_id", "original_query", "strategy_a", "strategy_b"):
                assert key in entry

    def test_strategy_a_has_results(self, report):
        for entry in report["queries"]:
            assert len(entry["strategy_a"]["results"]) == 3

    def test_strategy_b_has_results_and_expanded_query(self, report):
        for entry in report["queries"]:
            assert len(entry["strategy_b"]["results"]) == 3
            assert len(entry["strategy_b"]["expanded_query"]) > 0

    def test_result_entries_have_required_keys(self, report):
        for entry in report["queries"]:
            for s in ("strategy_a", "strategy_b"):
                for result in entry[s]["results"]:
                    for key in ("rank", "chunk_id", "score", "snippet"):
                        assert key in result

    def test_scores_are_floats_in_valid_range(self, report):
        for entry in report["queries"]:
            for s in ("strategy_a", "strategy_b"):
                for result in entry[s]["results"]:
                    assert isinstance(result["score"], float)
                    assert -1.0 <= result["score"] <= 1.0 + 1e-5

    def test_ranks_are_sequential(self, report):
        for entry in report["queries"]:
            for s in ("strategy_a", "strategy_b"):
                ranks = [r["rank"] for r in entry[s]["results"]]
                assert ranks == list(range(1, len(ranks) + 1))

    def test_report_is_json_serialisable(self, report):
        assert json.loads(json.dumps(report))["corpus_size"] == 10

    def test_benchmark_id_is_unique(self, pipeline_full):
        r1 = pipeline_full.benchmark(BENCHMARK_QUERIES[:1])
        r2 = pipeline_full.benchmark(BENCHMARK_QUERIES[:1])
        assert r1["benchmark_id"] != r2["benchmark_id"]

    def test_similarity_metric_mentions_cosine(self, report):
        assert "cosine" in report["similarity_metric"].lower()


class TestPipelinePersistence:
    def test_save_and_reload_produces_same_results(self, pipeline_full, embedding_model):
        query = "How does the system handle peak load?"
        original = pipeline_full.query_strategy_a(query, top_k=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline_full.save_index(tmpdir)
            fresh = RAGPipeline(embedding_model=embedding_model)
            fresh.load_index(tmpdir)
        reloaded = fresh.query_strategy_a(query, top_k=3)
        for a, b in zip(original, reloaded):
            assert a.chunk_id == b.chunk_id
