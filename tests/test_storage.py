from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.storage.vector_store import FAISSVectorStore, SearchResult


def _make_store(n: int = 5, dim: int = 384):
    store = FAISSVectorStore(dimension=dim)
    chunk_ids = [f"chunk_{i:03d}" for i in range(n)]
    texts = [f"Document number {i}" for i in range(n)]
    vecs = np.random.randn(n, dim).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    store.add_documents(chunk_ids, texts, vecs)
    return store, chunk_ids, texts, vecs


class TestFAISSVectorStoreConstruction:
    def test_empty_store_has_zero_size(self):
        assert FAISSVectorStore(dimension=384).size == 0

    def test_repr_contains_key_info(self):
        store = FAISSVectorStore(dimension=128)
        assert "128" in repr(store) and "0" in repr(store)

    def test_default_dimension_is_384(self):
        assert FAISSVectorStore().dimension == 384


class TestAddDocuments:
    def test_size_increases_after_insertion(self, empty_store, embedding_model, small_corpus):
        texts = [doc["text"] for doc in small_corpus]
        ids = [doc["id"] for doc in small_corpus]
        empty_store.add_documents(ids, texts, embedding_model.encode(texts, normalize=True))
        assert empty_store.size == len(small_corpus)

    def test_wrong_embedding_shape_raises(self, empty_store):
        with pytest.raises(ValueError):
            empty_store.add_documents(["a", "b"], ["x", "y"], np.random.randn(2, 128).astype(np.float32))

    def test_mismatched_lengths_raises(self, empty_store):
        with pytest.raises(ValueError):
            empty_store.add_documents(["a", "b"], ["x", "y"], np.random.randn(3, 384).astype(np.float32))

    def test_metadata_stored_correctly(self, empty_store, embedding_model):
        emb = embedding_model.encode(["test doc"], normalize=True)
        empty_store.add_documents(["id_0"], ["test doc"], emb, metadata=[{"source": "unit-test"}])
        assert empty_store.search(emb[0], top_k=1)[0].metadata["source"] == "unit-test"

    def test_no_metadata_defaults_to_empty_dict(self, empty_store, embedding_model):
        emb = embedding_model.encode(["no meta"], normalize=True)
        empty_store.add_documents(["id_nm"], ["no meta"], emb)
        assert empty_store.search(emb[0], top_k=1)[0].metadata == {}


class TestSearch:
    def test_returns_correct_count(self, populated_store, embedding_model):
        q = embedding_model.encode(["cloud"], normalize=True)[0]
        assert len(populated_store.search(q, top_k=2)) == 2

    def test_results_are_search_result_instances(self, populated_store, embedding_model):
        q = embedding_model.encode(["any query"], normalize=True)[0]
        assert isinstance(populated_store.search(q, top_k=1)[0], SearchResult)

    def test_results_have_descending_scores(self, populated_store, embedding_model):
        q = embedding_model.encode(["GCP load balancer"], normalize=True)[0]
        scores = [r.score for r in populated_store.search(q, top_k=3)]
        assert scores == sorted(scores, reverse=True)

    def test_rank_starts_at_one(self, populated_store, embedding_model):
        q = embedding_model.encode(["cloud"], normalize=True)[0]
        results = populated_store.search(q, top_k=3)
        assert results[0].rank == 1
        assert results[-1].rank == len(results)

    def test_cosine_scores_in_valid_range(self, populated_store, embedding_model):
        q = embedding_model.encode(["random text"], normalize=True)[0]
        for r in populated_store.search(q, top_k=3):
            assert -1.0 <= r.score <= 1.0 + 1e-5

    def test_top_k_clamped_to_corpus_size(self, populated_store, embedding_model):
        q = embedding_model.encode(["test"], normalize=True)[0]
        assert len(populated_store.search(q, top_k=999)) <= populated_store.size

    def test_empty_store_returns_empty_list(self, random_unit_vector):
        assert FAISSVectorStore(dimension=384).search(random_unit_vector, top_k=3) == []

    def test_exact_match_has_score_near_one(self, embedding_model):
        store = FAISSVectorStore(dimension=384)
        emb = embedding_model.encode(["exact match test"], normalize=True)
        store.add_documents(["exact"], ["exact match test"], emb)
        assert abs(store.search(emb[0], top_k=1)[0].score - 1.0) < 1e-4

    def test_chunk_id_matches_stored_id(self, empty_store, embedding_model):
        emb = embedding_model.encode(["identifiable doc"], normalize=True)
        empty_store.add_documents(["my_unique_id"], ["identifiable doc"], emb)
        assert empty_store.search(emb[0], top_k=1)[0].chunk_id == "my_unique_id"


class TestPersistence:
    def test_save_and_load_roundtrip(self, populated_store, embedding_model):
        q = embedding_model.encode(["cloud autoscaling"], normalize=True)[0]
        original = populated_store.search(q, top_k=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            populated_store.save(tmpdir)
            loaded = FAISSVectorStore.load(tmpdir)
        reloaded = loaded.search(q, top_k=3)
        for a, b in zip(original, reloaded):
            assert a.chunk_id == b.chunk_id
            assert abs(a.score - b.score) < 1e-5

    def test_save_creates_expected_files(self, populated_store):
        with tempfile.TemporaryDirectory() as tmpdir:
            populated_store.save(tmpdir)
            assert (Path(tmpdir) / "index.faiss").exists()
            assert (Path(tmpdir) / "metadata.json").exists()

    def test_loaded_store_preserves_dimension(self, populated_store):
        with tempfile.TemporaryDirectory() as tmpdir:
            populated_store.save(tmpdir)
            loaded = FAISSVectorStore.load(tmpdir)
        assert loaded.dimension == populated_store.dimension

    def test_loaded_store_preserves_size(self, populated_store):
        with tempfile.TemporaryDirectory() as tmpdir:
            populated_store.save(tmpdir)
            loaded = FAISSVectorStore.load(tmpdir)
        assert loaded.size == populated_store.size

    def test_metadata_json_is_valid(self, populated_store):
        with tempfile.TemporaryDirectory() as tmpdir:
            populated_store.save(tmpdir)
            meta = json.load(open(Path(tmpdir) / "metadata.json"))
        assert "chunk_ids" in meta and "texts" in meta and "dimension" in meta


class TestSearchResult:
    def test_to_dict_has_required_keys(self):
        d = SearchResult(chunk_id="c1", text="some text", score=0.9, rank=1).to_dict()
        for key in ("rank", "chunk_id", "score", "snippet"):
            assert key in d

    def test_snippet_truncates_long_text(self):
        d = SearchResult(chunk_id="c2", text="x" * 500, score=0.5, rank=1).to_dict()
        assert len(d["snippet"]) <= 203

    def test_snippet_preserves_short_text(self):
        assert SearchResult(chunk_id="c3", text="Short.", score=0.8, rank=1).to_dict()["snippet"] == "Short."
