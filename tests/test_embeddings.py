from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.embeddings.local_model import LocalEmbeddingModel
from src.embeddings.vertex_mock import (
    GenerationResponse,
    GenerativeModel,
    TextEmbedding,
    TextEmbeddingModel,
)


class TestLocalEmbeddingModel:
    def test_encode_single_text_shape(self, embedding_model):
        assert embedding_model.encode(["hello world"]).shape == (1, 384)

    def test_encode_batch_shape(self, embedding_model):
        assert embedding_model.encode(["a", "b", "c"]).shape == (3, 384)

    def test_normalized_embeddings_are_unit_vectors(self, embedding_model):
        result = embedding_model.encode(["any sentence"], normalize=True)
        assert abs(np.linalg.norm(result[0]) - 1.0) < 1e-5

    def test_unnormalized_path_runs_without_error(self, embedding_model):
        result = embedding_model.encode(["any sentence"], normalize=False)
        assert result.shape == (1, 384)
        assert result.dtype == np.float32

    def test_output_dtype_is_float32(self, embedding_model):
        assert embedding_model.encode(["test"]).dtype == np.float32

    def test_cosine_similarity_in_valid_range(self, embedding_model):
        a = embedding_model.encode(["cloud infrastructure"], normalize=True)
        b = embedding_model.encode(["cloud computing platform"], normalize=True)
        sim = float(np.dot(a[0], b[0]))
        assert -1.0 <= sim <= 1.0

    def test_semantically_similar_texts_score_higher(self, embedding_model):
        a = embedding_model.encode(["load balancing at peak traffic"], normalize=True)
        b = embedding_model.encode(["handling traffic spikes with autoscaling"], normalize=True)
        c = embedding_model.encode(["quantum chromodynamics equations"], normalize=True)
        assert float(np.dot(a[0], b[0])) > float(np.dot(a[0], c[0]))

    def test_dimension_property(self, embedding_model):
        assert embedding_model.dimension == 384

    def test_empty_text_does_not_raise(self, embedding_model):
        assert embedding_model.encode([""]).shape == (1, 384)

    def test_model_name_attribute(self, embedding_model):
        assert embedding_model.model_name == LocalEmbeddingModel.DEFAULT_MODEL


class TestMockTextEmbeddingModel:
    def test_from_pretrained_returns_instance(self):
        model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        assert isinstance(model, TextEmbeddingModel)

    def test_from_pretrained_stores_model_id(self):
        model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        assert model.model_id == "textembedding-gecko@003"

    def test_get_embeddings_returns_correct_count(self, vertex_embedding_model):
        assert len(vertex_embedding_model.get_embeddings(["a", "b"])) == 2

    def test_get_embeddings_returns_text_embedding_objects(self, vertex_embedding_model):
        assert isinstance(vertex_embedding_model.get_embeddings(["hello"])[0], TextEmbedding)

    def test_embedding_values_is_list_of_floats(self, vertex_embedding_model):
        result = vertex_embedding_model.get_embeddings(["hello"])[0]
        assert isinstance(result.values, list)
        assert all(isinstance(v, float) for v in result.values[:5])

    def test_embedding_dimension_is_384(self, vertex_embedding_model):
        assert len(vertex_embedding_model.get_embeddings(["hello"])[0].values) == 384

    def test_embeddings_are_unit_normalised(self, vertex_embedding_model):
        result = vertex_embedding_model.get_embeddings(["check"])[0]
        assert abs(np.linalg.norm(result.values) - 1.0) < 1e-5

    def test_batch_consistency_with_local_model(self, embedding_model, vertex_embedding_model):
        texts = ["cloud storage", "load balancer"]
        local = embedding_model.encode(texts, normalize=True)
        vertex = vertex_embedding_model.get_embeddings(texts)
        for i in range(len(texts)):
            assert abs(float(np.dot(local[i], vertex[i].values)) - 1.0) < 1e-4


class TestMockGenerativeModel:
    def test_generate_content_returns_generation_response(self, generative_model):
        resp = generative_model.generate_content('Query: "peak load handling"')
        assert isinstance(resp, GenerationResponse)

    def test_response_text_is_non_empty_string(self, generative_model):
        resp = generative_model.generate_content('Query: "anything"')
        assert isinstance(resp.text, str) and len(resp.text) > 0

    def test_expansion_enriches_peak_load_query(self, generative_model):
        resp = generative_model.generate_content('Query: "How does the system handle peak load?"')
        assert len(resp.text) > len("How does the system handle peak load?")
        assert any(t in resp.text.lower() for t in ["scaling", "load", "autoscal", "traffic", "balancing"])

    def test_expansion_enriches_consistency_query(self, generative_model):
        resp = generative_model.generate_content(
            'Query: "What are the consistency guarantees in distributed storage?"'
        )
        assert any(t in resp.text.lower() for t in ["acid", "cap", "paxos", "replication", "consistency"])

    def test_expansion_enriches_authentication_query(self, generative_model):
        resp = generative_model.generate_content(
            'Query: "How is authentication managed across microservices?"'
        )
        assert any(t in resp.text.lower() for t in ["iam", "jwt", "identity", "workload", "mtls", "zero trust"])

    def test_original_query_preserved_in_expansion(self, generative_model):
        query = "How does the system handle peak load?"
        resp = generative_model.generate_content(f'Query: "{query}"')
        assert query in resp.text

    def test_unknown_query_gets_generic_expansion(self, generative_model):
        resp = generative_model.generate_content('Query: "something completely unrelated"')
        assert "distributed" in resp.text.lower() or "cloud" in resp.text.lower()

    def test_extraction_from_multiline_prompt(self, generative_model):
        prompt = "You are a rewriter.\nExpand for search.\nQuery: \"handling traffic spikes\"\n"
        resp = generative_model.generate_content(prompt)
        assert "handling traffic spikes" in resp.text

    @patch("src.embeddings.vertex_mock.GenerativeModel.generate_content")
    def test_mock_is_patchable(self, mock_gc):
        mock_gc.return_value = GenerationResponse(text="mocked expansion")
        model = GenerativeModel()
        assert model.generate_content("any prompt").text == "mocked expansion"
