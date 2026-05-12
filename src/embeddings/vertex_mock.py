"""
Mocks for vertexai.language_models.TextEmbeddingModel and
vertexai.generative_models.GenerativeModel.

Same public API as the real GCP SDK — swap the import and it just works.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from src.embeddings.local_model import LocalEmbeddingModel


@dataclass
class TextEmbedding:
    values: List[float]
    statistics: Optional[dict] = field(default=None)


class TextEmbeddingModel:
    """Backed by sentence-transformers; no GCP credentials needed."""

    _instance: Optional[LocalEmbeddingModel] = None

    def __init__(self, model_id: str = "textembedding-gecko@003") -> None:
        self.model_id = model_id
        if TextEmbeddingModel._instance is None:
            TextEmbeddingModel._instance = LocalEmbeddingModel()

    @classmethod
    def from_pretrained(cls, model_name: str) -> "TextEmbeddingModel":
        return cls(model_id=model_name)

    def get_embeddings(self, texts: List[str]) -> List[TextEmbedding]:
        vectors = self._instance.encode(texts, normalize=True)
        return [TextEmbedding(values=v.tolist()) for v in vectors]


@dataclass
class GenerationResponse:
    text: str


class GenerativeModel:
    """
    Simulates Gemini query expansion with a keyword-to-expansion map.
    Keeps results deterministic so the benchmark is reproducible.
    """

    _EXPANSIONS = {
        "peak load": (
            "horizontal scaling autoscaling load balancing traffic spike burst capacity "
            "Cloud Load Balancer managed instance groups Pub/Sub buffering cooldown period"
        ),
        "load": (
            "load balancing autoscaling traffic distribution horizontal scaling "
            "Cloud Load Balancer GKE node autoscaler managed instance group"
        ),
        "scale": (
            "horizontal scaling autoscaling GKE cluster autoscaler node pool "
            "resource allocation bin-packing Vertical Pod Autoscaler"
        ),
        "consistency": (
            "ACID transactions strong consistency eventual consistency CAP theorem "
            "Paxos consensus TrueTime replication lag distributed database strict serializability"
        ),
        "consistent": (
            "ACID strong consistency CAP theorem Paxos distributed transaction replication "
            "TrueTime externally consistent"
        ),
        "storage": (
            "distributed storage replication durability persistence Cloud Spanner Bigtable "
            "Firestore consistency guarantees LSM-tree SSTable"
        ),
        "authentication": (
            "IAM identity access management Workload Identity JWT OIDC Service Account "
            "mTLS zero trust microservices Kubernetes ServiceAccount RBAC"
        ),
        "auth": (
            "IAM authentication authorisation JWT OIDC Service Account Workload Identity "
            "Kubernetes RBAC least privilege"
        ),
        "microservice": (
            "service mesh mTLS Anthos Istio sidecar Envoy proxy API gateway "
            "distributed tracing IAM Workload Identity zero trust"
        ),
        "latency": (
            "caching CDN edge Cloud CDN response time p99 performance optimisation "
            "network latency Time-to-First-Byte"
        ),
        "monitor": (
            "Cloud Monitoring SLO error budget alerting distributed tracing Cloud Profiler "
            "observability metrics logs burn rate"
        ),
        "pipeline": (
            "Cloud Dataflow Apache Beam streaming batch processing Pub/Sub windowing "
            "watermarks dynamic work rebalancing real-time analytics"
        ),
        "network": (
            "VPC Cloud CDN TLS mTLS private backbone fibre PoP edge caching "
            "zero trust service mesh Envoy proxy"
        ),
        "kubernetes": (
            "GKE node autoscaler VPA HPA pod scheduling resource requests limits "
            "bin-packing affinity taint toleration"
        ),
        "database": (
            "Cloud Spanner Bigtable Firestore consistency ACID replication distributed "
            "SQL NoSQL TrueTime Paxos"
        ),
    }

    def __init__(self, model_name: str = "gemini-1.5-pro") -> None:
        self.model_name = model_name

    def generate_content(self, prompt: str) -> GenerationResponse:
        query = self._extract_query(prompt)
        return GenerationResponse(text=self._expand(query))

    def _extract_query(self, prompt: str) -> str:
        match = re.search(r'Query:\s*["\']?(.+?)["\']?\s*(?:\n|$)', prompt, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        lines = [l.strip() for l in prompt.splitlines() if l.strip()]
        return lines[-1] if lines else prompt

    def _expand(self, query: str) -> str:
        lower = query.lower()
        expansions = [
            exp for kw, exp in self._EXPANSIONS.items()
            if kw in lower
        ]
        # deduplicate while preserving order
        seen = set()
        unique = []
        for e in expansions:
            if e not in seen:
                seen.add(e)
                unique.append(e)

        if not unique:
            unique.append("distributed cloud system GCP infrastructure reliability performance")

        return " | ".join([query] + unique)
