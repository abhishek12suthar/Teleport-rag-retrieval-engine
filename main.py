"""
RAG Retrieval Engine — interactive demo entry point.

Runs a quick interactive session against the full corpus and then
executes the A-vs-B benchmark, writing retrieval_benchmark.md.

Usage
-----
    python main.py
"""

from __future__ import annotations

import json

from data.corpus import CORPUS
from benchmarks.run_benchmark import run as run_benchmark


def main() -> None:
    print("=" * 70)
    print("  Context-Aware Retrieval Engine — Senior Gen AI Assessment")
    print("=" * 70)
    print()

    # Run the benchmark (ingests corpus, runs both strategies, writes .md)
    report = run_benchmark(save=True)

    print()
    print("=" * 70)
    print("  Quick Demo — Interactive Queries")
    print("=" * 70)
    print()

    demo_queries = [
        "How does the system handle peak load?",
        "Explain consistency guarantees in distributed databases.",
        "How are microservices authenticated on GCP?",
        "What observability tools are available on Google Cloud?",
    ]

    from src.embeddings.local_model import LocalEmbeddingModel
    from src.pipeline.rag_pipeline import RAGPipeline
    from src.storage.vector_store import FAISSVectorStore

    model = LocalEmbeddingModel()
    store = FAISSVectorStore(dimension=model.dimension)
    pipeline = RAGPipeline(embedding_model=model, vector_store=store)
    pipeline.ingest(CORPUS)

    for q in demo_queries:
        print(f"Query: {q!r}")
        results_a = pipeline.query_strategy_a(q, top_k=1)
        results_b, expanded = pipeline.query_strategy_b(q, top_k=1)

        print(f"  [A] {results_a[0].chunk_id}  score={results_a[0].score:.4f}")
        print(f"      {results_a[0].text[:100]}…")
        print(f"  [B] {results_b[0].chunk_id}  score={results_b[0].score:.4f}")
        print(f"      Expanded: {expanded[:80]}…")
        print()

    print("[+] Done.  See retrieval_benchmark.md for the full comparison report.")


if __name__ == "__main__":
    main()
