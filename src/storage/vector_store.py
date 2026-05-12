from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np


@dataclass
class SearchResult:
    chunk_id: str
    text: str
    score: float
    rank: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 6),
            "snippet": self.text[:200] + ("..." if len(self.text) > 200 else ""),
            "metadata": self.metadata,
        }


class FAISSVectorStore:
    """
    Cosine similarity search using FAISS IndexFlatIP.

    Vectors must be L2-normalised before insertion — inner product on unit
    vectors equals cosine similarity, so no extra work needed at query time.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._chunk_ids: List[str] = []
        self._texts: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def add_documents(
        self,
        chunk_ids: List[str],
        texts: List[str],
        embeddings: np.ndarray,
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        n = len(chunk_ids)
        if len(texts) != n:
            raise ValueError(f"chunk_ids ({n}) and texts ({len(texts)}) length mismatch.")
        if embeddings.ndim != 2 or embeddings.shape != (n, self.dimension):
            raise ValueError(
                f"Expected embeddings shape ({n}, {self.dimension}), got {embeddings.shape}."
            )
        self._index.add(embeddings.astype(np.float32))
        self._chunk_ids.extend(chunk_ids)
        self._texts.extend(texts)
        self._metadata.extend(metadata if metadata is not None else [{} for _ in range(n)])

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[SearchResult]:
        if self._index.ntotal == 0:
            return []
        query = query_embedding.reshape(1, -1).astype(np.float32)
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query, k)
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:
                continue
            results.append(SearchResult(
                chunk_id=self._chunk_ids[idx],
                text=self._texts[idx],
                score=float(score),
                rank=rank,
                metadata=self._metadata[idx],
            ))
        return results

    def save(self, directory: str) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({
                "dimension": self.dimension,
                "chunk_ids": self._chunk_ids,
                "texts": self._texts,
                "metadata": self._metadata,
            }, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, directory: str) -> "FAISSVectorStore":
        path = Path(directory)
        with open(path / "metadata.json", encoding="utf-8") as f:
            meta = json.load(f)
        store = cls(dimension=meta["dimension"])
        store._index = faiss.read_index(str(path / "index.faiss"))
        store._chunk_ids = meta["chunk_ids"]
        store._texts = meta["texts"]
        store._metadata = meta["metadata"]
        return store

    @property
    def size(self) -> int:
        return self._index.ntotal

    def __repr__(self) -> str:
        return f"FAISSVectorStore(dimension={self.dimension}, size={self.size})"
