from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class LocalEmbeddingModel:
    # all-MiniLM-L6-v2 is fast on CPU and close enough to gecko quality-wise
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: List[str], *, normalize: bool = True) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=32,
        )
        if normalize:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            vectors = vectors / norms
        return vectors.astype(np.float32)

    @property
    def dimension(self) -> int:
        return self.EMBEDDING_DIM
