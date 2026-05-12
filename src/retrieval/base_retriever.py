from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from src.storage.vector_store import SearchResult


class BaseRetriever(ABC):

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> List[SearchResult]:
        ...

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        ...
