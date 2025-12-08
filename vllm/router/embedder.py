from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class BaseEmbedder(ABC):
    """Abstract embedder interface."""

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        ...


class DummyEmbedder(BaseEmbedder):
    """
    Minimal placeholder embedder.
    Replace with a HF-based embedder (e.g., sentence-transformers) later.
    """

    def embed(self, text: str) -> List[float]:
        # Simple hash-based embedding for smoke tests
        return [float((hash(text) % 1000) / 1000.0)]

