from __future__ import annotations

from typing import Dict, Tuple


class InMemoryEmbeddingCache:
    """Tiny LRU-ish cache for embeddings to reduce recompute during tests."""

    def __init__(self, max_size: int = 1024):
        self.max_size = max_size
        self._data: Dict[str, Tuple[int, object]] = {}
        self._clock = 0

    def get(self, key: str):
        if key not in self._data:
            return None
        self._clock += 1
        value = self._data[key][1]
        self._data[key] = (self._clock, value)
        return value

    def put(self, key: str, value):
        self._clock += 1
        self._data[key] = (self._clock, value)
        if len(self._data) > self.max_size:
            # Evict the least recently used entry
            lru_key = min(self._data.items(), key=lambda kv: kv[1][0])[0]
            self._data.pop(lru_key, None)

