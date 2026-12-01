"""Semantic response cache.

Two questions get asked ten different ways; an exact-match cache only catches one of
them. This cache keys on the *meaning* of the question (dense vector similarity) and
returns the previous answer, citations included, when the similarity is above a
threshold and the retrieval configuration matches.

Safety: the cache key includes the index fingerprint, retrieval mode and top-k, and
answers that were refusals are never cached as hits for different questions.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .embed import cosine


@dataclass
class CacheEntry:
    key: str
    query: str
    vector: np.ndarray
    payload: dict
    created_at: float
    hits: int = 0

    @property
    def age_s(self) -> float:
        return time.time() - self.created_at


class SemanticCache:
    def __init__(self, *, threshold: float = 0.93, max_size: int = 512) -> None:
        self.threshold = threshold
        self.max_size = max_size
        self.entries: "OrderedDict[str, CacheEntry]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.saved_ms = 0.0
        self.saved_usd = 0.0

    def _key(self, vector: np.ndarray, scope: str) -> str:
        return f"{scope}:{round(float(vector.sum()), 4)}"

    def get(self, query: str, vector: np.ndarray, scope: str) -> tuple[dict | None, float]:
        best: tuple[float, CacheEntry] | None = None
        for entry in self.entries.values():
            if not entry.key.startswith(scope):
                continue
            sim = cosine(vector, entry.vector)
            if best is None or sim > best[0]:
                best = (sim, entry)
        if best and best[0] >= self.threshold:
            entry = best[1]
            entry.hits += 1
            self.hits += 1
            self.entries.move_to_end(entry.key)
            self.saved_ms += float(entry.payload.get("latency_ms", 0.0))
            self.saved_usd += float(entry.payload.get("cost_usd", 0.0))
            return entry.payload, best[0]
        self.misses += 1
        return None, best[0] if best else 0.0

    def put(self, query: str, vector: np.ndarray, scope: str, payload: dict) -> None:
        if payload.get("refused"):
            return  # do not serve refusals to a differently-worded question
        key = self._key(vector, scope)
        self.entries[key] = CacheEntry(key=key, query=query, vector=vector, payload=payload, created_at=time.time())
        self.entries.move_to_end(key)
        while len(self.entries) > self.max_size:
            self.entries.popitem(last=False)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "entries": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
            "threshold": self.threshold,
            "saved_latency_ms": round(self.saved_ms, 1),
            "saved_cost_usd": round(self.saved_usd, 6),
        }

    def clear(self) -> None:
        self.entries.clear()
        self.hits = self.misses = 0
        self.saved_ms = self.saved_usd = 0.0
