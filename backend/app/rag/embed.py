"""Embedding providers.

``hashing`` (default) is a dependency-free, CPU-only dense encoder: it hashes word
unigrams and bigrams into a fixed-width vector and weights them with corpus IDF.
It is *not* a neural encoder — it is a deterministic stand-in that keeps the whole
system runnable, reproducible and free, which is what makes the evaluation suite
runnable in CI and on the public demo.

Set ``EMBEDDING_PROVIDER=openai`` (or point ``OPENAI_BASE_URL`` at any
OpenAI-compatible gateway) to swap in a hosted encoder; nothing else changes
because retrieval consumes this interface only.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Protocol

import numpy as np

from .tokenize import ngrams, tokenize


def _bucket_and_sign(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % dim, (1.0 if (value >> 63) & 1 else -1.0)


class Encoder(Protocol):
    name: str
    dim: int

    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingEncoder:
    """IDF-weighted hashed bag of n-grams, L2 normalised."""

    def __init__(self, dim: int = 512, bigram_weight: float = 0.55) -> None:
        self.dim = dim
        self.bigram_weight = bigram_weight
        self.name = f"hashing-{dim}"
        self.idf = np.ones(dim, dtype=np.float32)

    def _features(self, text: str) -> Iterable[tuple[str, float]]:
        toks = tokenize(text)
        for tok in toks:
            yield f"w:{tok}", 1.0
        for gram in ngrams(toks, 2):
            yield f"b:{gram}", self.bigram_weight

    def fit(self, texts: list[str]) -> None:
        df = np.zeros(self.dim, dtype=np.float32)
        for text in texts:
            seen: set[int] = set()
            for feature, _ in self._features(text):
                bucket, _sign = _bucket_and_sign(feature, self.dim)
                seen.add(bucket)
            for bucket in seen:
                df[bucket] += 1.0
        n = max(1, len(texts))
        self.idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature, weight in self._features(text):
            bucket, sign = _bucket_and_sign(feature, self.dim)
            vec[bucket] += sign * weight
        vec *= self.idf
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def state(self) -> dict:
        return {"name": self.name, "dim": self.dim, "idf": self.idf.tolist()}


class OpenAIEncoder:
    """Hosted encoder behind the same interface (any OpenAI-compatible /embeddings route)."""

    def __init__(self, *, api_key: str, base_url: str, model: str, dim: int = 1536, timeout: float = 30.0) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.name = f"openai-{model}"
        self.timeout = timeout

    def fit(self, texts: list[str]) -> None:  # stateless
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        import httpx

        out: list[list[float]] = []
        batch = 64
        with httpx.Client(timeout=self.timeout) as client:
            for i in range(0, len(texts), batch):
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": texts[i : i + batch]},
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                data.sort(key=lambda d: d.get("index", 0))
                out.extend(d["embedding"] for d in data)
        arr = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-9, None)


def build_encoder(settings) -> Encoder:
    if settings.embedding_provider == "openai" and settings.openai_api_key:
        return OpenAIEncoder(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.embed_model,
            dim=settings.embed_dim if settings.embed_dim > 64 else 1536,
        )
    return HashingEncoder(dim=max(256, settings.embed_dim))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


def softmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    z = x - np.max(x)
    e = np.exp(z)
    return e / (e.sum() + 1e-9)


def entropy(p: np.ndarray) -> float:
    """Retrieval confidence proxy: flatter score distribution => harder question."""
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p + 1e-12)).sum() / math.log(len(p) + 1))
