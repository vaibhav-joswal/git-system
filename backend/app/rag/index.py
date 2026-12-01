"""Sparse (BM25) + dense (vector) indexes over chunks, with persistence.

Both indexes are implemented directly on numpy so there is no vector-DB service to
run on a free tier. The same interface is what a pgvector/Qdrant adapter would
implement, which keeps the rest of the pipeline storage-agnostic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import Chunk


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    stage: str = "first-stage"
    bm25_rank: int | None = None
    dense_rank: int | None = None
    components: dict[str, float] | None = None

    def to_dict(self, rank: int | None = None) -> dict:
        payload = self.chunk.to_dict()
        payload.update(
            {
                "score": round(float(self.score), 4),
                "stage": self.stage,
                "bm25_rank": self.bm25_rank,
                "dense_rank": self.dense_rank,
                "components": {k: round(v, 4) for k, v in (self.components or {}).items()},
            }
        )
        if rank is not None:
            payload["rank"] = rank
        return payload


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
class BM25Index:
    """Okapi BM25 with pre-computed posting weights.

    Pre-computing ``idf * tf_saturation`` per posting turns query scoring into a
    single scatter-add over the (term -> chunk) posting lists, so a 4k-chunk index
    answers in ~1ms on one CPU core.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.indptr: np.ndarray = np.zeros(1, dtype=np.int64)
        self.indices: np.ndarray = np.zeros(0, dtype=np.int32)
        self.weights: np.ndarray = np.zeros(0, dtype=np.float32)
        self.n_docs = 0
        self.avgdl = 1.0

    def fit(self, chunks: list[Chunk]) -> None:
        df: dict[str, int] = {}
        postings: dict[str, list[tuple[int, int]]] = {}
        doc_len = np.zeros(len(chunks), dtype=np.float32)
        for i, chunk in enumerate(chunks):
            toks = chunk.tokens
            doc_len[i] = max(1, len(toks))
            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            for tok, count in tf.items():
                df[tok] = df.get(tok, 0) + 1
                postings.setdefault(tok, []).append((i, count))

        self.n_docs = len(chunks)
        self.avgdl = float(doc_len.mean()) if len(chunks) else 1.0

        terms = sorted(postings)
        self.vocab = {term: idx for idx, term in enumerate(terms)}
        indptr = np.zeros(len(terms) + 1, dtype=np.int64)
        indices: list[int] = []
        weights: list[float] = []
        k1, b, avgdl = self.k1, self.b, self.avgdl
        for idx, term in enumerate(terms):
            entries = postings[term]
            idf = np.log(1.0 + (self.n_docs - df[term] + 0.5) / (df[term] + 0.5))
            for doc_idx, count in entries:
                denom = count + k1 * (1 - b + b * doc_len[doc_idx] / avgdl)
                indices.append(doc_idx)
                weights.append(idf * count * (k1 + 1) / denom)
            indptr[idx + 1] = indptr[idx] + len(entries)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.indptr = indptr

    def scores(self, terms: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in terms:
            idx = self.vocab.get(term)
            if idx is None:
                continue
            start, end = self.indptr[idx], self.indptr[idx + 1]
            scores[self.indices[start:end]] += self.weights[start:end]
        return scores

    def idf(self, term: str) -> float:
        idx = self.vocab.get(term)
        if idx is None:
            return 0.0
        df = self.indptr[idx + 1] - self.indptr[idx]
        return float(np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5)))

    def state(self) -> dict:
        return {"k1": self.k1, "b": self.b, "vocab": self.vocab, "n_docs": self.n_docs, "avgdl": self.avgdl}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            indptr=self.indptr,
            indices=self.indices,
            weights=self.weights,
            meta=np.array(json.dumps(self.state())),
        )

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        idx = cls(k1=meta["k1"], b=meta["b"])
        idx.vocab = meta["vocab"]
        idx.n_docs = meta["n_docs"]
        idx.avgdl = meta["avgdl"]
        idx.indptr = data["indptr"]
        idx.indices = data["indices"]
        idx.weights = data["weights"]
        return idx


# --------------------------------------------------------------------------- #
# dense
# --------------------------------------------------------------------------- #
class VectorIndex:
    def __init__(self) -> None:
        self.matrix: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    def fit(self, matrix: np.ndarray) -> None:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self.matrix = (matrix / np.clip(norms, 1e-9, None)).astype(np.float32)

    def search(self, query_vec: np.ndarray) -> np.ndarray:
        if self.matrix.size == 0:
            return np.zeros(0, dtype=np.float32)
        q = query_vec.reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(q)) or 1.0
        return self.matrix @ (q / norm)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path.with_suffix(".npy"), self.matrix)

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        idx = cls()
        idx.matrix = np.load(path.with_suffix(".npy"))
        return idx


# --------------------------------------------------------------------------- #
# fusion
# --------------------------------------------------------------------------- #
def rrf_fuse(
    rankings: list[list[int]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
    n_docs: int | None = None,
) -> np.ndarray:
    """Reciprocal Rank Fusion — robust to score-scale mismatch between BM25 and cosine."""
    if n_docs is None:
        n_docs = 1 + max((r[0] for r in rankings if r), default=0)
    scores = np.zeros(n_docs, dtype=np.float32)
    weights = weights or [1.0] * len(rankings)
    for ranking, weight in zip(rankings, weights):
        for rank, doc_idx in enumerate(ranking, start=1):
            scores[doc_idx] += weight / (k + rank)
    return scores


def minmax(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)
