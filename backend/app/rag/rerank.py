"""Reranking.

Stage 1 (BM25 + dense) is optimised for recall over 4k chunks; it is coarse.
The reranker re-scores the top ``candidate_k`` with signals that are too expensive
to run corpus-wide:

* **IDF-weighted query coverage** — how much of the query's *information* is present,
  not just how many stopword-ish words matched.
* **Proximity** — the smallest window containing two or more distinct query terms.
* **Phrase / identifier match** — exact matches of multi-word queries or identifiers
  such as ``readinessProbe`` or ``kube-proxy``.
* **Structural match** — query terms in the document title or section breadcrumb.
* **Stage-1 prior** — preserves the ranking signal from the retrievers.

``lexical`` (default) needs no API key and is what CI gates on. ``cohere`` uses the
hosted reranker when a key is present.
"""

from __future__ import annotations

import math
import re
import time

import numpy as np

from .index import BM25Index, ScoredChunk, minmax
from .tokenize import query_terms, tokenize

_TOKEN_POS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-./:*+=]*")


class LexicalReranker:
    name = "lexical-cross-encoder-v2"

    def __init__(self, bm25: BM25Index, weights: dict[str, float] | None = None) -> None:
        self.bm25 = bm25
        self.weights = weights or {
            "coverage": 0.42,
            "proximity": 0.20,
            "exact": 0.14,
            "structural": 0.14,
            "prior": 0.10,
        }

    # -- component scores ---------------------------------------------------
    def _coverage(self, terms: list[str], chunk_terms: set[str]) -> tuple[float, float]:
        total = 0.0
        hit = 0.0
        for term in terms:
            idf = self.bm25.idf(term) or 0.35
            total += idf
            if term in chunk_terms:
                hit += idf
        return (hit / total if total else 0.0), total

    def _proximity(self, terms: list[str], text: str) -> float:
        positions: dict[str, list[int]] = {}
        for idx, raw in enumerate(_TOKEN_POS.findall(text.lower())):
            norm = raw.strip("._-/:")
            if norm in terms:
                positions.setdefault(norm, []).append(idx)
        if len(positions) < 2:
            return 0.0
        best: float | None = None
        flat = sorted((pos, term) for term, plist in positions.items() for pos in plist)
        for i in range(len(flat)):
            seen: set[str] = set()
            for j in range(i, len(flat)):
                seen.add(flat[j][1])
                if len(seen) >= 2:
                    span = flat[j][0] - flat[i][0] + 1
                    if best is None or span < best:
                        best = float(span)
                    break
        if best is None:
            return 0.0
        return 1.0 / (1.0 + best / 12.0)

    def _exact(self, query: str, text: str) -> float:
        q = query.lower().strip()
        if len(q.split()) < 2:
            return 0.0
        if q in text.lower():
            return 1.0
        grams = [" ".join(q.split()[i : i + 2]) for i in range(len(q.split()) - 1)]
        if not grams:
            return 0.0
        hits = sum(1 for g in grams if g in text.lower())
        return 0.6 * hits / len(grams)

    def _structural(self, terms: list[str], header: str, title: str) -> float:
        header_terms = set(tokenize(header + " " + title))
        if not terms or not header_terms:
            return 0.0
        return sum(1 for t in terms if t in header_terms) / len(terms)

    # -- public API ---------------------------------------------------------
    def rerank(self, query: str, candidates: list[ScoredChunk], *, top_n: int = 6) -> list[ScoredChunk]:
        if not candidates:
            return []
        terms = query_terms(query)
        prior = minmax(np.asarray([c.score for c in candidates], dtype=np.float32))
        out: list[ScoredChunk] = []
        for idx, cand in enumerate(candidates):
            chunk = cand.chunk
            chunk_terms = set(chunk.tokens)
            coverage, idf_mass = self._coverage(terms, chunk_terms)
            prox = self._proximity(terms, chunk.text)
            exact = self._exact(query, chunk.text)
            structural = self._structural(terms, chunk.header, chunk.title)
            length_penalty = 1.0 if len(chunk.text) < 2400 else 0.94
            score = (
                self.weights["coverage"] * coverage
                + self.weights["proximity"] * prox
                + self.weights["exact"] * exact
                + self.weights["structural"] * structural
                + self.weights["prior"] * float(prior[idx])
            ) * length_penalty
            out.append(
                ScoredChunk(
                    chunk=chunk,
                    score=float(score),
                    stage="rerank",
                    bm25_rank=cand.bm25_rank,
                    dense_rank=cand.dense_rank,
                    components={
                        "coverage": coverage,
                        "proximity": prox,
                        "exact": exact,
                        "structural": structural,
                        "prior": float(prior[idx]),
                        "idf_mass": idf_mass,
                    },
                )
            )
        out.sort(key=lambda c: c.score, reverse=True)
        return out[:top_n]


class CohereReranker:
    """Hosted reranker; falls back to the lexical scorer if the call fails."""

    name = "cohere-rerank-v3"

    def __init__(self, *, api_key: str, model: str, fallback: LexicalReranker) -> None:
        self.api_key = api_key
        self.model = model
        self.fallback = fallback
        self.last_error: str | None = None

    def rerank(self, query: str, candidates: list[ScoredChunk], *, top_n: int = 6) -> list[ScoredChunk]:
        if not candidates:
            return []
        import httpx

        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(
                    "https://api.cohere.com/v2/rerank",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "query": query,
                        "documents": [c.chunk.text for c in candidates],
                        "top_n": top_n,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            out: list[ScoredChunk] = []
            for item in data["results"]:
                cand = candidates[item["index"]]
                out.append(
                    ScoredChunk(
                        chunk=cand.chunk,
                        score=float(item["relevance_score"]),
                        stage="rerank",
                        bm25_rank=cand.bm25_rank,
                        dense_rank=cand.dense_rank,
                        components={"relevance": float(item["relevance_score"])},
                    )
                )
            return out
        except Exception as exc:  # pragma: no cover - network dependent
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self.fallback.rerank(query, candidates, top_n=top_n)


class CrossEncoderReranker:
    """Optional local cross-encoder (sentence-transformers) — off by default to keep the image small."""

    name = "bge-reranker-base"

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        from sentence_transformers import CrossEncoder  # type: ignore

        self.model = CrossEncoder(model_name)
        self.model_name = model_name

    def rerank(self, query: str, candidates: list[ScoredChunk], *, top_n: int = 6) -> list[ScoredChunk]:
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self.model.predict(pairs)
        out = [
            ScoredChunk(
                chunk=c.chunk,
                score=float(s),
                stage="rerank",
                bm25_rank=c.bm25_rank,
                dense_rank=c.dense_rank,
                components={"cross_encoder": float(s)},
            )
            for c, s in zip(candidates, scores)
        ]
        out.sort(key=lambda c: c.score, reverse=True)
        return out[:top_n]


def build_reranker(settings, bm25: BM25Index):
    lexical = LexicalReranker(bm25)
    if settings.rerank_provider == "cohere" and settings.cohere_api_key:
        return CohereReranker(api_key=settings.cohere_api_key, model=settings.cohere_rerank_model, fallback=lexical)
    if settings.rerank_provider == "cross-encoder":
        try:
            return CrossEncoderReranker()
        except Exception:
            return lexical
    return lexical


def evidence_confidence(results: list[ScoredChunk]) -> float:
    """Map rerank scores to a display confidence in [0, 1] that the UI can show honestly."""
    if not results:
        return 0.0
    top = results[0].score
    gap = top - (results[1].score if len(results) > 1 else 0.0)
    support = sum(1 for r in results[:3] if r.score > 0.35)
    conf = 0.62 * min(1.0, top / 0.75) + 0.23 * min(1.0, gap / 0.2) + 0.15 * (support / 3)
    return max(0.0, min(1.0, conf))
