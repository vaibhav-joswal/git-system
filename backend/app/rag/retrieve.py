"""Retrieval pipeline: query rewrite -> BM25 + dense -> fusion -> rerank -> context.

Every stage is timed and recorded, because "where did the latency go" is a question
that comes up in every production review (and it is exposed live in the UI's trace
panel).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Settings
from .corpus import Chunk, Document, chunk_documents, extract_tables, load_documents
from .embed import Encoder, build_encoder
from .index import BM25Index, ScoredChunk, VectorIndex, minmax, rrf_fuse
from .rerank import build_reranker, evidence_confidence
from .rewrite import expand_query
from .tokenize import query_terms

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")


@dataclass
class RetrievalResult:
    query: str
    expanded_query: str
    expansions: list[str]
    mode: str
    results: list[ScoredChunk]
    k: int
    candidates: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    empty: bool = False

    @property
    def top_score(self) -> float:
        return self.results[0].score if self.results else 0.0

    def to_payload(self, *, include_text: bool = True) -> dict:
        return {
            "query": self.query,
            "expanded_query": self.expanded_query,
            "expansions": self.expansions,
            "mode": self.mode,
            "k": self.k,
            "candidates": self.candidates,
            "confidence": round(self.confidence, 4),
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "passages": self.results_payload(include_text=include_text),
        }

    def results_payload(self, *, include_text: bool = True) -> list[dict]:
        out = []
        for rank, res in enumerate(self.results, start=1):
            payload = res.to_dict(rank=rank)
            if not include_text:
                payload.pop("text", None)
            out.append(payload)
        return out


class Retriever:
    """Holds the chunk store plus both indexes and answers ``search`` calls."""

    def __init__(
        self,
        settings: Settings,
        *,
        chunks: list[Chunk],
        bm25: BM25Index,
        vectors: VectorIndex,
        encoder: Encoder,
        reranker,
        docs: list[Document] | None = None,
        tables: list[dict] | None = None,
        strategy: str | None = None,
    ) -> None:
        self.settings = settings
        self.chunks = chunks
        self.bm25 = bm25
        self.vectors = vectors
        self.encoder = encoder
        self.reranker = reranker
        self.docs = docs or []
        self.tables = tables or []
        self.strategy = strategy or settings.chunk_strategy

    # ---------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        settings: Settings,
        *,
        strategy: str | None = None,
        with_header: bool = True,
        corpus_dir: Path | None = None,
        limit: int | None = None,
    ) -> "Retriever":
        started = time.perf_counter()
        corpus = Path(corpus_dir or settings.corpus_dir)
        docs = load_documents(corpus, limit=limit)
        strategy = strategy or settings.chunk_strategy
        chunks = chunk_documents(
            docs,
            strategy=strategy,
            max_chars=settings.chunk_chars,
            overlap=settings.chunk_overlap,
            with_header=with_header,
        )
        bm25 = BM25Index()
        bm25.fit(chunks)
        encoder = build_encoder(settings)
        encoder.fit([c.embed_text for c in chunks])
        matrix = encoder.encode([c.embed_text for c in chunks])
        vectors = VectorIndex()
        vectors.fit(matrix)
        reranker = build_reranker(settings, bm25)
        tables = extract_tables(docs)
        retriever = cls(
            settings,
            chunks=chunks,
            bm25=bm25,
            vectors=vectors,
            encoder=encoder,
            reranker=reranker,
            docs=docs,
            tables=tables,
            strategy=strategy,
        )
        retriever.build_seconds = time.perf_counter() - started
        return retriever

    # ----------------------------------------------------------- persistence
    def save(self, index_dir: Path | None = None) -> None:
        index_dir = Path(index_dir or self.settings.index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        self.bm25.save(index_dir / "bm25.npz")
        self.vectors.save(index_dir / "vectors.npz")
        (index_dir / "chunks.json").write_text(
            json.dumps([c.to_dict() | {"tokens": c.tokens} for c in self.chunks]), encoding="utf-8"
        )
        meta = {
            "strategy": self.strategy,
            "chunk_chars": self.settings.chunk_chars,
            "chunk_overlap": self.settings.chunk_overlap,
            "encoder": getattr(self.encoder, "name", "unknown"),
            "encoder_state": self.encoder.state() if hasattr(self.encoder, "state") else {},
            "n_chunks": len(self.chunks),
            "n_docs": len(self.docs),
            "built_at": time.time(),
            "build_seconds": round(getattr(self, "build_seconds", 0.0), 2),
        }
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (index_dir / "tables.json").write_text(json.dumps(self.tables), encoding="utf-8")

    @classmethod
    def load(cls, settings: Settings, index_dir: Path | None = None) -> "Retriever":
        from .embed import HashingEncoder

        index_dir = Path(index_dir or settings.index_dir)
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        raw_chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        chunks = [
            Chunk(
                chunk_id=c["chunk_id"],
                doc_id=c["doc_id"],
                rel_path=c["rel_path"],
                title=c["title"],
                section=c["section"],
                header=c["header"],
                text=c["text"],
                ordinal=c["ordinal"],
                url=c.get("url", ""),
                tokens=c.get("tokens", []),
            )
            for c in raw_chunks
        ]
        bm25 = BM25Index.load(index_dir / "bm25.npz")
        vectors = VectorIndex.load(index_dir / "vectors.npz")
        if settings.embedding_provider == "openai" and settings.openai_api_key:
            encoder = build_encoder(settings)
        else:
            encoder = HashingEncoder(dim=int(meta.get("encoder_state", {}).get("dim", settings.embed_dim)))
            state = meta.get("encoder_state", {})
            if state.get("idf"):
                encoder.idf = np.asarray(state["idf"], dtype=np.float32)
        reranker = build_reranker(settings, bm25)
        tables_path = index_dir / "tables.json"
        tables = json.loads(tables_path.read_text(encoding="utf-8")) if tables_path.exists() else []
        # documents are re-derived from the chunk store: cheaper than re-reading the corpus
        doc_index: dict[str, Document] = {}
        for chunk in chunks:
            doc = doc_index.get(chunk.doc_id)
            if doc is None:
                doc_index[chunk.doc_id] = Document(
                    doc_id=chunk.doc_id,
                    rel_path=chunk.rel_path,
                    title=chunk.title,
                    text="",
                    url=chunk.url,
                )
        retriever = cls(
            settings,
            chunks=chunks,
            bm25=bm25,
            vectors=vectors,
            encoder=encoder,
            reranker=reranker,
            docs=list(doc_index.values()),
            tables=tables,
            strategy=meta.get("strategy", settings.chunk_strategy),
        )
        retriever.meta = meta  # type: ignore[attr-defined]
        return retriever

    # ---------------------------------------------------------------- search
    def search(
        self,
        query: str,
        *,
        mode: str | None = None,
        k: int | None = None,
        candidate_k: int | None = None,
        expand: bool = True,
        mmr_lambda: float = 0.15,
    ) -> RetrievalResult:
        mode = mode or self.settings.retrieval_mode
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {MODES}")
        k = k or self.settings.top_k
        candidate_k = max(candidate_k or self.settings.candidate_k, k)
        timings: dict[str, float] = {}
        expansions: list[str] = []

        t0 = time.perf_counter()
        expanded = query
        if expand:
            expanded, expansions = expand_query(query)
        terms = query_terms(expanded)
        timings["rewrite"] = (time.perf_counter() - t0) * 1000

        bm25_scores = np.zeros(len(self.chunks), dtype=np.float32)
        dense_scores = np.zeros(len(self.chunks), dtype=np.float32)
        bm25_order: list[int] = []
        dense_order: list[int] = []

        if mode in {"bm25", "hybrid", "hybrid_rerank"}:
            t0 = time.perf_counter()
            bm25_scores = self.bm25.scores(terms)
            timings["bm25"] = (time.perf_counter() - t0) * 1000
            if bm25_scores.size:
                top_n = min(candidate_k, int((bm25_scores > 0).sum()))
                if top_n:
                    bm25_order = np.argsort(-bm25_scores)[:top_n].tolist()

        if mode in {"vector", "hybrid", "hybrid_rerank"}:
            t0 = time.perf_counter()
            qvec = self.encoder.encode([expanded])[0]
            timings["embed"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            dense_scores = self.vectors.search(qvec)
            top_n = min(candidate_k, int(dense_scores.size))
            if top_n:
                dense_order = np.argsort(-dense_scores)[:top_n].tolist()
            timings["dense"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        if mode == "bm25":
            fused = minmax(bm25_scores)
            order = bm25_order
        elif mode == "vector":
            fused = minmax(dense_scores)
            order = dense_order
        else:
            alpha = self.settings.hybrid_alpha
            fused = alpha * minmax(dense_scores) + (1 - alpha) * minmax(bm25_scores)
            rrf = rrf_fuse([bm25_order, dense_order], k=self.settings.rrf_k, n_docs=len(self.chunks))
            if rrf.max() > 0:
                fused = 0.6 * fused + 0.4 * minmax(rrf)
            order = np.argsort(-fused)[:candidate_k].tolist()
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        bm25_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(bm25_order, start=1)}
        dense_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(dense_order, start=1)}
        candidates = [
            ScoredChunk(
                chunk=self.chunks[doc_idx],
                score=float(fused[doc_idx]),
                stage="fused" if mode in {"hybrid", "hybrid_rerank"} else mode,
                bm25_rank=bm25_rank_map.get(doc_idx),
                dense_rank=dense_rank_map.get(doc_idx),
            )
            for doc_idx in order
            if fused[doc_idx] > 0
        ]

        if mode == "hybrid_rerank":
            t0 = time.perf_counter()
            results = self.reranker.rerank(expanded, candidates, top_n=max(k * 3, k))
            timings["rerank"] = (time.perf_counter() - t0) * 1000
        else:
            results = candidates[: max(k * 3, k)]

        t0 = time.perf_counter()
        results = self._diversify(results, k=k, mmr_lambda=mmr_lambda)
        timings["assemble"] = (time.perf_counter() - t0) * 1000

        confidence = evidence_confidence(results)
        return RetrievalResult(
            query=query,
            expanded_query=expanded,
            expansions=expansions,
            mode=mode,
            results=results[:k],
            k=k,
            candidates=len(candidates),
            timings_ms=timings,
            confidence=confidence,
            empty=not results or confidence < self.settings.min_evidence_score * 0.55,
        )

    def _diversify(self, results: list[ScoredChunk], *, k: int, mmr_lambda: float) -> list[ScoredChunk]:
        """Drop near-duplicate passages and penalise redundancy (MMR over the dense index)."""
        if not results:
            return results
        scores = minmax(np.asarray([r.score for r in results], dtype=np.float32))
        id_to_idx = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        selected: list[int] = []
        pool = list(range(len(results)))
        token_sets = [
            set(r.chunk.tokens[:200]) for r in results
        ]
        while pool and len(selected) < max(k * 2, k):
            best_idx = None
            best_val = -1e9
            for i in pool:
                redundancy = 0.0
                for j in selected:
                    inter = len(token_sets[i] & token_sets[j])
                    union = len(token_sets[i] | token_sets[j]) or 1
                    redundancy = max(redundancy, inter / union)
                val = float(scores[i]) - mmr_lambda * redundancy
                if val > best_val:
                    best_val, best_idx = val, i
            assert best_idx is not None
            pool.remove(best_idx)
            selected.append(best_idx)
        # keep original order but remove exact duplicates
        seen: set[str] = set()
        out: list[ScoredChunk] = []
        for idx in selected:
            chunk = results[idx].chunk
            key = chunk.text[:200]
            if key in seen:
                continue
            seen.add(key)
            out.append(results[idx])
        _ = id_to_idx  # reserved for future per-doc caps
        return out

    # --------------------------------------------------------------- helpers
    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None

    def stats(self) -> dict:
        docs = {c.doc_id for c in self.chunks}
        return {
            "documents": len(docs),
            "chunks": len(self.chunks),
            "tables": len(self.tables),
            "vocabulary": len(self.bm25.vocab),
            "encoder": getattr(self.encoder, "name", "unknown"),
            "embed_dim": int(getattr(self.encoder, "dim", 0)),
            "chunk_strategy": self.strategy,
            "chunk_chars": self.settings.chunk_chars,
            "index_mb": round(
                (self.vectors.matrix.nbytes + self.bm25.weights.nbytes + self.bm25.indices.nbytes) / 1e6, 1
            ),
        }
