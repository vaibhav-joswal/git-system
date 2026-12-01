"""Process-wide wiring: index bootstrap, metrics, rate limiting, feedback store."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, get_settings
from .rag.agent import DocPilotAgent
from .rag.cache import SemanticCache
from .rag.retrieve import Retriever
from .rag.tables import TableStore
from .rag.tracing import LangfuseExporter, Tracer

logger = logging.getLogger("docpilot")


class Metrics:
    """In-process metrics. Prometheus would be the next step; this is enough to prove
    the SLOs and to feed the UI's telemetry rail."""

    def __init__(self, window: int = 500) -> None:
        self.lock = threading.Lock()
        self.requests = 0
        self.blocked = 0
        self.refused = 0
        self.cache_hits = 0
        self.errors = 0
        self.latencies: deque[float] = deque(maxlen=window)
        self.costs: deque[float] = deque(maxlen=window)
        self.mode_counts: Counter[str] = Counter()
        self.started_at = time.time()

    def record(self, *, latency_ms: float, cost_usd: float, mode: str, blocked: bool, refused: bool, cache_hit: bool) -> None:
        with self.lock:
            self.requests += 1
            self.blocked += int(blocked)
            self.refused += int(refused)
            self.cache_hits += int(cache_hit)
            self.latencies.append(latency_ms)
            self.costs.append(cost_usd)
            self.mode_counts[mode] += 1

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
        return round(ordered[idx], 1)

    def snapshot(self, slo_ms: int) -> dict:
        with self.lock:
            latencies = list(self.latencies)
            costs = list(self.costs)
            return {
                "requests": self.requests,
                "blocked": self.blocked,
                "refused": self.refused,
                "errors": self.errors,
                "cache_hits": self.cache_hits,
                "cache_hit_rate": round(self.cache_hits / self.requests, 3) if self.requests else 0.0,
                "latency_ms": {
                    "p50": self._percentile(latencies, 50),
                    "p95": self._percentile(latencies, 95),
                    "p99": self._percentile(latencies, 99),
                    "slo": slo_ms,
                    "within_slo_pct": round(100 * sum(1 for v in latencies if v <= slo_ms) / len(latencies), 1)
                    if latencies
                    else 100.0,
                },
                "cost_usd": {
                    "total": round(sum(costs), 6),
                    "per_query": round(sum(costs) / len(costs), 6) if costs else 0.0,
                },
                "modes": dict(self.mode_counts),
                "uptime_s": round(time.time() - self.started_at, 1),
            }


class RateLimiter:
    """Fixed-window per-IP limiter — keeps a public demo from being an open wallet."""

    def __init__(self, *, limit: int = 40, window_s: int = 60, burst: int = 12) -> None:
        self.limit = limit
        self.window_s = window_s
        self.burst = burst
        self.lock = threading.Lock()
        self.hits: dict[str, deque[float]] = {}

    def check(self, key: str) -> tuple[bool, int]:
        now = time.time()
        with self.lock:
            bucket = self.hits.setdefault(key, deque(maxlen=self.limit + self.burst))
            while bucket and now - bucket[0] > self.window_s:
                bucket.popleft()
            if len(bucket) >= self.limit + self.burst:
                retry = int(self.window_s - (now - bucket[0])) + 1
                return False, max(1, retry)
            bucket.append(now)
            return True, 0


@dataclass
class AppState:
    settings: Settings
    retriever: Retriever
    agent: DocPilotAgent
    tracer: Tracer
    cache: SemanticCache
    tables: TableStore
    metrics: Metrics = field(default_factory=Metrics)
    limiter: RateLimiter = field(default_factory=RateLimiter)
    feedback_path: Path | None = None
    boot_seconds: float = 0.0
    index_source: str = "fresh-build"

    @classmethod
    def bootstrap(cls, settings: Settings | None = None) -> "AppState":
        settings = settings or get_settings()
        started = time.perf_counter()
        index_dir = Path(settings.index_dir)

        def persist(retriever: Retriever) -> None:
            # Serverless containers mount the bundle read-only: a rebuild must still boot, so a
            # failed write is reported and swallowed rather than turning boot into a 500.
            try:
                retriever.save(index_dir)
            except OSError as exc:
                print(f"[boot] index dir not writable ({exc}); keeping the index in memory")

        source = "index-cache"
        if (index_dir / "meta.json").exists() and (index_dir / "bm25.npz").exists():
            try:
                retriever = Retriever.load(settings, index_dir)
            except Exception as exc:  # pragma: no cover - corrupt index fallback
                print(f"[boot] index load failed ({exc}); rebuilding")
                retriever = Retriever.build(settings)
                persist(retriever)
                source = "rebuild"
        else:
            retriever = Retriever.build(settings)
            persist(retriever)
            source = "fresh-build"

        tracer = Tracer(trace_dir=Path(settings.trace_dir), persist=True)
        tables = TableStore(retriever.tables)
        cache = SemanticCache(
            threshold=settings.semantic_cache_threshold,
            max_size=settings.semantic_cache_size,
        )
        agent = DocPilotAgent(
            retriever=retriever,
            settings=settings,
            table_store=tables,
            cache=cache,
            tracer=tracer,
            langfuse=LangfuseExporter(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            ),
        )
        feedback_path = Path(settings.index_dir).parent / "feedback.jsonl"
        return cls(
            settings=settings,
            retriever=retriever,
            agent=agent,
            tracer=tracer,
            cache=cache,
            tables=tables,
            feedback_path=feedback_path,
            boot_seconds=round(time.perf_counter() - started, 2),
            index_source=source,
        )

    def record_feedback(self, payload: dict) -> None:
        if not self.feedback_path:
            return
        # Serverless deploys have a read-only filesystem: feedback must never turn a user
        # action into a 500, so a failed write is swallowed (and the trace still records it).
        try:
            self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with self.feedback_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload) + "\n")
        except OSError:
            logger.info("feedback not persisted (read-only filesystem): %s", payload.get("verdict"))
