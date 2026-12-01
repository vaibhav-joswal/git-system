"""Tracing: every request becomes a span tree that can be inspected locally or shipped
to Langfuse.

Local-first by design — the whole trace (retrieval stages, rerank components, tools,
model routing, token usage) is kept in a ring buffer and shown in the UI's trace panel,
so the demo works with zero third-party accounts. If ``LANGFUSE_*`` keys are present the
same spans are also sent to Langfuse for production dashboards.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Span:
    name: str
    start: float
    end: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"

    @property
    def duration_ms(self) -> float:
        return ((self.end or time.perf_counter()) - self.start) * 1000

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "attributes": _jsonable(self.attributes),
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value[:50]]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass
class Trace:
    trace_id: str
    name: str
    query: str
    started_at: float = field(default_factory=time.time)
    spans: list[Span] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def span(self, name: str) -> Span:
        span = Span(name=name, start=time.perf_counter())
        self.spans.append(span)
        return span

    def to_dict(self) -> dict:
        total = sum(s.duration_ms for s in self.spans)
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "query": self.query,
            "started_at": self.started_at,
            "total_ms": round(total, 2),
            "spans": [s.to_dict() for s in self.spans],
            "metadata": _jsonable(self.metadata),
        }


class Tracer:
    def __init__(self, *, trace_dir: Path | None = None, ring_size: int = 200, persist: bool = True) -> None:
        self.trace_dir = trace_dir
        self.ring: deque[dict] = deque(maxlen=ring_size)
        self.persist = persist
        if persist and trace_dir:
            trace_dir.mkdir(parents=True, exist_ok=True)

    def start(self, name: str, query: str) -> Trace:
        return Trace(trace_id=uuid.uuid4().hex[:16], name=name, query=query)

    def finish(self, trace: Trace) -> dict:
        payload = trace.to_dict()
        self.ring.append(payload)
        if self.persist and self.trace_dir:
            try:
                path = self.trace_dir / f"{trace.trace_id}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
            except OSError:
                pass
        return payload

    def recent(self, limit: int = 20) -> list[dict]:
        items = list(self.ring)[-limit:]
        return list(reversed(items))

    def get(self, trace_id: str) -> dict | None:
        for item in reversed(self.ring):
            if item["trace_id"] == trace_id:
                return item
        if self.trace_dir:
            path = self.trace_dir / f"{trace_id}.json"
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        return None

    def summary(self) -> dict:
        spans: dict[str, list[float]] = {}
        for trace in self.ring:
            for span in trace.get("spans", []):
                spans.setdefault(span["name"], []).append(span["duration_ms"])
        stats = {}
        for name, values in spans.items():
            values.sort()
            stats[name] = {
                "count": len(values),
                "p50": round(values[len(values) // 2], 2),
                "p95": round(values[min(len(values) - 1, int(len(values) * 0.95))], 2),
            }
        return {"traces": len(self.ring), "stage_latency_ms": stats}


class LangfuseExporter:
    """Best-effort Langfuse ingestion; failures never affect a request."""

    def __init__(self, *, public_key: str, secret_key: str, host: str) -> None:
        self.public_key = public_key
        self.secret_key = secret_key
        self.host = host.rstrip("/")
        self.enabled = bool(public_key and secret_key)

    def export(self, trace: dict) -> None:
        if not self.enabled:
            return
        try:
            import base64

            import httpx

            auth = base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()
            payload = {
                "batch": [
                    {
                        "id": f"trace-{trace['trace_id']}",
                        "type": "trace-create",
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(trace["started_at"])),
                        "body": {
                            "id": trace["trace_id"],
                            "name": trace["name"],
                            "input": trace["query"],
                            "metadata": trace.get("metadata", {}),
                        },
                    }
                ]
                + [
                    {
                        "id": f"span-{trace['trace_id']}-{i}",
                        "type": "span-create",
                        "body": {
                            "id": f"{trace['trace_id']}-{i}",
                            "traceId": trace["trace_id"],
                            "name": span["name"],
                            "startTime": trace["started_at"] * 1000,
                            "endTime": trace["started_at"] * 1000 + span["duration_ms"],
                            "metadata": span.get("attributes", {}),
                        },
                    }
                    for i, span in enumerate(trace.get("spans", []))
                ],
            }
            with httpx.Client(timeout=5.0) as client:
                client.post(
                    f"{self.host}/api/public/ingestion",
                    headers={"Authorization": f"Basic {auth}"},
                    json=payload,
                )
        except Exception:
            return None
