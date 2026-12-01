"""HTTP surface.

Kept deliberately small and boring: query, stream, browse, observe, evaluate.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..rag.llm import token_cost_table
from ..rag.retrieve import MODES

router = APIRouter(prefix="/api")

EXAMPLES = [
    {
        "question": "What happens to a Pod when every node is tainted NoSchedule?",
        "tag": "scheduling",
        "difficulty": "medium",
    },
    {
        "question": "compare liveness and readiness probes and when should I use each",
        "tag": "health checks",
        "difficulty": "medium",
    },
    {
        "question": "Why did my Pod get OOMKilled when the container limit was not reached?",
        "tag": "resources",
        "difficulty": "hard",
    },
    {
        "question": "How do I block all ingress traffic to a namespace except from one pod?",
        "tag": "networking",
        "difficulty": "hard",
    },
    {
        "question": "What is the default terminationGracePeriodSeconds for a Pod?",
        "tag": "lifecycle",
        "difficulty": "easy",
    },
    {
        "question": "How does the horizontal pod autoscaler decide to scale on custom metrics?",
        "tag": "autoscaling",
        "difficulty": "hard",
    },
]


def state_of(request: Request):
    return request.app.state.docpilot


class QueryIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: str | None = Field(default=None, description="vector | bm25 | hybrid | hybrid_rerank")
    k: int | None = Field(default=None, ge=1, le=20)
    use_cache: bool = True


class FeedbackIn(BaseModel):
    trace_id: str
    verdict: str = Field(pattern="^(up|down)$")
    note: str = Field(default="", max_length=1000)
    query: str = Field(default="", max_length=2000)


def _bundle_probe() -> dict | None:
    """Which files the serverless bundle actually shipped (null when running in a container)."""
    raw = os.environ.get("DOCPILOT_BUNDLE_PROBE")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:  # pragma: no cover - defensive
        return None


@router.get("/health")
def health(request: Request) -> dict:
    state = state_of(request)
    return {
        "status": "ok",
        "version": "1.0.0",
        "index": state.retriever.stats(),
        "index_source": state.index_source,
        "bundle_probe": _bundle_probe(),
        "boot_seconds": state.boot_seconds,
        "providers": {
            "llm": state.settings.llm_provider,
            "llm_hosted": state.settings.llm_is_hosted,
            "embedding": state.retriever.encoder.name,
            "reranker": getattr(state.retriever.reranker, "name", "lexical"),
        },
        "guardrails": {
            "enabled": state.settings.guardrails_enabled,
            "redact_pii": state.settings.redact_pii,
            "require_citations": state.settings.require_citations,
        },
        "cache": state.cache.stats(),
        "uptime_s": round(time.time() - state.metrics.started_at, 1),
    }


@router.get("/capabilities")
def capabilities() -> dict:
    return {
        "modes": list(MODES),
        "default_mode": "hybrid_rerank",
        "examples": EXAMPLES,
        "pricing": token_cost_table(),
    }


@router.get("/stats")
def stats(request: Request) -> dict:
    state = state_of(request)
    return {
        "index": state.retriever.stats(),
        "metrics": state.metrics.snapshot(state.settings.latency_slo_ms),
        "cache": state.cache.stats(),
        "tracing": state.tracer.summary(),
    }


@router.get("/metrics")
def metrics(request: Request) -> dict:
    state = state_of(request)
    return state.metrics.snapshot(state.settings.latency_slo_ms)


def _check_limit(state, request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    allowed, retry_after = state.limiter.check(client)
    if not allowed:
        raise HTTPException(status_code=429, detail={"message": "rate limit exceeded", "retry_after_s": retry_after})


@router.post("/query")
def query(payload: QueryIn, request: Request, response: Response) -> dict:
    state = state_of(request)
    _check_limit(state, request)
    started = time.perf_counter()
    answer = state.agent.answer(payload.query, mode=payload.mode, k=payload.k, use_cache=payload.use_cache)
    state.metrics.record(
        latency_ms=(time.perf_counter() - started) * 1000,
        cost_usd=answer.cost_usd,
        mode=answer.retrieval_mode,
        blocked=answer.blocked,
        refused=answer.refused,
        cache_hit=bool(answer.telemetry.get("cache_hit")),
    )
    response.headers["X-Trace-Id"] = answer.trace_id
    return answer.to_dict()


@router.get("/answer")
def answer_permalink(
    request: Request,
    response: Response,
    q: str = Query(min_length=3, max_length=500, description="question"),
    mode: str | None = Query(default=None, description="vector | bm25 | hybrid | hybrid_rerank"),
    k: int | None = Query(default=None, ge=1, le=20),
) -> dict:
    """GET counterpart of ``POST /query``.

    Exists so an answer can be linked, curled and smoke-tested without a client that speaks
    POST — which is also how the deployed pipeline is verified from outside the browser.
    """
    return query(QueryIn(query=q, mode=mode, k=k, use_cache=True), request, response)


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/query/stream")
async def query_stream(payload: QueryIn, request: Request) -> StreamingResponse:
    """Server-sent events: agent steps as they happen, then the verified answer token by token."""
    state = state_of(request)
    _check_limit(state, request)
    events: "queue.Queue[tuple[str, Any]]" = queue.Queue()

    def worker() -> None:
        started = time.perf_counter()
        try:
            answer = state.agent.answer(
                payload.query,
                mode=payload.mode,
                k=payload.k,
                use_cache=payload.use_cache,
                on_step=lambda step: events.put((
                    "step",
                    {
                        "index": step.index,
                        "name": step.name,
                        "label": step.label,
                        "status": step.status,
                        "duration_ms": round(step.duration_ms, 2),
                        "summary": step.summary,
                        "detail": step.detail,
                    },
                )),
            )
            answer_holder.append(answer)
            events.put(("passages", answer.passages))
            text = answer.answer
            step_size = 18
            for i in range(0, len(text), step_size):
                events.put(("token", {"text": text[i : i + step_size]}))
            state.metrics.record(
                latency_ms=(time.perf_counter() - started) * 1000,
                cost_usd=answer.cost_usd,
                mode=answer.retrieval_mode,
                blocked=answer.blocked,
                refused=answer.refused,
                cache_hit=bool(answer.telemetry.get("cache_hit")),
            )
            events.put(("done", answer.to_dict()))
        except Exception as exc:  # pragma: no cover
            events.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
        finally:
            events.put(("__end__", None))

    answer_holder: list = []
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    async def generator():
        while True:
            try:
                event, data = await asyncio.to_thread(events.get, True, 0.2)
            except queue.Empty:
                if not thread.is_alive():
                    break
                yield ": ping\n\n"
                continue
            if event == "__end__":
                break
            yield _sse(event, data)
        yield _sse("end", {"trace_id": answer_holder[0].trace_id if answer_holder else None})

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.get("/documents")
def documents(
    request: Request,
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=24, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict:
    state = state_of(request)
    seen: dict[str, dict] = {}
    for chunk in state.retriever.chunks:
        entry = seen.get(chunk.doc_id)
        if entry is None:
            seen[chunk.doc_id] = {
                "doc_id": chunk.doc_id,
                "rel_path": chunk.rel_path,
                "title": chunk.title,
                "url": chunk.url,
                "chunks": 1,
                "chars": len(chunk.text),
                "section": chunk.section,
            }
        else:
            entry["chunks"] += 1
            entry["chars"] += len(chunk.text)
    items = sorted(seen.values(), key=lambda d: d["rel_path"])
    if q:
        needle = q.lower()
        items = [d for d in items if needle in d["title"].lower() or needle in d["rel_path"].lower()]
    return {
        "total": len(items),
        "offset": offset,
        "items": items[offset : offset + limit],
    }


@router.get("/chunks/{chunk_id}")
def chunk_detail(chunk_id: str, request: Request) -> dict:
    state = state_of(request)
    chunk = state.retriever.chunk_by_id(chunk_id)
    if not chunk:
        raise HTTPException(status_code=404, detail="chunk not found")
    return chunk.to_dict()


@router.get("/traces")
def traces(request: Request, limit: int = Query(default=20, ge=1, le=100)) -> dict:
    state = state_of(request)
    return {"items": state.tracer.recent(limit), "summary": state.tracer.summary()}


@router.get("/traces/{trace_id}")
def trace_detail(trace_id: str, request: Request) -> dict:
    state = state_of(request)
    trace = state.tracer.get(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="trace not found")
    return trace


@router.post("/feedback")
def feedback(payload: FeedbackIn, request: Request) -> dict:
    state = state_of(request)
    state.record_feedback(
        {
            "ts": time.time(),
            "trace_id": payload.trace_id,
            "verdict": payload.verdict,
            "note": payload.note,
            "query": payload.query,
        }
    )
    return {"status": "recorded"}


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def _results_path(state) -> Path:
    return Path(state.settings.eval_results_path)


@router.get("/eval/latest")
def eval_latest(request: Request) -> dict:
    state = state_of(request)
    path = _results_path(state)
    if not path.exists():
        raise HTTPException(status_code=404, detail="no evaluation results yet — run `python -m evals.run_eval`")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/eval/history")
def eval_history(request: Request) -> dict:
    state = state_of(request)
    path = _results_path(state)
    if not path.exists():
        return {"runs": []}
    latest = json.loads(path.read_text(encoding="utf-8"))
    history_path = path.parent / "history.jsonl"
    runs = []
    if history_path.exists():
        for line in history_path.read_text(encoding="utf-8").splitlines()[-20:]:
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return {"runs": runs, "latest": latest}


@router.get("/golden")
def golden(request: Request, limit: int = Query(default=200, ge=1, le=500)) -> dict:
    state = state_of(request)
    path = Path(state.settings.golden_path)
    if not path.exists():
        return {"items": [], "total": 0}
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    by_category: dict[str, int] = {}
    for item in items:
        by_category[item.get("category", "general")] = by_category.get(item.get("category", "general"), 0) + 1
    return {"total": len(items), "by_category": by_category, "items": items[:limit]}
