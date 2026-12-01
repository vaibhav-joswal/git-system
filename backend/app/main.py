"""FastAPI application factory.

Run locally:      uvicorn app.main:app --reload --port 8000
Production:       uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .api.routes import router
from .config import get_settings
from .state import AppState

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s :: %(message)s")
logger = logging.getLogger("docpilot")


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = time.perf_counter()
    settings = get_settings()
    logger.info("booting DocPilot (corpus=%s)", settings.corpus_dir)
    app.state.docpilot = AppState.bootstrap(settings)
    logger.info(
        "ready in %.2fs — %s chunks from %s documents (source=%s)",
        time.perf_counter() - started,
        app.state.docpilot.retriever.stats()["chunks"],
        app.state.docpilot.retriever.stats()["documents"],
        app.state.docpilot.index_source,
    )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="DocPilot API",
        version="1.0.0",
        summary="Agentic RAG over a real documentation corpus, with citations, guardrails and evals.",
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    app.add_middleware(GZipMiddleware, minimum_size=800)

    origins = list(settings.cors_origins)
    regex = None
    if any("*" in origin for origin in origins):
        regex = "|".join(
            origin.replace(".", r"\.").replace("*", "[a-zA-Z0-9-]+") for origin in origins if "*" in origin
        )
        origins = [origin for origin in origins if "*" not in origin]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_origin_regex=regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Trace-Id", "X-Latency-Ms"],
    )

    @app.middleware("http")
    async def timing(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Latency-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        response.headers["X-Served-By"] = "docpilot"
        return response

    app.include_router(router)

    @app.get("/")
    def root() -> dict:
        return {
            "name": "DocPilot API",
            "status": "ok",
            "docs": "/docs",
            "health": "/api/health",
            "endpoints": [
                "POST /api/query",
                "POST /api/query/stream",
                "GET /api/documents",
                "GET /api/traces",
                "GET /api/eval/latest",
            ],
        }

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
        logger.exception("unhandled error on %s", request.url.path)
        state = getattr(app.state, "docpilot", None)
        if state:
            state.metrics.errors += 1
        return JSONResponse(status_code=500, content={"detail": "internal error", "error": type(exc).__name__})

    return app


app = create_app()
