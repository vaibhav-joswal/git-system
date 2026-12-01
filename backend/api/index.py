"""Vercel Python entrypoint (serverless deployment of the same FastAPI app).

The container deploy in `Dockerfile` is the primary target — a long-lived process with a warm
index. This module exists so the API can also run as a single Vercel function, which is what the
public demo uses: no server to keep alive, same code, same evaluation.

Two adjustments are required on a serverless filesystem:

* the filesystem is read-only except ``/tmp``, so the index cache and trace files are redirected;
* the index is rebuilt on a cold start (~5 s) because nothing persists between invocations.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("INDEX_DIR", "/tmp/docpilot-index")
os.environ.setdefault("TRACE_DIR", "/tmp/docpilot-traces")
os.environ.setdefault("CORPUS_DIR", str(ROOT / "data" / "corpus"))
os.environ.setdefault("GOLDEN_PATH", str(ROOT / "evals" / "golden.jsonl"))
os.environ.setdefault("EVAL_RESULTS_PATH", str(ROOT / "evals" / "results" / "latest.json"))

from app.main import app  # noqa: E402  (import after the environment is set up)

__all__ = ["app"]
