"""Vercel Python entrypoint (serverless deployment of the same FastAPI app).

The container deploy in `Dockerfile` is the primary target — a long-lived process with a warm
index. This module exists so the API can also run as a single Vercel function, which is what the
public demo uses: no server to keep alive, same code, same evaluation.

Serverless adjustments:

* the index is built at deploy time and ships inside the function bundle, so a cold start loads
  it (~0.3 s) instead of rebuilding it (~8 s); if no bundled index is present it is built into
  ``/tmp``, the only writable path;
* trace files are likewise redirected to ``/tmp``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# If the deploy baked an index into the bundle (see the project's build command), read it —
# loading takes ~0.3 s instead of the ~8 s a fresh build costs on a cold start. Otherwise fall
# back to building one in the only writable place a serverless container has.
if not (ROOT / "data" / "index" / "meta.json").exists():
    os.environ.setdefault("INDEX_DIR", "/tmp/docpilot-index")
os.environ.setdefault("TRACE_DIR", "/tmp/docpilot-traces")
os.environ.setdefault("CORPUS_DIR", str(ROOT / "data" / "corpus"))
os.environ.setdefault("GOLDEN_PATH", str(ROOT / "evals" / "golden.jsonl"))
os.environ.setdefault("EVAL_RESULTS_PATH", str(ROOT / "evals" / "results" / "latest.json"))

from app.main import app  # noqa: E402  (import after the environment is set up)

__all__ = ["app"]
