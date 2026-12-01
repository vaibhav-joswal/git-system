"""Build (or refresh) the retrieval index from the corpus on disk.

    python -m scripts.build_index                    # default: structure-aware chunks
    python -m scripts.build_index --strategy fixed   # ablation / comparison builds
    python -m scripts.build_index --check            # exit 1 if the index is stale

The index is a single ``.npz`` + ``.json`` pair: BM25 postings, dense vectors, chunk
metadata and tables. Rebuilding 397 documents takes ~4 seconds, so the container does it at
boot and CI does it on every run — there is no separate "index service" to drift.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.rag.retrieve import Retriever  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="build the DocPilot retrieval index")
    parser.add_argument("--strategy", default=None, choices=["fixed", "sentence", "structure"])
    parser.add_argument("--chunk-chars", type=int, default=None)
    parser.add_argument("--no-header", action="store_true", help="ablation: drop section headers from indexed text")
    parser.add_argument("--check", action="store_true", help="report status without rebuilding")
    parser.add_argument(
        "--stamp",
        action="store_true",
        help="drop a .baked stamp in the index dir (deploy builds use this to prove the artifact shipped)",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.strategy:
        settings.chunk_strategy = args.strategy
    if args.chunk_chars:
        settings.chunk_chars = args.chunk_chars

    if args.check:
        meta_path = settings.index_dir / "meta.json"
        if not meta_path.exists():
            print(f"stale: no index at {settings.index_dir}")
            return 1
        meta = json.loads(meta_path.read_text())
        print(json.dumps(meta, indent=2)[:800])
        return 0

    started = time.perf_counter()
    retriever = Retriever.build(settings, strategy=settings.chunk_strategy, with_header=not args.no_header)
    elapsed = time.perf_counter() - started

    print(
        f"built in {elapsed:.1f}s → {len(retriever.chunks):,} chunks "
        f"from {len(retriever.docs):,} documents "
        f"({settings.chunk_strategy}, {settings.chunk_chars} chars, {len(retriever.tables)} tables)"
    )
    # Write the artifacts, not just the report: this is what a deploy build needs, since
    # nothing built here survives unless it lands on disk inside the function bundle.
    index_dir = Path(settings.index_dir)
    retriever.save(index_dir)
    print(f"saved {index_dir}")

    if args.stamp:
        stamp = index_dir / ".baked"
        stamp.write_text(f"built {int(time.time())}\n", encoding="utf-8")
        print(f"stamped {stamp}")
    print(f"index dir: {settings.index_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
