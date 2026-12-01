"""Agent tools.

Each tool is a small, individually testable function with a JSON-serialisable return
value and a human-readable summary — the UI renders the summary in the agent trace,
so a reviewer can see exactly what the agent did and why.

Tools
-----
``search_docs``    hybrid retrieval (the only tool that can cite documents)
``sql_tables``     read-only SQL over tables extracted from the corpus
``calculator``     sandboxed arithmetic for unit/percentage questions
``rewrite_query``  acronym expansion + keyword reformulation for a second pass
"""

from __future__ import annotations

import ast
import operator
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from .index import ScoredChunk
from .llm import Passage
from .rewrite import expand_query, rewrite_variants
from .tokenize import query_terms

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic without ``eval`` (AST whitelist only)."""
    node = ast.parse(expression.replace("^", "**"), mode="eval")

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN_OPS:
            return _BIN_OPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY_OPS:
            return _UNARY_OPS[type(n.op)](_eval(n.operand))
        raise ValueError(f"unsupported expression element: {type(n).__name__}")

    return _eval(node)


@dataclass
class ToolResult:
    name: str
    ok: bool
    summary: str
    payload: dict[str, Any]
    latency_ms: float

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "ok": self.ok,
            "summary": self.summary,
            "payload": self.payload,
            "latency_ms": round(self.latency_ms, 2),
        }


def search_docs(retriever, query: str, *, mode: str | None = None, k: int = 6) -> ToolResult:
    started = time.perf_counter()
    result = retriever.search(query, mode=mode, k=k)
    top = result.results[0] if result.results else None
    summary = (
        f"retrieved {len(result.results)} passages"
        + (f" — best: {top.chunk.title} › {top.chunk.section}" if top else " — no match")
    )
    return ToolResult(
        name="search_docs",
        ok=bool(result.results),
        summary=summary,
        payload={
            "query": query,
            "expanded_query": result.expanded_query,
            "expansions": result.expansions,
            "confidence": round(result.confidence, 4),
            "timings_ms": {k2: round(v, 2) for k2, v in result.timings_ms.items()},
            "results": result.results,
            "scores": [r.score for r in result.results],
        },
        latency_ms=(time.perf_counter() - started) * 1000,
    )


def sql_tables(store, query: str, *, terms: list[str] | None = None) -> ToolResult:
    started = time.perf_counter()
    terms = terms or query_terms(query)
    sql, rows = store.sql_for_terms(terms)
    hits = store.lookup(terms)
    summary = (
        f"scanned {len(store.tables)} extracted tables; {len(hits)} row(s) matched"
        if hits
        else f"scanned {len(store.tables)} extracted tables; no row matched"
    )
    return ToolResult(
        name="sql_tables",
        ok=bool(hits),
        summary=summary,
        payload={"sql": sql, "rows": rows[:5], "hits": [h.to_dict() for h in hits], "passages": store.as_passages(hits)},
        latency_ms=(time.perf_counter() - started) * 1000,
    )


_ARITH = re.compile(
    r"[-+(]?\d+(?:\.\d+)?(?:\s*(?:\+|-|\*|/|\^|%)\s*\d+(?:\.\d+)?)+"
)


def calculator(query: str) -> ToolResult:
    started = time.perf_counter()
    expression = _extract_expression(query)
    if not expression:
        return ToolResult(
            name="calculator",
            ok=False,
            summary="no arithmetic expression found in the question",
            payload={},
            latency_ms=(time.perf_counter() - started) * 1000,
        )
    try:
        value = safe_eval(expression)
        return ToolResult(
            name="calculator",
            ok=True,
            summary=f"{expression} = {value:g}",
            payload={"expression": expression, "value": value},
            latency_ms=(time.perf_counter() - started) * 1000,
        )
    except Exception as exc:
        return ToolResult(
            name="calculator",
            ok=False,
            summary=f"could not evaluate {expression!r}: {exc}",
            payload={"expression": expression},
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def _extract_expression(query: str) -> str | None:
    cleaned = query.replace(",", "")
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*percent\s+of\s+(\d+(?:\.\d+)?)", r"\1/100*\2", cleaned, flags=re.I)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s+times\s+(\d+(?:\.\d+)?)", r"\1*\2", cleaned, flags=re.I)
    match = _ARITH.search(cleaned)
    if not match:
        return None
    return match.group(0).strip()


def rewrite_query(query: str) -> ToolResult:
    started = time.perf_counter()
    expanded, applied = expand_query(query)
    variants = rewrite_variants(query)
    return ToolResult(
        name="rewrite_query",
        ok=True,
        summary=(f"expanded {len(applied)} acronym(s)" if applied else "no acronym expansion needed")
        + f"; {len(variants)} variant(s)",
        payload={"expanded": expanded, "applied": applied, "variants": variants},
        latency_ms=(time.perf_counter() - started) * 1000,
    )


def to_passages(results: list[ScoredChunk], *, start_index: int = 1) -> list[Passage]:
    passages: list[Passage] = []
    for i, res in enumerate(results, start=start_index):
        passages.append(
            Passage(
                id=i,
                text=res.chunk.text,
                title=res.chunk.title,
                section=res.chunk.section,
                rel_path=res.chunk.rel_path,
                url=res.chunk.url,
                score=res.score,
                stage=res.stage,
            )
        )
    return passages
