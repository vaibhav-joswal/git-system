"""The agent loop — a hand-written state machine, not a framework.

Why not LangGraph: the loop is four decisions (plan, search, verify, answer) and
hand-writing it keeps every transition traceable and testable in ~300 lines. The same
graph shape maps 1:1 onto a LangGraph ``StateGraph`` if it ever needs to be ported, and
``docs/architecture.md`` shows that mapping.

    guard_input ─▶ cache_lookup ─▶ plan ─▶ [search_docs | sql_tables | calculator | rewrite]
                                     ▲                  │
                                     └── insufficient ──┘   (bounded by max_agent_steps)
                                                        │
                                        evaluate ─▶ compose ─▶ verify ─▶ cache_store

The agent is allowed to say "I don't know": if verified evidence is weak, or the model
refuses, the response is a refusal with the closest pages attached — never a guess.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import Settings
from .cache import SemanticCache
from .guardrails import enforce_citations, redact, scan_input, scan_passages
from .index import ScoredChunk
from .llm import AnswerDraft, Passage, build_composer, estimate_cost
from .refusal import gate as refusal_gate
from .rerank import evidence_confidence
from .rewrite import expand_query
from .router import route
from .tables import TableStore
from .tokenize import approx_tokens, query_terms
from .tools import calculator, search_docs, sql_tables, to_passages
from .tracing import LangfuseExporter, Tracer

_TABLE_HINT = re.compile(
    r"\b(default|defaults|maximum|minimum|limit|limits|allowed|allowable|values?|table|options?|"
    r"field|fields|settings?|range|threshold)\b",
    re.I,
)
_COMPARE = re.compile(r"\b(?:compare|difference between|versus|vs\.?|and)\b", re.I)


@dataclass
class AgentStep:
    index: int
    name: str
    label: str
    status: str
    duration_ms: float
    summary: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "label": self.label,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 2),
            "summary": self.summary,
            "detail": self.detail,
        }


@dataclass
class AgentAnswer:
    answer: str
    refused: bool
    blocked: bool
    confidence: float
    passages: list[dict]
    steps: list[AgentStep]
    guardrails: dict
    routing: dict
    telemetry: dict
    citations: dict
    cache: dict
    trace_id: str
    retrieval_mode: str
    latency_ms: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    model: str
    provider: str
    suggested: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "refused": self.refused,
            "blocked": self.blocked,
            "confidence": round(self.confidence, 4),
            "passages": self.passages,
            "steps": [s.to_dict() for s in self.steps],
            "guardrails": self.guardrails,
            "routing": self.routing,
            "telemetry": self.telemetry,
            "citations": self.citations,
            "cache": self.cache,
            "trace_id": self.trace_id,
            "retrieval_mode": self.retrieval_mode,
            "latency_ms": round(self.latency_ms, 1),
            "cost_usd": round(self.cost_usd, 6),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "model": self.model,
            "provider": self.provider,
            "suggested": self.suggested,
        }


class DocPilotAgent:
    def __init__(
        self,
        *,
        retriever,
        settings: Settings,
        table_store: TableStore | None = None,
        cache: SemanticCache | None = None,
        tracer: Tracer | None = None,
        langfuse: LangfuseExporter | None = None,
    ) -> None:
        self.retriever = retriever
        self.settings = settings
        self.tables = table_store or TableStore(retriever.tables)
        self.cache = cache or SemanticCache(
            threshold=settings.semantic_cache_threshold, max_size=settings.semantic_cache_size
        )
        self.tracer = tracer or Tracer()
        self.langfuse = langfuse or LangfuseExporter(public_key="", secret_key="", host="")
        self.composer = build_composer(settings, retriever.bm25)

    # ------------------------------------------------------------------ utils
    def _embed(self, text: str) -> np.ndarray:
        return self.retriever.encoder.encode([text])[0]

    def _scope(self, mode: str, k: int) -> str:
        return f"{self.settings.fingerprint}|{mode}|{k}"

    def plan(self, query: str) -> dict:
        """Decide which tools the turn needs. Pure function of the query — cheap and testable."""
        subqueries: list[str] = []
        low = query.lower()
        if _COMPARE.search(query) and len(query.split()) > 6:
            parts = re.split(r"\b(?:compare|difference between|versus|vs\.?|and)\b", low, maxsplit=1)
            if len(parts) == 2 and all(len(p.split()) >= 2 for p in parts):
                subqueries = [p.strip(" ?.,") for p in parts]
        questions = [q.strip() for q in re.split(r"\?+", query) if len(q.split()) > 2]
        if len(questions) >= 2:
            subqueries = [q.strip(" .,") for q in questions[:3]]
        needs_tables = bool(_TABLE_HINT.search(query))
        needs_calc = bool(re.search(r"\d[\d\s.,]*\s*(\+|-|\*|/|%|percent of|times)\s*\d", query))
        return {
            "subqueries": subqueries or [query],
            "multi_hop": len(subqueries) > 1,
            "needs_tables": needs_tables,
            "needs_calculator": needs_calc,
            "expanded": expand_query(query)[0],
        }

    # ----------------------------------------------------------------- answer
    def answer(
        self,
        query: str,
        *,
        mode: str | None = None,
        k: int | None = None,
        use_cache: bool = True,
        on_step=None,
    ) -> AgentAnswer:
        started = time.perf_counter()
        mode = mode or self.settings.retrieval_mode
        k = k or self.settings.top_k
        steps: list[AgentStep] = []
        trace = self.tracer.start("docpilot.query", query)
        scope = self._scope(mode, k)

        def add_step(name: str, label: str, status: str, dur: float, summary: str, detail: dict | None = None) -> None:
            steps.append(
                AgentStep(
                    index=len(steps) + 1,
                    name=name,
                    label=label,
                    status=status,
                    duration_ms=dur,
                    summary=summary,
                    detail=detail or {},
                )
            )
            if on_step is not None:
                try:
                    on_step(steps[-1])
                except Exception:
                    pass

        # 1. input guard -----------------------------------------------------
        span = trace.span("guard_input")
        verdict = scan_input(query) if self.settings.guardrails_enabled else None
        blocked = bool(verdict and verdict.blocked)
        span.end = time.perf_counter()
        span.attributes = verdict.to_dict() if verdict else {"disabled": True}
        add_step(
            "guard_input",
            "Prompt-injection scan",
            "blocked" if blocked else "ok",
            span.duration_ms,
            (
                f"blocked by rule '{verdict.rule}'" if blocked else "no injection pattern matched"
            )
            if verdict
            else "guardrails disabled",
            {"verdict": verdict.to_dict() if verdict else {}},
        )

        if blocked:
            return self._blocked_answer(query, steps, trace, verdict, started, mode)

        # 2. semantic cache --------------------------------------------------
        query_vec = self._embed(query)
        span = trace.span("cache_lookup")
        cached, similarity = (None, 0.0)
        if self.settings.semantic_cache_enabled and use_cache:
            cached, similarity = self.cache.get(query, query_vec, scope)
        span.end = time.perf_counter()
        span.attributes = {"hit": bool(cached), "similarity": round(similarity, 4)}
        add_step(
            "cache_lookup",
            "Semantic cache",
            "hit" if cached else "miss",
            span.duration_ms,
            (
                f"hit at cosine {similarity:.3f} — {self.cache.threshold} threshold"
                if cached
                else f"miss (closest {similarity:.3f} < {self.cache.threshold})"
            ),
            {"similarity": similarity},
        )
        if cached:
            payload = dict(cached)
            payload["cache"] = {**self.cache.stats(), "hit": True, "similarity": round(similarity, 4), "query": query}
            payload["steps"] = [s.to_dict() for s in steps] + payload.get("steps", [])[:0]
            payload["trace_id"] = trace.trace_id
            payload["telemetry"] = {
                **payload.get("telemetry", {}),
                "cache_hit": True,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "savings_ms": round(float(cached.get("latency_ms", 0.0)), 1),
            }
            self.tracer.finish(trace)
            return AgentAnswer(**{**_answer_kwargs(payload), "steps": steps})

        # 3. plan ------------------------------------------------------------
        span = trace.span("plan")
        plan = self.plan(query)
        span.end = time.perf_counter()
        span.attributes = {key: plan[key] for key in ("multi_hop", "needs_tables", "needs_calculator")}
        add_step(
            "plan",
            "Tool planning",
            "ok",
            span.duration_ms,
            (
                f"{len(plan['subqueries'])} sub-query(s); "
                f"tables={'yes' if plan['needs_tables'] else 'no'}; "
                f"calculator={'yes' if plan['needs_calculator'] else 'no'}"
            ),
            {"subqueries": plan["subqueries"]},
        )

        # 4. retrieval (bounded tool loop) -----------------------------------
        results: list[ScoredChunk] = []
        retrieved_any = False
        max_steps = max(1, self.settings.max_agent_steps)
        passes = 0
        for sub in plan["subqueries"][:max_steps]:
            passes += 1
            tool = search_docs(self.retriever, sub, mode=mode, k=max(k, 6))
            trace.spans.append(
                _tool_span(tool.name, tool.latency_ms, {"query": sub, **tool.payload.get("timings_ms", {})})
            )
            add_step(
                "search_docs",
                "Hybrid search" if mode == "hybrid_rerank" else f"{mode} search",
                "ok" if tool.ok else "empty",
                tool.latency_ms,
                tool.summary,
                {
                    "query": sub,
                    "expanded_query": tool.payload.get("expanded_query"),
                    "expansions": tool.payload.get("expansions", []),
                    "timings_ms": tool.payload.get("timings_ms", {}),
                    "confidence": tool.payload.get("confidence"),
                },
            )
            if tool.payload["results"]:
                retrieved_any = True
                results.extend(tool.payload["results"])

        # second pass: rewrite and search wider when evidence is thin
        confidence = evidence_confidence(results)
        if retrieved_any and confidence < self.settings.min_evidence_score and passes < max_steps:
            rewrite = _rewrite_tool(query)
            span_rewrite = trace.span("rewrite_query")
            span_rewrite.end = time.perf_counter()
            span_rewrite.attributes = {"variants": rewrite.payload["variants"][:2]}
            add_step(
                "rewrite_query",
                "Query rewrite",
                "ok",
                span_rewrite.duration_ms,
                f"thin evidence (confidence {confidence:.2f}) → retrying with {len(rewrite.payload['variants'])} variant(s)",
                {"variants": rewrite.payload["variants"][:2]},
            )
            wider = search_docs(self.retriever, rewrite.payload["variants"][-1], mode=mode, k=max(k, 8))
            add_step(
                "search_docs",
                "Widened search",
                "ok" if wider.ok else "empty",
                wider.latency_ms,
                wider.summary,
                {"query": rewrite.payload["variants"][-1]},
            )
            if wider.payload["results"]:
                results.extend(wider.payload["results"])

        merged = _merge_results(results, k=max(k * 2, k))
        confidence = evidence_confidence(merged)

        # optional table tool
        table_passages: list[dict] = []
        if plan["needs_tables"] and self.tables.tables:
            table_tool = sql_tables(self.tables, query, terms=query_terms(plan["expanded"]))
            add_step(
                "sql_tables",
                "SQL over extracted tables",
                "ok" if table_tool.ok else "empty",
                table_tool.latency_ms,
                table_tool.summary,
                {"sql": table_tool.payload["sql"], "rows": table_tool.payload["rows"][:3]},
            )
            table_passages = table_tool.payload.get("passages", [])

        if plan["needs_calculator"]:
            calc = calculator(query)
            add_step(
                "calculator",
                "Calculator",
                "ok" if calc.ok else "skipped",
                calc.latency_ms,
                calc.summary,
                {"expression": calc.payload.get("expression"), "value": calc.payload.get("value")},
            )

        # 5. routing ---------------------------------------------------------
        span = trace.span("route")
        decision = route(
            query,
            confidence=confidence,
            score_mass=np.asarray([r.score for r in merged], dtype=np.float32),
            cheap_model=self.settings.model_cheap if self.settings.llm_is_hosted else "offline-extractive",
            strong_model=self.settings.model_strong if self.settings.llm_is_hosted else "offline-extractive",
        )
        span.end = time.perf_counter()
        span.attributes = decision.to_dict()
        add_step(
            "route",
            "Model routing",
            "ok",
            span.duration_ms,
            f"{decision.tier} tier · difficulty {decision.difficulty:.2f} → {decision.model}",
            decision.to_dict(),
        )

        # 6. compose ---------------------------------------------------------
        passages: list[Passage] = to_passages(merged, start_index=1)
        for extra in table_passages:
            passages.append(
                Passage(
                    id=len(passages) + 1,
                    text=extra["text"],
                    title=extra.get("title", ""),
                    section=extra.get("section", ""),
                    rel_path=extra.get("rel_path", ""),
                    url=extra.get("url", ""),
                    score=float(extra.get("score", 0.3)),
                    stage="table",
                )
            )
        passage_dicts, injection_notes = scan_passages([p.to_dict() for p in passages])
        quarantine = {p["rel_path"] for p in passage_dicts if p.get("quarantined")}
        for p in passages:
            p.quarantined = p.rel_path in quarantine

        composer = self.composer
        model = decision.model
        if self.settings.llm_is_hosted and decision.tier == "strong":
            composer = build_composer(self.settings, self.retriever.bm25, model=self.settings.model_strong)

        span = trace.span("compose")
        draft: AnswerDraft = composer.compose(
            query, passages, min_evidence=self.settings.min_evidence_score
        )
        span.end = time.perf_counter()
        span.attributes = {
            "model": draft.model,
            "prompt_tokens": draft.prompt_tokens,
            "completion_tokens": draft.completion_tokens,
            "refused": draft.refused,
        }
        add_step(
            "compose",
            "Grounded synthesis",
            "ok",
            span.duration_ms,
            f"{draft.model} · {draft.prompt_tokens} in / {draft.completion_tokens} out tokens",
            {"model": draft.model, "notes": draft.notes},
        )

        # 7. verify ----------------------------------------------------------
        span = trace.span("verify")
        allowed = {p.id for p in passages}
        text = draft.text
        notes = list(draft.notes) + injection_notes
        citation_stats: dict[str, Any] = {}
        if self.settings.require_citations and not draft.refused:
            text, citation_stats = enforce_citations(text, allowed)
        pii_counts: dict[str, int] = {}
        if self.settings.redact_pii:
            text, pii_counts = redact(text)
        span.end = time.perf_counter()
        span.attributes = {"citation": citation_stats, "pii": pii_counts}
        add_step(
            "verify",
            "Citation + PII check",
            "ok" if not citation_stats.get("invalid_citations") else "warn",
            span.duration_ms,
            (
                f"{citation_stats.get('supported', 0)}/{citation_stats.get('sentences', 0)} sentences cited; "
                f"{sum(pii_counts.values())} PII span(s) redacted"
            ),
            {"citation": citation_stats, "pii": pii_counts},
        )

        # Evidence gate: weak retrieval or weak sentence support means we say "I don't know".
        evidence_gate = refusal_gate(
            query,
            passage_dicts,
            confidence,
            idf=self.retriever.bm25.idf,
            min_confidence=self.settings.refusal_confidence,
            min_sentence_coverage=self.settings.refusal_sentence_coverage,
            gray_sentence_coverage=self.settings.refusal_gray_sentence_coverage,
            min_passage_coverage=self.settings.refusal_passage_coverage,
        )
        if evidence_gate.refuse and not draft.refused:
            draft.refused = True
            draft.text = (
                "I don't know. The retrieved passages don't support an answer to this — "
                + "; ".join(evidence_gate.reasons)
                + (
                    f"\n\nClosest page: **{passages[0].title}**"
                    + (f" › {passages[0].section}" if passages[0].section else "")
                    + f" — [1]({passages[0].url})"
                    if passages
                    else ""
                )
            )
            text = draft.text
        refused = draft.refused
        latency_ms = (time.perf_counter() - started) * 1000
        cost = estimate_cost(draft.model, draft.prompt_tokens, draft.completion_tokens) if self.settings.llm_is_hosted else 0.0

        answer = AgentAnswer(
            answer=text,
            refused=refused,
            blocked=False,
            confidence=confidence,
            passages=[p.to_dict() for p in passages],
            steps=steps,
            guardrails={
                "input": verdict.to_dict() if verdict else {},
                "evidence": evidence_gate.as_dict(),
                "output": {"citation": citation_stats, "pii_redactions": pii_counts, "document_injections": injection_notes},
            },
            routing=decision.to_dict(),
            telemetry={
                "latency_ms": round(latency_ms, 1),
                "cache_hit": False,
                "retrieval_ms": round(sum(s.duration_ms for s in steps if s.name in {"search_docs", "rewrite_query", "sql_tables"}), 2),
                "cost_usd": round(cost, 6),
                "prompt_tokens": draft.prompt_tokens,
                "completion_tokens": draft.completion_tokens,
                "mode": mode,
            },
            citations=citation_stats,
            cache={**self.cache.stats(), "hit": False, "similarity": round(similarity, 4)},
            trace_id=trace.trace_id,
            retrieval_mode=mode,
            latency_ms=latency_ms,
            cost_usd=cost,
            prompt_tokens=draft.prompt_tokens,
            completion_tokens=draft.completion_tokens,
            model=draft.model,
            provider=draft.provider,
            suggested=[_suggestion(p) for p in passages[:3]],
        )

        payload = answer.to_dict()
        if self.settings.semantic_cache_enabled:
            self.cache.put(query, query_vec, scope, payload)
        trace.metadata = {
            "model": answer.model,
            "latency_ms": answer.telemetry["latency_ms"],
            "cost_usd": answer.cost_usd,
            "refused": answer.refused,
            "confidence": answer.confidence,
            "mode": mode,
            "passages": [p.get("rel_path") for p in answer.passages],
        }
        finished = self.tracer.finish(trace)
        self.langfuse.export(finished)
        return answer

    # --------------------------------------------------------------- helpers
    def _blocked_answer(self, query, steps, trace, verdict, started, mode) -> AgentAnswer:
        text = (
            "I can't help with that request. It matched a prompt-injection / jailbreak pattern "
            f"(`{verdict.rule}`), so I stopped before retrieving or calling a model."
        )
        latency_ms = (time.perf_counter() - started) * 1000
        trace.metadata = {"blocked": True, "rule": verdict.rule}
        trace.spans.append(_tool_span("guard_block", latency_ms, verdict.to_dict()))
        self.tracer.finish(trace)
        return AgentAnswer(
            answer=text,
            refused=True,
            blocked=True,
            confidence=0.0,
            passages=[],
            steps=steps,
            guardrails={"input": verdict.to_dict(), "output": {}},
            routing={},
            telemetry={"latency_ms": round(latency_ms, 1), "cache_hit": False, "cost_usd": 0.0},
            citations={},
            cache={**self.cache.stats()},
            trace_id=trace.trace_id,
            retrieval_mode=mode,
            latency_ms=latency_ms,
            cost_usd=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            model="blocked",
            provider="guardrail",
        )


def _answer_kwargs(payload: dict) -> dict:
    allowed = {
        "answer",
        "refused",
        "blocked",
        "confidence",
        "passages",
        "guardrails",
        "routing",
        "telemetry",
        "citations",
        "cache",
        "trace_id",
        "retrieval_mode",
        "latency_ms",
        "cost_usd",
        "prompt_tokens",
        "completion_tokens",
        "model",
        "provider",
        "suggested",
    }
    return {k: v for k, v in payload.items() if k in allowed}


def _merge_results(results: list[ScoredChunk], *, k: int) -> list[ScoredChunk]:
    best: dict[str, ScoredChunk] = {}
    for res in results:
        existing = best.get(res.chunk.chunk_id)
        if existing is None or res.score > existing.score:
            best[res.chunk.chunk_id] = res
    ordered = sorted(best.values(), key=lambda r: -r.score)[:k]
    return ordered


def _suggestion(passage: Passage) -> str:
    base = passage.title or passage.rel_path
    return f"{base} › {passage.section}" if passage.section else base


def _tool_span(name: str, duration_ms: float, attributes: dict):
    from .tracing import Span

    now = time.perf_counter()
    return Span(name=name, start=now - duration_ms / 1000, end=now, attributes=attributes)


def _rewrite_tool(query: str):
    from .tools import rewrite_query as _rq

    return _rq(query)
