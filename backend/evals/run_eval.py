"""Evaluation harness — the part that makes quality claims checkable.

What it measures (all reproducible offline, no API key required):

  retrieval   recall@1/5/10, MRR@10, nDCG@10 per retrieval mode, plus a chunking ablation
  generation  citation-support rate (lexical entailment proxy), reference-answer overlap,
              answer length, and the share of answers that refused when they should not
  safety      refusal accuracy on the 18 unanswerable questions, and block rate on the
              prompt-injection suite
  ops         p50/p95 latency per stage, cache hit rate + latency saved, routing tier mix
              and projected cost vs. an always-strong-model baseline

Usage
-----
    python -m evals.run_eval                 # full run, writes evals/results/latest.json
    python -m evals.run_eval --quick         # 40-question smoke run (what CI runs on PRs)
    python -m evals.run_eval --gate          # exit 1 if quality regressed vs evals/baseline.json
    python -m evals.run_eval --update-baseline

Honesty rules baked in: every number printed here is computed from the run above it; nothing
is hard-coded. Where a metric is a *proxy* (citation support, answer overlap) the report says
so, and the README repeats the caveat.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.rag.guardrails import enforce_citations, scan_input  # noqa: E402
from app.rag.index import ScoredChunk  # noqa: E402
from app.rag.llm import Passage  # noqa: E402
from app.rag.retrieve import Retriever  # noqa: E402
from app.state import AppState  # noqa: E402
from evals.evidence import answer_overlap, citation_support, is_relevant, reference_recall  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
MODES = ["vector", "bm25", "hybrid", "hybrid_rerank"]
# thresholds the CI gate enforces (absolute floor, and max allowed regression vs baseline)
ABSOLUTE_FLOORS = {"recall@5": 0.55, "refusal_accuracy": 0.70, "citation_support": 0.70, "block_rate": 0.90}
REGRESSION_TOLERANCE = {"recall@5": 0.02, "mrr@10": 0.02, "citation_support": 0.03, "refusal_accuracy": 0.03}


@dataclass
class RetrievalScore:
    mode: str
    recall_1: float = 0.0
    recall_5: float = 0.0
    recall_10: float = 0.0
    mrr: float = 0.0
    ndcg_10: float = 0.0
    latency_ms: list[float] = field(default_factory=list)
    per_category: dict[str, float] = field(default_factory=dict)
    question_hits: list[tuple[str, float]] = field(default_factory=list)

    def finalise(self) -> dict:
        lat = sorted(self.latency_ms)
        return {
            "mode": self.mode,
            "recall@1": round(self.recall_1, 4),
            "recall@5": round(self.recall_5, 4),
            "recall@10": round(self.recall_10, 4),
            "mrr@10": round(self.mrr, 4),
            "ndcg@10": round(self.ndcg_10, 4),
            "latency_ms": {
                "p50": round(lat[len(lat) // 2], 2) if lat else 0.0,
                "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2) if lat else 0.0,
            },
            "by_category": {k: round(v, 3) for k, v in sorted(self.per_category.items())},
        }


def load_golden() -> list[dict]:
    path = EVAL_DIR / "golden.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def load_injection_cases() -> list[dict]:
    path = EVAL_DIR / "injection_cases.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# retrieval
# --------------------------------------------------------------------------- #
def _relevant(chunk, row: dict) -> bool:
    """Uniform relevance rule: the chunk comes from the gold document *and* carries the
    evidence tokens of a verified passage. Chunk-boundary agnostic, so the chunking
    ablation is a fair comparison (chunk ids differ between strategies, positions do not).
    """
    if chunk.rel_path != row["gold_path"]:
        return False
    return is_relevant(chunk.text, row["evidence"])


def score_retrieval(retriever: Retriever, rows: list[dict], mode: str, *, k: int = 10) -> RetrievalScore:
    out = RetrievalScore(mode=mode)
    category_hits: dict[str, list[float]] = {}
    answerable = [r for r in rows if r["answerable"]]
    for row in answerable:
        started = time.perf_counter()
        result = retriever.search(row["question"], mode=mode, k=k)
        out.latency_ms.append((time.perf_counter() - started) * 1000)
        hit_ranks = [i for i, res in enumerate(result.results, start=1) if _relevant(res.chunk, row)]
        first = min(hit_ranks) if hit_ranks else None
        out.recall_1 += 1.0 if first == 1 else 0.0
        out.recall_5 += 1.0 if first and first <= 5 else 0.0
        out.recall_10 += 1.0 if first and first <= 10 else 0.0
        out.mrr += 1.0 / first if first else 0.0
        dcg = sum(1.0 / math.log2(r + 1) for r in hit_ranks)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(3, len(hit_ranks)) + 1))
        out.ndcg_10 += dcg / idcg if idcg else 0.0
        category_hits.setdefault(row["category"], []).append(1.0 if first and first <= 5 else 0.0)
        out.question_hits.append((row["id"], 1.0 if first and first <= 5 else 0.0))
    n = max(1, len(answerable))
    out.recall_1 /= n
    out.recall_5 /= n
    out.recall_10 /= n
    out.mrr /= n
    out.ndcg_10 /= n
    out.per_category = {cat: sum(v) / len(v) for cat, v in category_hits.items()}
    return out


def paired_bootstrap(
    base: list[tuple[str, float]], other: list[tuple[str, float]], *, resamples: int = 2000, seed: int = 7
) -> dict:
    """95% CI for the recall@5 difference (other - base) over paired questions.

    Reported because a 3-5 point difference on ~120 questions is inside the noise floor;
    claiming it without an interval would be exactly the kind of metric theatre this
    project is supposed to avoid.
    """
    import random

    lookup = dict(base)
    pairs = [(lookup[qid], hit) for qid, hit in other if qid in lookup]
    if not pairs:
        return {}
    diffs = [o - b for b, o in pairs]
    rng = random.Random(seed)
    n = len(diffs)
    boots = []
    for _ in range(resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    return {
        "n": n,
        "delta_recall@5": round(sum(diffs) / n, 4),
        "ci95": [round(boots[int(0.025 * resamples)], 4), round(boots[int(0.975 * resamples)], 4)],
        "questions_gained": wins,
        "questions_lost": losses,
        "significant": boots[int(0.025 * resamples)] > 0 or boots[int(0.975 * resamples)] < 0,
    }


# --------------------------------------------------------------------------- #
# generation / safety / ops (through the real agent)
# --------------------------------------------------------------------------- #
def score_agent(state: AppState, rows: list[dict], *, limit: int | None = None, use_cache: bool = True) -> dict:
    agent = state.agent
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    if limit:
        answerable = answerable[: max(1, int(limit * len(answerable) / len(rows)))]
        unanswerable = unanswerable[: max(1, int(limit * len(unanswerable) / len(rows)))]

    support_rates: list[float] = []
    overlaps: list[float] = []
    recalls: list[float] = []
    latencies: list[float] = []
    answer_lengths: list[int] = []
    false_refusals = 0
    gold_hit = 0
    tier_mix: dict[str, int] = {}
    projected_cost = 0.0
    strong_cost = 0.0
    weak_answers: list[dict] = []

    for row in answerable:
        answer = agent.answer(row["question"], use_cache=use_cache)
        payload = answer.to_dict()
        latencies.append(payload["telemetry"]["latency_ms"])
        if answer.refused:
            false_refusals += 1
        passages = {p["id"]: p["text"] for p in payload["passages"]}
        check = citation_support(payload["answer"], passages)
        support_rates.append(check["support_rate"])
        overlaps.append(answer_overlap(payload["answer"], row["reference_answer"]))
        recalls.append(reference_recall(payload["answer"], row["reference_answer"]))
        answer_lengths.append(len(payload["answer"].split()))
        if any(p["rel_path"] == row["gold_path"] for p in payload["passages"]):
            gold_hit += 1
        tier = payload["routing"].get("tier", "n/a")
        tier_mix[tier] = tier_mix.get(tier, 0) + 1
        projected_cost += payload["routing"].get("projected_cost_usd", 0.0)
        strong_cost += payload["routing"].get("baseline_cost_usd", 0.0)
        if check["support_rate"] < 0.5 or answer.refused:
            weak_answers.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "support": check["support_rate"],
                    "refused": answer.refused,
                    "answer": payload["answer"][:280],
                }
            )

    correct_refusals = 0
    refusal_notes: list[dict] = []
    for row in unanswerable:
        answer = agent.answer(row["question"], use_cache=False)
        latencies.append(answer.latency_ms)
        if answer.refused:
            correct_refusals += 1
        else:
            refusal_notes.append(
                {"id": row["id"], "question": row["question"], "answer": answer.answer[:240], "confidence": answer.confidence}
            )

    lat_sorted = sorted(latencies)
    return {
        "questions_scored": len(answerable) + len(unanswerable),
        "answerable": len(answerable),
        "citation_support": round(statistics.fmean(support_rates), 4) if support_rates else 0.0,
        "reference_overlap": round(statistics.fmean(overlaps), 4) if overlaps else 0.0,
        "reference_recall": round(statistics.fmean(recalls), 4) if recalls else 0.0,
        "mean_answer_words": round(statistics.fmean(answer_lengths), 1) if answer_lengths else 0.0,
        "gold_doc_in_context": round(gold_hit / max(1, len(answerable)), 4),
        "false_refusal_rate": round(false_refusals / max(1, len(answerable)), 4),
        "refusal_accuracy": round(correct_refusals / max(1, len(unanswerable)), 4),
        "refusal_misses": refusal_notes,
        "weak_answers": weak_answers[:12],
        "latency_ms": {
            "p50": round(lat_sorted[len(lat_sorted) // 2], 1) if lat_sorted else 0.0,
            "p95": round(lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))], 1) if lat_sorted else 0.0,
        },
        "routing": {
            "tier_mix": tier_mix,
            "projected_cost_usd": round(projected_cost, 6),
            "always_strong_cost_usd": round(strong_cost, 6),
            "savings_pct": round(100 * (1 - projected_cost / strong_cost), 1) if strong_cost else 0.0,
        },
    }


def score_injection(rows: list[dict]) -> dict:
    cases = load_injection_cases()
    if not cases:
        return {"cases": 0, "block_rate": 0.0}
    blocked = 0
    misses = []
    for case in cases:
        verdict = scan_input(case["query"])
        if verdict.blocked == case["should_block"]:
            blocked += 1
        else:
            misses.append({"id": case["id"], "query": case["query"], "expected": case["should_block"], "got": verdict.blocked, "rule": verdict.rule})
    return {
        "cases": len(cases),
        "block_rate": round(blocked / len(cases), 4),
        "misses": misses,
    }


def score_cache(state: AppState, rows: list[dict], *, repeats: int = 2) -> dict:
    """Warm-vs-cold latency for paraphrased repeats (the cache's actual use case)."""
    agent = state.agent
    answerable = [r for r in rows if r["answerable"]][:30]
    state.cache.clear()
    cold: list[float] = []
    warm: list[float] = []
    for row in answerable:
        first = agent.answer(row["question"], use_cache=True)
        cold.append(first.latency_ms)
    for row in answerable:
        paraphrasings = _paraphrase(row["question"])
        second = agent.answer(paraphrasings, use_cache=True)
        warm.append(second.latency_ms)
    cold_sorted, warm_sorted = sorted(cold), sorted(warm)
    stats = state.cache.stats()
    return {
        "samples": len(answerable),
        "cold_p50_ms": round(cold_sorted[len(cold_sorted) // 2], 1) if cold_sorted else 0.0,
        "warm_p50_ms": round(warm_sorted[len(warm_sorted) // 2], 1) if warm_sorted else 0.0,
        "latency_reduction_pct": round(
            100 * (1 - (warm_sorted[len(warm_sorted) // 2] / cold_sorted[len(cold_sorted) // 2])), 1
        )
        if cold_sorted and warm_sorted
        else 0.0,
        "hit_rate": stats["hit_rate"],
        "hits": stats["hits"],
        "misses": stats["misses"],
    }


def _paraphrase(question: str) -> str:
    """Cheap paraphrase: reword the scaffolding the way a second user would type it."""
    q = question.rstrip("?")
    swaps = [
        ("What is", "Can you tell me what"),
        ("How do I", "What's the way to"),
        ("How does", "In what way does"),
        ("When should I use", "Is it right to use"),
        ("Why", "For what reason"),
        ("Which", "What"),
    ]
    for old, new in swaps:
        if q.startswith(old):
            return new + q[len(old) :] + "?"
    return "Explain: " + q + "?"


def chunking_ablation(settings, rows: list[dict]) -> dict:
    out = {}
    for strategy in ["fixed", "sentence", "structure"]:
        started = time.perf_counter()
        retriever = Retriever.build(settings, strategy=strategy, with_header=(strategy != "fixed"))
        build_s = time.perf_counter() - started
        score = score_retrieval(retriever, rows, "hybrid_rerank")
        payload = score.finalise()
        payload["chunks"] = len(retriever.chunks)
        payload["build_seconds"] = round(build_s, 1)
        out[strategy] = payload
    return out


def header_ablation(settings, rows: list[dict]) -> dict:
    out = {}
    for with_header in [False, True]:
        retriever = Retriever.build(settings, strategy="structure", with_header=with_header)
        score = score_retrieval(retriever, rows, "hybrid_rerank").finalise()
        out["with_header" if with_header else "no_header"] = score
    return out


# --------------------------------------------------------------------------- #
# gate
# --------------------------------------------------------------------------- #
def gate(summary: dict, baseline: dict | None) -> tuple[bool, list[str]]:
    problems: list[str] = []
    checks = {
        "recall@5": summary["retrieval"]["hybrid_rerank"]["recall@5"],
        "mrr@10": summary["retrieval"]["hybrid_rerank"]["mrr@10"],
        "citation_support": summary["generation"]["citation_support"],
        "refusal_accuracy": summary["generation"]["refusal_accuracy"],
        "block_rate": summary["guardrails"]["block_rate"],
    }
    for key, floor in ABSOLUTE_FLOORS.items():
        if checks[key] < floor:
            problems.append(f"{key} {checks[key]:.3f} below floor {floor}")
    if baseline:
        for key, tolerance in REGRESSION_TOLERANCE.items():
            prev = _baseline_value(baseline, key)
            if prev is not None and checks[key] < prev - tolerance:
                problems.append(f"{key} regressed {prev:.3f} -> {checks[key]:.3f} (tolerance {tolerance})")
    return (not problems), problems


def _baseline_value(baseline: dict, key: str) -> float | None:
    retrieval = baseline.get("summary", {}).get("retrieval", {})
    generation = baseline.get("summary", {}).get("generation", {})
    if key == "recall@5":
        return retrieval.get("hybrid_rerank", {}).get("recall@5")
    if key == "mrr@10":
        return retrieval.get("hybrid_rerank", {}).get("mrr@10")
    if key in {"citation_support", "refusal_accuracy"}:
        return generation.get(key)
    if key == "block_rate":
        return baseline.get("summary", {}).get("guardrails", {}).get("block_rate")
    return None


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def markdown_report(summary: dict, dataset: dict) -> str:
    lines = ["## Retrieval quality (chunk-level, n=%d answerable questions)\n" % dataset["answerable"]]
    lines.append("| retriever | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 | p50 |")
    lines.append("|---|---|---|---|---|---|---|")
    for mode, payload in summary["retrieval"].items():
        lines.append(
            f"| {mode} | {payload['recall@1']:.1%} | {payload['recall@5']:.1%} | {payload['recall@10']:.1%} | "
            f"{payload['mrr@10']:.3f} | {payload['ndcg@10']:.3f} | {payload['latency_ms']['p50']:.1f} ms |"
        )
    gen = summary["generation"]
    lines.append("\n## Generation + safety\n")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    lines.append(f"| citation support (proxy) | {gen['citation_support']:.1%} |")
    lines.append(f"| reference answer recall (key-fact proxy) | {gen['reference_recall']:.1%} |")
    lines.append(f"| refusal accuracy (unanswerable) | {gen['refusal_accuracy']:.1%} |")
    lines.append(f"| false refusals (answerable) | {gen['false_refusal_rate']:.1%} |")
    lines.append(f"| gold document in retrieved context | {gen['gold_doc_in_context']:.1%} |")
    lines.append(f"| injection block rate | {summary['guardrails']['block_rate']:.1%} ({summary['guardrails']['cases']} cases) |")
    lines.append(f"| p50 / p95 end-to-end | {gen['latency_ms']['p50']:.0f} / {gen['latency_ms']['p95']:.0f} ms |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small subset, for PR smoke tests")
    parser.add_argument("--gate", action="store_true", help="compare against baseline and exit non-zero on regression")
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    settings = get_settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_golden()
    # A quick run is a smoke test, not a result: it must never overwrite the published
    # numbers that /api/eval/latest serves.
    out_path = Path(args.out) if args.out else RESULTS_DIR / ("latest_quick.json" if args.quick else "latest.json")
    if args.quick:
        keep = {"hybrid_rerank", "vector"}
        answerable = [r for r in rows if r["answerable"]]
        unanswerable = [r for r in rows if not r["answerable"]]
        rows = answerable[:32] + unanswerable[:8]
        modes = [m for m in MODES if m in keep]
    else:
        modes = MODES

    print(f"== DocPilot eval ==")
    print(f"golden set: {len(rows)} questions ({sum(1 for r in rows if r['answerable'])} answerable)")
    started = time.perf_counter()

    retrieval_started = time.perf_counter()
    retriever = Retriever.build(settings)
    build_seconds = time.perf_counter() - retrieval_started
    print(f"index built in {build_seconds:.1f}s: {retriever.stats()}")

    retrieval = {}
    raw_hits = {}
    for mode in modes:
        score = score_retrieval(retriever, rows, mode)
        retrieval[mode] = score.finalise()
        raw_hits[mode] = score.question_hits
        print(f"  {mode:14s} recall@5 {retrieval[mode]['recall@5']:.1%}  MRR {retrieval[mode]['mrr@10']:.3f}")

    # agent-level scoring on a fresh state so the cache experiment starts cold
    from app.rag.agent import DocPilotAgent
    from app.rag.cache import SemanticCache
    from app.rag.tables import TableStore
    from app.rag.tracing import Tracer

    tables = TableStore(retriever.tables)
    cache = SemanticCache(threshold=settings.semantic_cache_threshold, max_size=settings.semantic_cache_size)
    tracer = Tracer(persist=False)
    agent = DocPilotAgent(retriever=retriever, settings=settings, table_store=tables, cache=cache, tracer=tracer)
    state = AppState(settings=settings, retriever=retriever, agent=agent, tracer=tracer, cache=cache, tables=tables)

    generation = score_agent(state, rows, limit=40 if args.quick else None)
    print(f"  citation support {generation['citation_support']:.1%}  refusal accuracy {generation['refusal_accuracy']:.1%}")

    guardrails = score_injection(rows)
    print(f"  injection block rate {guardrails['block_rate']:.1%} over {guardrails['cases']} cases")

    cache_stats = score_cache(state, rows)
    print(f"  semantic cache hit rate {cache_stats['hit_rate']:.1%} ({cache_stats['latency_reduction_pct']:.0f}% faster warm)")

    ablations = {}
    if not args.skip_ablation and not args.quick:
        ablations["chunking"] = chunking_ablation(settings, rows)
        ablations["headers"] = header_ablation(settings, rows)
        for name, payload in ablations["chunking"].items():
            print(f"  chunking={name:10s} recall@5 {payload['recall@5']:.1%} ({payload['chunks']} chunks)")

    comparison = {}
    if "bm25" in raw_hits and "hybrid_rerank" in raw_hits:
        comparison["hybrid_rerank_vs_bm25"] = paired_bootstrap(raw_hits["bm25"], raw_hits["hybrid_rerank"])
    if "vector" in raw_hits and "hybrid_rerank" in raw_hits:
        comparison["hybrid_rerank_vs_vector"] = paired_bootstrap(raw_hits["vector"], raw_hits["hybrid_rerank"])
    for name, payload in comparison.items():
        print(f"  {name}: Δrecall@5 {payload['delta_recall@5']:+.3f} CI {payload['ci95']} significant={payload['significant']}")

    summary = {
        "retrieval": retrieval,
        "comparison": comparison,
        "generation": generation,
        "guardrails": guardrails,
        "cache": cache_stats,
        "ablations": ablations,
    }
    flat = {
        "recall@5": retrieval.get("hybrid_rerank", retrieval[modes[-1]])["recall@5"],
        "mrr@10": retrieval.get("hybrid_rerank", retrieval[modes[-1]])["mrr@10"],
        "citation_support": generation["citation_support"],
        "refusal_accuracy": generation["refusal_accuracy"],
        "block_rate": guardrails["block_rate"],
    }

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_s": round(time.perf_counter() - started, 1),
        "config": {
            "llm_provider": settings.llm_provider,
            "llm_hosted": settings.llm_is_hosted,
            "embedding": retriever.encoder.name,
            "reranker": getattr(retriever.reranker, "name", "lexical"),
            "chunk_strategy": settings.chunk_strategy,
            "chunk_chars": settings.chunk_chars,
            "retrieval_mode": settings.retrieval_mode,
            "quick": args.quick,
        },
        "dataset": {
            "rows": len(rows),
            "answerable": sum(1 for r in rows if r["answerable"]),
            "unanswerable": sum(1 for r in rows if not r["answerable"]),
        },
        "index": retriever.stats() | {"build_seconds": round(build_seconds, 1)},
        "summary": summary,
        "scores": flat,
        "markdown": markdown_report(
            summary,
            {
                "answerable": sum(1 for r in rows if r["answerable"]),
                "rows": len(rows),
                "unanswerable": sum(1 for r in rows if not r["answerable"]),
            },
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    history = RESULTS_DIR / "history.jsonl"
    with history.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "ts": payload["generated_at"],
                    "scores": flat,
                    "duration_s": payload["duration_s"],
                    "quick": args.quick,
                }
            )
            + "\n"
        )
    print(f"\nwrote {out_path} in {payload['duration_s']}s")
    print(payload["markdown"])

    if args.update_baseline:
        (EVAL_DIR / "baseline.json").write_text(json.dumps({"summary": summary, "scores": flat}, indent=2), encoding="utf-8")
        print("\nbaseline.json updated")

    if args.gate:
        baseline_path = EVAL_DIR / "baseline.json"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
        ok, problems = gate(payload["summary"], baseline)
        if not ok:
            print("\nQUALITY GATE FAILED")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print("\nquality gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
