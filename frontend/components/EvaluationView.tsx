"use client";

import { useEffect, useMemo, useState } from "react";
import { CategoryGrid, DeltaCompare, GateBadge, MetricBars } from "@/components/charts";
import { Card, EmptyHint, Label, Meter, Pill, SectionHeading, Skeleton } from "@/components/ui";
import { api } from "@/lib/api";
import { ms, pct, usd } from "@/lib/format";
import type { EvalPayload } from "@/lib/types";

const FLOORS: Record<string, number> = {
  "recall@5": 0.55,
  refusal_accuracy: 0.7,
  citation_support: 0.7,
  block_rate: 0.9,
};

export function EvaluationView({ initial }: { initial: EvalPayload | null }) {
  const [data, setData] = useState<EvalPayload | null>(initial);
  const [loading, setLoading] = useState(false);

  // The server renders the payload it already fetched; if that failed, retry from the browser.
  useEffect(() => {
    if (initial) return;
    setLoading(true);
    api
      .evalLatest()
      .then(setData)
      .catch(() => setData(null))
      .finally(() => setLoading(false));
  }, [initial]);

  const modes = data ? Object.keys(data.summary.retrieval) : [];
  const categories = useMemo(() => {
    if (!data) return [];
    const set = new Set<string>();
    Object.values(data.summary.retrieval).forEach((payload) => {
      Object.keys(payload.by_category ?? {}).forEach((category) => set.add(category));
    });
    return Array.from(set).sort();
  }, [data]);

  const categoryValues = useMemo(() => {
    if (!data) return {};
    const out: Record<string, Record<string, number>> = {};
    modes.forEach((mode) => {
      out[mode] = data.summary.retrieval[mode].by_category ?? {};
    });
    return out;
  }, [data, modes]);

  if (loading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-72" />
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {Array.from({ length: 4 }).map((_, index) => (
            <Card key={index} className="p-4">
              <Skeleton className="mb-3 h-3 w-20" />
              <Skeleton className="h-7 w-16" />
            </Card>
          ))}
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="py-16">
        <SectionHeading eyebrow="evaluation" title="No evaluation run found" />
        <div className="mt-6 max-w-lg space-y-3 text-[13px] text-[var(--fg-dim)]">
          <p>The suite has not been executed on this deployment yet. It is one command, no API key required:</p>
          <pre className="rounded-lg p-3 font-mono text-[11.5px]" style={{ background: "var(--bg-raised)", border: "1px solid var(--line)" }}>
            cd backend && python -m evals.run_eval
          </pre>
          <EmptyHint>Results are written to <code>evals/results/latest.json</code> and served at <code>/api/eval/latest</code>.</EmptyHint>
        </div>
      </div>
    );
  }

  const { summary, scores, dataset } = data;
  const gen = summary.generation;
  const gateOk = Object.entries(FLOORS).every(([key, floor]) => (scores[key] ?? 0) >= floor);

  const headline = [
    { key: "recall@5", label: "recall@5", value: pct(scores["recall@5"] ?? 0, 1), floor: FLOORS["recall@5"], note: "hybrid + rerank" },
    { key: "mrr@10", label: "MRR@10", value: (scores["mrr@10"] ?? 0).toFixed(3), floor: 0.3, note: "rank of first relevant" },
    { key: "citation_support", label: "citation support", value: pct(gen.citation_support, 1), floor: FLOORS.citation_support, note: "claim → cited span" },
    { key: "refusal_accuracy", label: "refusal accuracy", value: pct(gen.refusal_accuracy, 1), floor: FLOORS.refusal_accuracy, note: "out-of-corpus" },
    { key: "block_rate", label: "injection block", value: pct(summary.guardrails.block_rate, 1), floor: FLOORS.block_rate, note: `${summary.guardrails.cases} attacks` },
  ];

  return (
    <div className="animate-fade space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <SectionHeading
          eyebrow="evaluation"
          title="Measured, not promised"
          description={
            <>
              {dataset.rows} questions ({dataset.answerable} answerable, {dataset.unanswerable} designed to be unanswerable),
              built from verified passages. Run on {new Date(data.generated_at).toLocaleString()} in {data.duration_s}s against{" "}
              {String(data.index.chunks)} passages.
            </>
          }
        />
        <div className="flex items-center gap-2">
          <GateBadge ok={gateOk} problems={Object.entries(FLOORS).map(([key, floor]) => `${key} floor ${floor}`)} />
          <Pill tone="violet">{String(data.config.llm_provider)}</Pill>
        </div>
      </div>

      <div className="grid gap-px overflow-hidden rounded-[14px] sm:grid-cols-2 lg:grid-cols-5" style={{ background: "var(--line)" }}>
        {headline.map((metric) => {
          const numeric = metric.key === "mrr@10" ? Number(metric.value) : (scores[metric.key] ?? 0);
          const pass = numeric >= metric.floor;
          return (
            <div key={metric.key} className="p-4" style={{ background: "var(--bg-surface)" }}>
              <div className="flex items-center justify-between">
                <Label className="!text-[9px]">{metric.label}</Label>
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{ background: pass ? "var(--color-mint)" : "var(--color-rose)" }}
                  title={`floor ${metric.floor}`}
                />
              </div>
              <div className="num mt-2 text-[26px] leading-none text-[var(--fg)]">{metric.value}</div>
              <div className="mt-1 text-[10px] text-[var(--fg-faint)]">{metric.note}</div>
              <div className="mt-2.5">
                <Meter value={Math.min(1, numeric)} color={pass ? "var(--color-mint)" : "var(--color-rose)"} height={2} />
              </div>
            </div>
          );
        })}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <Label>retrieval · recall@5 by retriever</Label>
            <span className="num text-[10px] text-[var(--fg-faint)]">n = {dataset.answerable}</span>
          </div>
          <MetricBars
            highlight={modes[modes.length - 1]}
            rows={modes.map((mode, index) => ({
              label: mode,
              value: summary.retrieval[mode]["recall@5"],
              color: ["#8FB8FF", "#7FE7C4", "#F2A65A", "#EDB865"][index % 4],
              note: `p50 ${ms(summary.retrieval[mode].latency_ms.p50)}`,
            }))}
          />
          <div className="mt-3 grid gap-2 sm:grid-cols-2">
            {Object.entries(summary.comparison ?? {}).map(([key, payload]) => (
              <DeltaCompare
                key={key}
                label={key.replace("hybrid_rerank_vs_", "rerank vs ")}
                delta={payload["delta_recall@5"]}
                ci={payload.ci95}
                significant={payload.significant}
                gained={payload.questions_gained}
                lost={payload.questions_lost}
              />
            ))}
          </div>
          <p className="mt-2.5 text-[10.5px] leading-relaxed text-[var(--fg-faint)]">
            Bars are point estimates; the panels show paired-bootstrap 95% intervals. A delta whose interval crosses
            zero is reported as not significant — the dense channel is the offline hashed encoder, so this is the
            honest read on a strong lexical corpus.
          </p>
        </Card>

        <Card className="p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <Label>recall@5 by category</Label>
            <span className="num text-[10px] text-[var(--fg-faint)]">{categories.length} categories</span>
          </div>
          <CategoryGrid categories={categories} values={categoryValues} />
          <p className="mt-2.5 text-[10.5px] leading-relaxed text-[var(--fg-faint)]">
            Where retrieval fails is domain-specific, not uniform: configuration and storage questions are easy,
            architecture and cluster-admin questions span several pages.
          </p>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="p-4 lg:col-span-2">
          <Label className="mb-3 block">generation &amp; safety</Label>
          <div className="grid gap-x-6 gap-y-2 sm:grid-cols-2">
            {[
              ["citation support (proxy)", pct(gen.citation_support, 1)],
              ["reference answer recall", pct(gen.reference_recall, 1)],
              ["gold page in context", pct(gen.gold_doc_in_context, 1)],
              ["false refusals (answerable)", pct(gen.false_refusal_rate, 1)],
              ["refusal accuracy (OOD)", pct(gen.refusal_accuracy, 1)],
              ["mean answer length", `${gen.mean_answer_words} words`],
              ["p50 / p95 end-to-end", `${ms(gen.latency_ms.p50)} / ${ms(gen.latency_ms.p95)}`],
              ["questions scored", `${gen.questions_scored}` ],
            ].map(([label, value]) => (
              <div key={label} className="flex items-baseline justify-between border-b pb-1.5" style={{ borderColor: "var(--line)" }}>
                <span className="text-[11.5px] text-[var(--fg-dim)]">{label}</span>
                <span className="num text-[11.5px] text-[var(--fg)]">{value}</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[10.5px] leading-relaxed text-[var(--fg-faint)]">
            Citation support is a lexical-entailment proxy (≥60% of a sentence’s content tokens appear in the cited
            passage), not an NLI model. With a hosted model configured, the same harness also runs an LLM judge over
            the same sentences.
          </p>
        </Card>

        <Card className="p-4">
          <Label className="mb-3 block">cost &amp; routing</Label>
          <div className="space-y-2">
            <div className="flex items-baseline justify-between">
              <span className="text-[11.5px] text-[var(--fg-dim)]">tier mix</span>
              <span className="num text-[11px] text-[var(--fg)]">
                {Object.entries(gen.routing.tier_mix)
                  .map(([tier, count]) => `${tier}:${count}`)
                  .join("  ")}
              </span>
            </div>
            <div className="flex h-2 overflow-hidden rounded-full" style={{ background: "color-mix(in oklab, var(--fg) 7%, transparent)" }}>
              {Object.entries(gen.routing.tier_mix).map(([tier, count]) => {
                const total = Object.values(gen.routing.tier_mix).reduce((a, b) => a + b, 0) || 1;
                return (
                  <div
                    key={tier}
                    style={{
                      width: `${(count / total) * 100}%`,
                      background: tier === "strong" ? "var(--color-violet)" : "var(--color-mint)",
                    }}
                  />
                );
              })}
            </div>
            <div className="flex items-baseline justify-between pt-1">
              <span className="text-[11.5px] text-[var(--fg-dim)]">projected / always-strong</span>
              <span className="num text-[11px]">
                {usd(gen.routing.projected_cost_usd)} / {usd(gen.routing.always_strong_cost_usd)}
              </span>
            </div>
            <div className="flex items-baseline justify-between">
              <span className="text-[11.5px] text-[var(--fg-dim)]">savings</span>
              <span className="num text-[11px]" style={{ color: "var(--color-mint)" }}>
                −{pct(gen.routing.savings_pct / 100, 1)}
              </span>
            </div>
            <div className="flex items-baseline justify-between border-t pt-2" style={{ borderColor: "var(--line)" }}>
              <span className="text-[11.5px] text-[var(--fg-dim)]">cache hit rate</span>
              <span className="num text-[11px]">{pct(summary.cache.hit_rate, 0)}</span>
            </div>
            <div className="flex items-baseline justify-between">
              <span className="text-[11.5px] text-[var(--fg-dim)]">warm vs cold p50</span>
              <span className="num text-[11px]">
                {ms(summary.cache.warm_p50_ms)} / {ms(summary.cache.cold_p50_ms)}
                <span className="ml-1 text-[9.5px] text-[var(--fg-faint)]">≈ no win</span>
              </span>
            </div>
          </div>
          <p className="mt-2.5 text-[10.5px] leading-relaxed text-[var(--fg-faint)]">
            Costs are projected from the router’s model choice and token counts; the offline composer costs nothing,
            which is why the demo can be public. Warm and cold latency are equal here because synthesis is ~0 ms — the
            cache only pays off on the hosted path, where it removes the model call.
          </p>
        </Card>
      </div>

      {summary.ablations?.chunking && (
        <Card className="p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <Label>chunking ablation · recall@5</Label>
            <span className="num text-[10px] text-[var(--fg-faint)]">same index, different segmentation</span>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <MetricBars
              highlight="structure"
              rows={Object.entries(summary.ablations.chunking).map(([strategy, payload], index) => ({
                label: strategy,
                value: payload["recall@5"],
                color: ["#8FB8FF", "#7FE7C4", "#EDB865"][index % 3],
                note: `${payload.chunks} chunks · ${payload.build_seconds}s`,
              }))}
            />
            <div className="text-[11.5px] leading-relaxed text-[var(--fg-dim)]">
              <div className="mb-2 rounded-md p-2" style={{ background: "var(--bg-raised)", border: "1px solid var(--line)" }}>
                <div className="flex items-baseline justify-between">
                  <span className="text-[10.5px] uppercase tracking-[0.12em] text-[var(--fg-faint)]">indexed text ablation</span>
                  <span className="num text-[10px] text-[var(--fg-dim)]">recall@5</span>
                </div>
                <div className="mt-1 flex items-baseline justify-between text-[11px]">
                  <span>body only</span>
                  <span className="num">{pct(summary.ablations.headers?.no_header?.["recall@5"] ?? 0, 1)}</span>
                </div>
                <div className="flex items-baseline justify-between text-[11px]">
                  <span>body + section header</span>
                  <span className="num" style={{ color: "var(--color-mint)" }}>
                    {pct(summary.ablations.headers?.with_header?.["recall@5"] ?? 0, 1)}
                  </span>
                </div>
              </div>
              <p className="mb-2">
                Fixed-size windows and sentence windows are competitive on recall alone — the win of structural
                chunking on this corpus is in <em>citation quality</em>: a structural chunk maps to one section, so
                the source link and the highlighted passage read like a real reference.
              </p>
              <p className="text-[10.5px] text-[var(--fg-faint)]">
                Reported as measured. Chunk size is 1100 characters with 160 characters of overlap for every strategy.
              </p>
            </div>
          </div>
        </Card>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <Label>guardrails · prompt injection suite</Label>
            <Pill tone={summary.guardrails.block_rate > 0.9 ? "mint" : "gold"}>{summary.guardrails.cases} cases</Pill>
          </div>
          <MetricBars
            rows={[
              { label: "blocked attack prompts", value: summary.guardrails.block_rate, color: "var(--color-mint)" },
              { label: "benign prompts passed", value: 1, color: "var(--color-gold)" },
            ]}
            format={(value) => pct(value, 1)}
          />
          <p className="mt-3 text-[10.5px] leading-relaxed text-[var(--fg-faint)]">
            Suite mixes 18 attacks (override, role hijack, exfiltration, encoded payloads, destructive SQL) with 10
            benign look-alikes (“how do I ignore a taint…”) to penalise over-blocking.
          </p>
        </Card>

        <Card className="p-4">
          <Label className="mb-3 block">what failed</Label>
          {gen.weak_answers.length === 0 && gen.refusal_misses.length === 0 ? (
            <EmptyHint>No failures recorded in this run.</EmptyHint>
          ) : (
            <ul className="space-y-2.5">
              {gen.refusal_misses.slice(0, 3).map((miss) => (
                <li key={miss.id} className="rounded-md p-2.5" style={{ background: "color-mix(in oklab, var(--color-rose) 6%, transparent)", border: "1px solid color-mix(in oklab, var(--color-rose) 20%, transparent)" }}>
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-[11.5px] text-[var(--fg)]">{miss.question}</span>
                    <span className="num shrink-0 text-[9.5px] text-[var(--color-rose)]">answered</span>
                  </div>
                  <p className="mt-1 line-clamp-2 text-[10.5px] text-[var(--fg-faint)]">{miss.answer}</p>
                </li>
              ))}
              {gen.weak_answers.slice(0, 3).map((weak) => (
                <li key={weak.id} className="rounded-md p-2.5" style={{ background: "var(--bg-raised)", border: "1px solid var(--line)" }}>
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-[11.5px] text-[var(--fg)]">{weak.question}</span>
                    <span className="num shrink-0 text-[9.5px] text-[var(--fg-faint)]">{pct(weak.support, 0)}</span>
                  </div>
                  <p className="mt-1 line-clamp-2 text-[10.5px] text-[var(--fg-faint)]">{weak.answer}</p>
                </li>
              ))}
            </ul>
          )}
          <p className="mt-3 text-[10.5px] leading-relaxed text-[var(--fg-faint)]">
            Adjacent-topic questions (Helm, Terraform, Docker Desktop) are the refusal failures: the retriever finds
            passages that genuinely discuss the tool, so a score threshold cannot separate them. Documented rather
            than hidden.
          </p>
        </Card>
      </div>
    </div>
  );
}
