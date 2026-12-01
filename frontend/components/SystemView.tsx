"use client";

import { useEffect, useState } from "react";
import { Card, Dot, Label, Meter, Pill, SectionHeading, Skeleton } from "@/components/ui";
import { api } from "@/lib/api";
import { ms, pct, usd } from "@/lib/format";
import type { HealthPayload, TraceRecord } from "@/lib/types";

export type MetricsSnapshot = {
  requests: number;
  blocked: number;
  refused: number;
  cache_hits: number;
  cache_hit_rate: number;
  latency_ms: { p50: number; p95: number; p99: number; slo: number; within_slo_pct: number };
  cost_usd: { total: number; per_query: number };
  modes: Record<string, number>;
  uptime_s: number;
};

const PIPELINE = [
  { title: "Browser", note: "Next.js 16 · Vercel", tone: "var(--color-mint)" },
  { title: "FastAPI", note: "agent loop · guardrails", tone: "var(--color-gold)" },
  { title: "Hybrid index", note: "BM25 + hashed dense", tone: "var(--color-violet)" },
  { title: "Composer", note: "extractive or hosted LLM", tone: "var(--color-gold)" },
];

const ENDPOINTS = [
  ["POST", "/api/query", "answer with citations, trace and telemetry"],
  ["POST", "/api/query/stream", "SSE: steps, tokens, done"],
  ["GET", "/api/documents", "browse the corpus"],
  ["GET", "/api/traces/{id}", "full span tree for a request"],
  ["GET", "/api/eval/latest", "latest evaluation payload"],
  ["GET", "/api/health", "index + provider status"],
];

export function SystemView({
  initialHealth,
  initialMetrics,
  initialTraces,
}: {
  initialHealth: HealthPayload | null;
  initialMetrics: MetricsSnapshot | null;
  initialTraces: TraceRecord[];
}) {
  const [health, setHealth] = useState<HealthPayload | null>(initialHealth);
  const [metrics, setMetrics] = useState<MetricsSnapshot | null>(initialMetrics);
  const [traces, setTraces] = useState<TraceRecord[]>(initialTraces);
  const [loading, setLoading] = useState(!initialHealth);
  const [openTrace, setOpenTrace] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      const [healthPayload, metricsPayload, tracePayload] = await Promise.allSettled([
        api.health(),
        api.stats(),
        api.traces(14),
      ]);
      if (healthPayload.status === "fulfilled") setHealth(healthPayload.value);
      if (metricsPayload.status === "fulfilled") {
        const payload = metricsPayload.value as { metrics?: MetricsSnapshot };
        setMetrics(payload.metrics ?? null);
      }
      if (tracePayload.status === "fulfilled") setTraces(tracePayload.value.items ?? []);
      setLoading(false);
    };
    load();
    const timer = setInterval(load, 15000);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="animate-fade space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <SectionHeading
          eyebrow="system"
          title="What the service is doing"
          description="Live index status, request telemetry and the last traces — the same data you would wire into Grafana. Refreshes every 15 seconds."
        />
        <div className="flex items-center gap-2">
          <Pill tone={health ? "mint" : "rose"}>
            <Dot color={health ? "var(--color-mint)" : "var(--color-rose)"} /> {health ? "operational" : "unreachable"}
          </Pill>
          {health && <Pill>{health.providers.llm}</Pill>}
        </div>
      </div>

      {loading ? (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {Array.from({ length: 4 }).map((_, index) => (
            <Card key={index} className="p-4">
              <Skeleton className="mb-3 h-3 w-20" />
              <Skeleton className="h-6 w-16" />
            </Card>
          ))}
        </div>
      ) : (
        <>
          <div className="grid gap-px overflow-hidden rounded-[14px] sm:grid-cols-2 lg:grid-cols-4" style={{ background: "var(--line)" }}>
            {[
              { label: "p50 latency", value: metrics ? ms(metrics.latency_ms.p50) : "—", note: "all requests" },
              { label: "p95 latency", value: metrics ? ms(metrics.latency_ms.p95) : "—", note: metrics ? `SLO ${ms(metrics.latency_ms.slo)}` : "" },
              { label: "within SLO", value: metrics ? pct(metrics.latency_ms.within_slo_pct / 100, 0) : "—", note: metrics ? `${metrics.requests} requests` : "" },
              { label: "cost / query", value: metrics ? usd(metrics.cost_usd.per_query) : "—", note: health?.providers.llm_hosted ? "hosted model" : "offline composer" },
            ].map((stat) => (
              <div key={stat.label} className="p-4" style={{ background: "var(--bg-surface)" }}>
                <Label className="!text-[9px]">{stat.label}</Label>
                <div className="num mt-2 text-[24px] leading-none text-[var(--fg)]">{stat.value}</div>
                <div className="mt-1 text-[10px] text-[var(--fg-faint)]">{stat.note}</div>
              </div>
            ))}
          </div>

          <div className="grid gap-4 lg:grid-cols-[360px_minmax(0,1fr)]">
            <Card className="p-4">
              <Label className="mb-3 block">index</Label>
              {health ? (
                <div className="space-y-1.5">
                  {[
                    ["documents", health.index.documents.toLocaleString()],
                    ["passages", health.index.chunks.toLocaleString()],
                    ["tables", String(health.index.tables)],
                    ["vocabulary", health.index.vocabulary.toLocaleString()],
                    ["chunking", `${health.index.chunk_strategy} · ${health.index.chunk_chars}c`],
                    ["encoder", health.index.encoder],
                    ["reranker", health.providers.reranker],
                    ["footprint", `${health.index.index_mb} MB`],
                    ["source", health.index_source],
                    ["boot", `${health.boot_seconds}s`],
                  ].map(([label, value]) => (
                    <div key={label} className="flex items-baseline justify-between border-b pb-1 last:border-0" style={{ borderColor: "var(--line)" }}>
                      <span className="text-[11.5px] text-[var(--fg-dim)]">{label}</span>
                      <span className="num text-[11px] text-[var(--fg)]">{value}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <Skeleton className="h-40 w-full" />
              )}

              <Label className="mb-2 mt-4 block">guardrails</Label>
              <div className="flex flex-wrap gap-1.5">
                <Pill tone={health?.guardrails.enabled ? "mint" : "rose"}>injection {health?.guardrails.enabled ? "on" : "off"}</Pill>
                <Pill tone={health?.guardrails.redact_pii ? "mint" : "rose"}>pii {health?.guardrails.redact_pii ? "on" : "off"}</Pill>
                <Pill tone={health?.guardrails.require_citations ? "mint" : "rose"}>citations {health?.guardrails.require_citations ? "on" : "off"}</Pill>
              </div>

              <Label className="mb-2 mt-4 block">cache</Label>
              <div className="flex items-baseline justify-between">
                <span className="text-[11.5px] text-[var(--fg-dim)]">hit rate</span>
                <span className="num text-[11px]">{metrics ? pct(metrics.cache_hit_rate, 1) : "—"}</span>
              </div>
              <div className="mt-1.5">
                <Meter value={metrics?.cache_hit_rate ?? 0} color="var(--color-mint)" height={3} />
              </div>
            </Card>

            <div className="space-y-4">
              <Card className="p-4">
                <div className="mb-3 flex items-baseline justify-between">
                  <Label>request path</Label>
                  <span className="label !text-[9px]">one container, no vector db</span>
                </div>
                <div className="flex flex-col gap-2 sm:flex-row sm:items-stretch">
                  {PIPELINE.map((node, index) => (
                    <div key={node.title} className="flex flex-1 items-center gap-2">
                      <div className="flex-1 rounded-lg p-3" style={{ background: "var(--bg-raised)", border: "1px solid var(--line)" }}>
                        <div className="flex items-center gap-1.5">
                          <span className="h-1.5 w-1.5 rounded-full" style={{ background: node.tone }} />
                          <span className="text-[12px] text-[var(--fg)]">{node.title}</span>
                        </div>
                        <p className="mt-1 text-[10px] text-[var(--fg-faint)]">{node.note}</p>
                      </div>
                      {index < PIPELINE.length - 1 && (
                        <svg width="16" height="10" viewBox="0 0 16 10" className="hidden shrink-0 sm:block">
                          <path d="M0 5h12M9 1.5 12.5 5 9 8.5" stroke="var(--line-strong)" fill="none" strokeWidth="1.2" />
                        </svg>
                      )}
                    </div>
                  ))}
                </div>
              </Card>

              <Card className="p-4">
                <div className="mb-3 flex items-baseline justify-between">
                  <Label>recent traces</Label>
                  <span className="num text-[10px] text-[var(--fg-faint)]">{traces.length}</span>
                </div>
                {traces.length === 0 ? (
                  <p className="py-6 text-center text-[12px] text-[var(--fg-faint)]">
                    No requests yet on this instance. Ask a question in the workspace.
                  </p>
                ) : (
                  <div className="space-y-1">
                    {traces.map((trace) => {
                      const open = openTrace === trace.trace_id;
                      const max = Math.max(...trace.spans.map((span) => span.duration_ms), 1);
                      return (
                        <div key={trace.trace_id}>
                          <button
                            type="button"
                            onClick={() => setOpenTrace(open ? null : trace.trace_id)}
                            className="flex w-full items-center gap-3 rounded-md px-2 py-1.5 text-left transition-colors hover:bg-[color-mix(in_oklab,var(--fg)_4%,transparent)]"
                          >
                            <span className="num w-[54px] shrink-0 text-[10px] text-[var(--fg-faint)]">{trace.trace_id.slice(0, 6)}</span>
                            <span className="min-w-0 flex-1 truncate text-[11.5px] text-[var(--fg-dim)]">{trace.query}</span>
                            <span className="num shrink-0 text-[10px] text-[var(--fg)]">{ms(trace.total_ms)}</span>
                          </button>
                          {open && (
                            <div className="animate-fade mb-1 ml-[62px] space-y-1 pb-2">
                              {trace.spans.map((span, index) => (
                                <div key={`${span.name}-${index}`} className="flex items-center gap-2">
                                  <span className="w-[92px] shrink-0 font-mono text-[9.5px] text-[var(--fg-faint)]">{span.name}</span>
                                  <span className="h-[3px] flex-1 overflow-hidden rounded-full" style={{ background: "color-mix(in oklab, var(--fg) 6%, transparent)" }}>
                                    <span
                                      className="block h-full rounded-full"
                                      style={{
                                        width: `${Math.max(2, (span.duration_ms / max) * 100)}%`,
                                        background: span.status === "warn" ? "var(--color-rose)" : "var(--color-gold)",
                                      }}
                                    />
                                  </span>
                                  <span className="num w-[46px] shrink-0 text-right text-[9.5px] text-[var(--fg-dim)]">{ms(span.duration_ms)}</span>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </Card>
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card className="p-4">
              <Label className="mb-3 block">endpoints</Label>
              <div className="space-y-1.5">
                {ENDPOINTS.map(([method, path, note]) => (
                  <div key={path} className="flex items-baseline gap-3">
                    <span className="num w-[34px] shrink-0 text-[9.5px]" style={{ color: method === "POST" ? "var(--color-gold)" : "var(--color-mint)" }}>
                      {method}
                    </span>
                    <code className="font-mono text-[11px] text-[var(--fg)]">{path}</code>
                    <span className="ml-auto hidden text-right text-[10.5px] text-[var(--fg-faint)] sm:block">{note}</span>
                  </div>
                ))}
              </div>
            </Card>

            <Card className="p-4">
              <Label className="mb-3 block">mode usage</Label>
              {metrics && Object.keys(metrics.modes).length > 0 ? (
                <div className="space-y-2">
                  {Object.entries(metrics.modes).map(([modeName, count]) => {
                    const total = Object.values(metrics.modes).reduce((a, b) => a + b, 0) || 1;
                    return (
                      <div key={modeName}>
                        <div className="mb-1 flex items-baseline justify-between">
                          <span className="font-mono text-[10.5px] text-[var(--fg-dim)]">{modeName}</span>
                          <span className="num text-[10px] text-[var(--fg-faint)]">{count}</span>
                        </div>
                        <Meter value={count / total} color="var(--color-gold)" height={3} />
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="py-6 text-center text-[12px] text-[var(--fg-faint)]">No traffic recorded yet.</p>
              )}
              <div className="mt-4 border-t pt-3" style={{ borderColor: "var(--line)" }}>
                <div className="flex items-baseline justify-between">
                  <span className="text-[11.5px] text-[var(--fg-dim)]">uptime</span>
                  <span className="num text-[11px]">{metrics ? `${Math.floor(metrics.uptime_s / 60)}m ${Math.round(metrics.uptime_s % 60)}s` : "—"}</span>
                </div>
                <div className="mt-1 flex items-baseline justify-between">
                  <span className="text-[11.5px] text-[var(--fg-dim)]">blocked / refused</span>
                  <span className="num text-[11px]">
                    {metrics?.blocked ?? 0} / {metrics?.refused ?? 0}
                  </span>
                </div>
              </div>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
