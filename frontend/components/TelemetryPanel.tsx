"use client";

import type { Answer } from "@/lib/types";
import { ms, pct, tierColor, usd } from "@/lib/format";
import { ConfidenceGauge } from "./ConfidenceGauge";
import { Label, Meter, Pill, Tooltip } from "./ui";

function Row({ label, value, mono = true, tone }: { label: string; value: React.ReactNode; mono?: boolean; tone?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-[5px]">
      <span className="text-[11.5px] text-[var(--fg-faint)]">{label}</span>
      <span className={`${mono ? "num" : ""} text-[11.5px]`} style={{ color: tone ?? "var(--fg)" }}>
        {value}
      </span>
    </div>
  );
}

export function TelemetryPanel({ answer }: { answer: Answer }) {
  const stages = ["rewrite", "bm25", "embed", "dense", "fuse", "rerank", "assemble"];
  const timings = (answer.steps.find((step) => step.name === "search_docs")?.detail?.timings_ms ?? {}) as Record<string, number>;
  const stageTotal = stages.reduce((sum, stage) => sum + (timings[stage] ?? 0), 0) || 1;
  const routed = answer.routing ?? {};
  const tiers = routed.tier ?? "—";
  // The evidence gate is what decides between an answer and an honest refusal — show its inputs.
  const gate = (answer.guardrails?.evidence ?? {}) as {
    refuse?: boolean;
    sentence_coverage?: number;
    passage_coverage?: number;
  };

  return (
    <div className="space-y-5">
      <div className="flex items-center gap-4">
        <ConfidenceGauge value={answer.confidence} />
        <div className="min-w-0 flex-1">
          <Label>Evidence strength</Label>
          <p className="mt-1.5 text-[11.5px] leading-relaxed text-[var(--fg-dim)]">
            {answer.confidence >= 0.72
              ? "Multiple passages agree; safe to act on."
              : answer.confidence >= 0.42
                ? "Relevant material found, but thin in places."
                : "Below the refusal threshold — treat with care."}
          </p>
          <div className="mt-2 flex flex-wrap gap-1.5">
            <Pill tone={answer.refused ? "rose" : "mint"}>{answer.refused ? "refused" : "grounded"}</Pill>
            <Pill>{answer.retrieval_mode.replace("_", " + ")}</Pill>
          </div>
        </div>
      </div>

      {typeof gate.sentence_coverage === "number" && (
        <div className="hairline-t pt-4">
          <div className="mb-2 flex items-center justify-between">
            <Label>Refusal gate</Label>
            <Pill tone={gate.refuse ? "rose" : "mint"}>{gate.refuse ? "refused" : "answered"}</Pill>
          </div>
          <Row label="best sentence covers" value={pct(gate.sentence_coverage, 0)} />
          <Row label="passage covers" value={pct(gate.passage_coverage ?? 0, 0)} />
          <p className="mt-1.5 text-[10px] leading-snug text-[var(--fg-faint)]">
            Two independent signals; either one below threshold refuses rather than guesses.
          </p>
        </div>
      )}

      <div className="hairline-t pt-4">
        <div className="mb-2 flex items-center justify-between">
          <Label>Model routing</Label>
          <Pill tone={tiers === "strong" ? "violet" : "mint"}>{tiers}</Pill>
        </div>
        <Row label="model" value={answer.model} />
        <Row label="difficulty" value={pct(routed.difficulty ?? 0, 0)} tone={tierColor(routed.tier)} />
        <div className="mt-1">
          <Meter value={routed.difficulty ?? 0} color={tierColor(routed.tier)} />
        </div>
        {routed.reasons && routed.reasons.length > 0 && (
          <ul className="mt-2 space-y-0.5">
            {routed.reasons.slice(0, 3).map((reason) => (
              <li key={reason} className="text-[10.5px] leading-snug text-[var(--fg-faint)]">
                · {reason}
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="hairline-t pt-4">
        <Label className="mb-2 block">Cost &amp; tokens</Label>
        <Row label="prompt" value={`${answer.prompt_tokens ?? 0} tok`} />
        <Row label="completion" value={`${answer.completion_tokens ?? 0} tok`} />
        <Row
          label="this query"
          value={usd(answer.cost_usd)}
          tone={answer.cost_usd === 0 ? "var(--color-mint)" : undefined}
        />
        <Row
          label="vs. always-strong"
          value={`−${pct((routed.savings_pct ?? 0) / 100, 0)}`}
          tone="var(--color-mint)"
        />
      </div>

      <div className="hairline-t pt-4">
        <div className="mb-2 flex items-center justify-between">
          <Label>Latency</Label>
          <span className="num text-[11px] text-[var(--fg)]">{ms(answer.latency_ms)}</span>
        </div>
        <div className="flex h-[6px] w-full overflow-hidden rounded-full" style={{ background: "var(--line)" }}>
          {stages.map((stage, index) => {
            const share = (timings[stage] ?? 0) / stageTotal;
            if (share <= 0) return null;
            const colors = ["#EDB865", "#7FE7C4", "#A79BFF", "#F2A65A", "#8FB8FF", "#EDB865", "#9AA0A6"];
            return (
              <Tooltip key={stage} text={`${stage}: ${(timings[stage] ?? 0).toFixed(2)}ms`}>
                <span style={{ width: `${share * 100}%`, background: colors[index % colors.length], height: 6 }} />
              </Tooltip>
            );
          })}
        </div>
        <div className="mt-2 grid grid-cols-2 gap-x-3">
          {stages
            .filter((stage) => (timings[stage] ?? 0) > 0)
            .map((stage) => (
              <div key={stage} className="flex items-baseline justify-between">
                <span className="text-[10px] text-[var(--fg-faint)]">{stage}</span>
                <span className="num text-[10px] text-[var(--fg-dim)]">{(timings[stage] ?? 0).toFixed(1)}</span>
              </div>
            ))}
        </div>
      </div>

      <div className="hairline-t pt-4">
        <Label className="mb-2 block">Pipeline state</Label>
        <Row
          label="semantic cache"
          value={answer.telemetry.cache_hit ? "hit" : "miss"}
          tone={answer.telemetry.cache_hit ? "var(--color-mint)" : "var(--fg-dim)"}
        />
        <Row label="passages" value={`${answer.passages.length}`} />
        <Row
          label="citation support"
          value={pct(Number(answer.guardrails?.output?.citation?.support_rate ?? 0), 0)}
          tone="var(--color-mint)"
        />
        {(answer.guardrails?.output?.pii_redactions &&
          Object.keys(answer.guardrails.output.pii_redactions).length > 0) && (
          <Row label="PII redacted" value={`${Object.values(answer.guardrails.output.pii_redactions).reduce((a, b) => a + b, 0)}`} />
        )}
        <div className="mt-2 flex items-center justify-between rounded-md px-2 py-1.5" style={{ background: "var(--bg-raised)" }}>
          <span className="label !text-[9px]">trace</span>
          <code className="font-mono text-[10px] text-[var(--fg-dim)]">{answer.trace_id}</code>
        </div>
      </div>
    </div>
  );
}
