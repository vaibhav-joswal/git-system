"use client";

import { pct } from "@/lib/format";

/** Horizontal metric bars — used for the retriever comparison and ablations. */
export function MetricBars({
  rows,
  max = 1,
  format = (value: number) => pct(value, 1),
  highlight,
}: {
  rows: { label: string; value: number; color?: string; note?: string }[];
  max?: number;
  format?: (value: number) => string;
  highlight?: string;
}) {
  return (
    <div className="space-y-2.5">
      {rows.map((row) => {
        const isHighlight = highlight === row.label;
        return (
          <div key={row.label} className="group">
            <div className="mb-1 flex items-baseline justify-between gap-2">
              <span
                className="font-mono text-[10.5px] transition-colors"
                style={{ color: isHighlight ? "var(--fg)" : "var(--fg-dim)" }}
              >
                {row.label}
                {row.note && <span className="ml-2 text-[9.5px] text-[var(--fg-faint)]">{row.note}</span>}
              </span>
              <span className="num text-[11px]" style={{ color: row.color ?? "var(--fg)" }}>
                {format(row.value)}
              </span>
            </div>
            <div className="h-[6px] w-full overflow-hidden rounded-full" style={{ background: "color-mix(in oklab, var(--fg) 7%, transparent)" }}>
              <div
                className="h-full rounded-full transition-[width] duration-700"
                style={{
                  width: `${Math.max(1, Math.min(100, (row.value / max) * 100))}%`,
                  background: row.color ?? "var(--color-gold)",
                  opacity: isHighlight ? 1 : 0.78,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

/** Category × retriever grid: spot where retrieval actually fails. */
export function CategoryGrid({
  categories,
  values,
}: {
  categories: string[];
  values: Record<string, Record<string, number>>;
}) {
  const modes = Object.keys(values);
  const color = (value: number) => {
    if (value >= 0.8) return "color-mix(in oklab, var(--color-mint) 55%, transparent)";
    if (value >= 0.6) return "color-mix(in oklab, var(--color-mint) 30%, transparent)";
    if (value >= 0.4) return "color-mix(in oklab, var(--color-gold) 32%, transparent)";
    if (value > 0) return "color-mix(in oklab, var(--color-rose) 34%, transparent)";
    return "color-mix(in oklab, var(--fg) 6%, transparent)";
  };
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate" style={{ borderSpacing: 2 }}>
        <thead>
          <tr>
            <th className="label sticky left-0 bg-[var(--bg-surface)] pb-1 text-left !text-[9px]">category</th>
            {modes.map((mode) => (
              <th key={mode} className="label pb-1 !text-[9px]">
                {mode.replace("_", "+")}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {categories.map((category) => (
            <tr key={category}>
              <td className="sticky left-0 bg-[var(--bg-surface)] pr-2 text-[10.5px] text-[var(--fg-dim)]">{category}</td>
              {modes.map((mode) => {
                const value = values[mode]?.[category] ?? 0;
                return (
                  <td key={mode} className="text-center">
                    <span
                      className="num block rounded-[3px] py-[5px] text-[9.5px] text-[var(--fg)]"
                      style={{ background: color(value) }}
                      title={`${mode} · ${category}: ${pct(value, 0)} recall@5`}
                    >
                      {Math.round(value * 100)}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Paired comparison with a confidence interval — the honest way to show a delta. */
export function DeltaCompare({
  label,
  delta,
  ci,
  significant,
  gained,
  lost,
}: {
  label: string;
  delta: number;
  ci: [number, number];
  significant: boolean;
  gained: number;
  lost: number;
}) {
  const scale = 0.3;
  const clamp = (value: number) => Math.max(-1, Math.min(1, value / scale));
  const left = clamp(ci[0]);
  const right = clamp(ci[1]);
  const point = clamp(delta);
  return (
    <div className="rounded-lg p-3" style={{ background: "var(--bg-raised)", border: "1px solid var(--line)" }}>
      <div className="mb-2 flex items-baseline justify-between">
        <span className="font-mono text-[10.5px] text-[var(--fg-dim)]">{label}</span>
        <span className="num text-[11px]" style={{ color: significant ? "var(--color-mint)" : "var(--fg-faint)" }}>
          {delta > 0 ? "+" : ""}
          {(delta * 100).toFixed(1)} pp
        </span>
      </div>
      <div className="relative h-[18px]">
        <div className="absolute inset-x-0 top-1/2 h-px" style={{ background: "var(--line-strong)" }} />
        <div className="absolute left-1/2 top-0 h-full w-px" style={{ background: "var(--line-strong)" }} />
        <div
          className="absolute top-1/2 h-[5px] -translate-y-1/2 rounded-full"
          style={{
            left: `${50 + Math.min(left, 0) * 50}%`,
            width: `${Math.abs(right - left) * 50}%`,
            background: significant ? "color-mix(in oklab, var(--color-mint) 45%, transparent)" : "color-mix(in oklab, var(--fg) 22%, transparent)",
          }}
        />
        <div
          className="absolute top-1/2 h-[9px] w-[9px] -translate-x-1/2 -translate-y-1/2 rounded-full"
          style={{ left: `${50 + point * 50}%`, background: significant ? "var(--color-mint)" : "var(--fg-faint)" }}
        />
      </div>
      <div className="mt-1 flex items-center justify-between text-[9.5px] text-[var(--fg-faint)]">
        <span>
          CI [{(ci[0] * 100).toFixed(1)}, {(ci[1] * 100).toFixed(1)}] pp
        </span>
        <span>
          +{gained} / −{lost} questions
        </span>
      </div>
    </div>
  );
}

export function GateBadge({ ok, problems }: { ok: boolean; problems?: string[] }) {
  return (
    <div
      className="flex items-center gap-2 rounded-full px-3 py-1.5"
      style={{
        border: `1px solid ${ok ? "color-mix(in oklab, var(--color-mint) 40%, transparent)" : "color-mix(in oklab, var(--color-rose) 45%, transparent)"}`,
        background: ok ? "color-mix(in oklab, var(--color-mint) 8%, transparent)" : "color-mix(in oklab, var(--color-rose) 8%, transparent)",
      }}
      title={problems?.join("\n")}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ background: ok ? "var(--color-mint)" : "var(--color-rose)" }} />
      <span className="label !text-[9px]" style={{ color: ok ? "var(--color-mint)" : "var(--color-rose)" }}>
        ci gate {ok ? "passing" : "failing"}
      </span>
    </div>
  );
}
