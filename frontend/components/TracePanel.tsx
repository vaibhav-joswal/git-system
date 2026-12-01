"use client";

import { useState } from "react";
import type { AgentStep } from "@/lib/types";
import { ms } from "@/lib/format";
import { Label } from "./ui";

const ICONS: Record<string, string> = {
  guard_input: "shield",
  cache_lookup: "cache",
  plan: "branch",
  search_docs: "search",
  rewrite_query: "rewrite",
  sql_tables: "table",
  calculator: "calc",
  route: "route",
  compose: "pen",
  verify: "check",
};

function StepIcon({ name, status }: { name: string; status: string }) {
  const color =
    status === "blocked" || status === "warn"
      ? "var(--color-rose)"
      : status === "empty"
        ? "var(--fg-faint)"
        : status === "hit"
          ? "var(--color-mint)"
          : "var(--color-gold)";
  const key = ICONS[name] ?? "dot";
  const paths: Record<string, React.ReactNode> = {
    shield: <path d="M12 3l7 3v6c0 4-3 7-7 9-4-2-7-5-7-9V6l7-3Z" />,
    cache: (
      <>
        <ellipse cx="12" cy="6" rx="7" ry="3" />
        <path d="M5 6v6c0 1.7 3.1 3 7 3s7-1.3 7-3V6" />
        <path d="M5 12v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6" />
      </>
    ),
    branch: (
      <>
        <circle cx="6" cy="6" r="2.2" />
        <circle cx="6" cy="18" r="2.2" />
        <circle cx="18" cy="12" r="2.2" />
        <path d="M8.2 6.9 15.8 11M8.2 17.1 15.8 13" />
      </>
    ),
    search: (
      <>
        <circle cx="11" cy="11" r="6.5" />
        <path d="m16 16 4 4" strokeLinecap="round" />
      </>
    ),
    rewrite: (
      <>
        <path d="M4 8h11l-3-3M20 16H9l3 3" strokeLinecap="round" strokeLinejoin="round" />
      </>
    ),
    table: (
      <>
        <rect x="4" y="4" width="16" height="16" rx="2" />
        <path d="M4 10h16M4 15h16M10 4v16" />
      </>
    ),
    calc: (
      <>
        <rect x="5" y="3" width="14" height="18" rx="2" />
        <path d="M8 8h8M8 13h2M12 13h2M16 13h0M8 17h2M12 17h2" strokeLinecap="round" />
      </>
    ),
    route: (
      <>
        <circle cx="6" cy="18" r="2.2" />
        <circle cx="18" cy="6" r="2.2" />
        <path d="M8 18h5a5 5 0 0 0 5-5V8" strokeLinecap="round" strokeDasharray="2 3" />
      </>
    ),
    pen: (
      <>
        <path d="M4 20l4-1 10-10-3-3L5 16l-1 4Z" strokeLinejoin="round" />
      </>
    ),
    check: (
      <>
        <path d="m5 13 4 4L19 7" strokeLinecap="round" strokeLinejoin="round" />
      </>
    ),
    dot: <circle cx="12" cy="12" r="3" />,
  };
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.6">
      {paths[key] ?? paths.dot}
    </svg>
  );
}

export function TracePanel({ steps, running, total }: { steps: AgentStep[]; running?: boolean; total?: number }) {
  const [openStep, setOpenStep] = useState<number | null>(null);
  const slowest = Math.max(0.4, ...steps.map((step) => step.duration_ms));

  return (
    <div>
      <div className="mb-3 flex items-baseline justify-between">
        <Label>Agent trace</Label>
        <span className="num text-[10.5px] text-[var(--fg-faint)]">
          {steps.length} steps{total ? ` · ${ms(total)}` : ""}
        </span>
      </div>

      <ol className="relative space-y-0.5">
        <span
          className="absolute left-[6px] top-2 bottom-2 w-px"
          style={{ background: "var(--line)" }}
          aria-hidden="true"
        />
        {steps.map((step) => {
          const open = openStep === step.index;
          return (
            <li key={step.index} className="relative">
              <button
                type="button"
                onClick={() => setOpenStep(open ? null : step.index)}
                className="group flex w-full items-start gap-2.5 rounded-md px-1 py-1.5 text-left transition-colors hover:bg-[color-mix(in_oklab,var(--fg)_4%,transparent)]"
              >
                <span
                  className="relative z-10 mt-[3px] flex h-[13px] w-[13px] shrink-0 items-center justify-center rounded-full"
                  style={{ background: "var(--bg-surface)" }}
                >
                  <StepIcon name={step.name} status={step.status} />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="flex items-baseline justify-between gap-2">
                    <span className="truncate text-[12px] text-[var(--fg)]">{step.label}</span>
                    <span className="num shrink-0 text-[10px] text-[var(--fg-faint)]">{ms(step.duration_ms)}</span>
                  </span>
                  <span className="mt-0.5 block truncate text-[11px] leading-snug text-[var(--fg-faint)]">
                    {step.summary}
                  </span>
                  <span className="mt-1 block h-[2px] w-full overflow-hidden rounded-full" style={{ background: "var(--line)" }}>
                    <span
                      className="block h-full rounded-full"
                      style={{
                        width: `${Math.max(4, (step.duration_ms / slowest) * 100)}%`,
                        background:
                          step.status === "blocked" || step.status === "warn" ? "var(--color-rose)" : "var(--color-gold)",
                        opacity: 0.75,
                      }}
                    />
                  </span>
                </span>
              </button>
              {open && step.detail && Object.keys(step.detail).length > 0 && (
                <pre
                  className="animate-fade mb-2 ml-6 max-h-52 overflow-auto rounded-md p-2.5 text-[10.5px] leading-relaxed"
                  style={{ background: "var(--bg-raised)", border: "1px solid var(--line)", color: "var(--fg-dim)" }}
                >
                  {JSON.stringify(step.detail, null, 2)}
                </pre>
              )}
            </li>
          );
        })}
        {running && (
          <li className="flex items-center gap-2.5 px-1 py-1.5">
            <span className="relative z-10 flex h-[13px] w-[13px] items-center justify-center rounded-full" style={{ background: "var(--bg-surface)" }}>
              <span className="h-1.5 w-1.5 animate-pulse rounded-full" style={{ background: "var(--color-gold)" }} />
            </span>
            <span className="text-[11px] text-[var(--fg-faint)]">working…</span>
          </li>
        )}
      </ol>
    </div>
  );
}
