"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { focusCitation } from "@/lib/bus";
import type { Answer } from "@/lib/types";
import { ms, pct } from "@/lib/format";
import { AnswerBody } from "@/lib/renderAnswer";
import { CopyButton, Label, Pill, Skeleton } from "./ui";

export function AnswerView({
  query,
  streamed,
  answer,
  pending,
  phase,
  error,
  onRetry,
}: {
  query: string;
  streamed: string;
  answer: Answer | null;
  pending: boolean;
  phase: "idle" | "retrieving" | "composing" | "done" | "error";
  error?: string | null;
  onRetry?: () => void;
}) {
  const [sent, setSent] = useState<"up" | "down" | null>(null);
  const [activeCite, setActiveCite] = useState<number | null>(null);
  const text = answer?.answer ?? streamed;
  const refused = answer?.refused ?? false;
  const blocked = answer?.blocked ?? false;

  const sendFeedback = async (verdict: "up" | "down") => {
    if (!answer) return;
    setSent(verdict);
    try {
      await api.feedback({ trace_id: answer.trace_id, verdict, query });
    } catch {
      setSent(null);
    }
  };

  if (phase === "error") {
    return (
      <div className="surface rounded-[16px] p-6">
        <Pill tone="rose">request failed</Pill>
        <p className="mt-3 text-[14px] text-[var(--fg)]">{error ?? "The backend did not respond."}</p>
        <p className="mt-1.5 text-[12.5px] text-[var(--fg-dim)]">
          Check that the FastAPI service is running and reachable at <code className="font-mono">/api</code>.
        </p>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="mt-4 rounded-md px-3 py-1.5 text-[12.5px] text-[var(--fg)]"
            style={{ border: "1px solid var(--line-strong)" }}
          >
            Try again
          </button>
        )}
      </div>
    );
  }

  return (
    <section
      className="surface relative overflow-hidden rounded-[16px]"
      style={{
        borderColor: refused
          ? "color-mix(in oklab, var(--color-rose) 32%, var(--line))"
          : "var(--line)",
      }}
    >
      <div
        className="flex items-center gap-2.5 border-b px-4 py-2.5 sm:px-5"
        style={{ borderColor: "var(--line)", background: "color-mix(in oklab, var(--bg-raised) 60%, transparent)" }}
      >
        <Label>{refused ? (blocked ? "blocked" : "no answer") : "answer"}</Label>
        <span className="h-3 w-px" style={{ background: "var(--line-strong)" }} />
        <span className="font-mono text-[10.5px] text-[var(--fg-faint)]">{answer?.model ?? "…"}</span>
        {answer && <Pill tone={refused ? "rose" : "mint"}>{answer.provider}</Pill>}
        <div className="ml-auto flex items-center gap-2">
          {answer && <span className="num hidden text-[10.5px] text-[var(--fg-faint)] sm:inline">{ms(answer.latency_ms)}</span>}
          {text && <CopyButton text={text} />}
        </div>
      </div>

      <div className="px-4 py-4 sm:px-5 sm:py-5">
        {refused && (
          <div className="mb-3 flex items-start gap-2.5 rounded-lg px-3 py-2.5" style={{ background: "color-mix(in oklab, var(--color-rose) 8%, transparent)", border: "1px solid color-mix(in oklab, var(--color-rose) 24%, transparent)" }}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--color-rose)" strokeWidth="1.6" className="mt-[2px] shrink-0">
              <circle cx="12" cy="12" r="9" />
              <path d="M12 8v5M12 16.2v.2" strokeLinecap="round" />
            </svg>
            <p className="text-[12px] leading-relaxed text-[var(--fg-dim)]">
              {blocked
                ? "The input guardrail stopped this request before retrieval or any model call."
                : "Retrieval confidence stayed under the evidence threshold, so the system is refusing rather than guessing."}
            </p>
          </div>
        )}

        {text ? (
          <div className={pending && phase !== "done" ? "caret" : ""}>
            <AnswerBody answer={text} onCite={(id) => focusCitation(id)} activeCite={activeCite} />
            {answer && (
              <span className="mt-3 flex flex-wrap items-center gap-1.5">
                <Label className="!text-[9px]">sources</Label>
                {answer.passages.slice(0, 8).map((passage) => (
                  <button
                    key={passage.id}
                    type="button"
                    onMouseEnter={() => setActiveCite(passage.id)}
                    onMouseLeave={() => setActiveCite(null)}
                    onClick={() => focusCitation(passage.id)}
                    className="num rounded-[4px] px-1.5 py-[1px] text-[10px] transition-colors"
                    style={{
                      border: "1px solid var(--line)",
                      color: "var(--fg-dim)",
                      background: activeCite === passage.id ? "color-mix(in oklab, var(--color-gold) 16%, transparent)" : "transparent",
                    }}
                    title={`${passage.title}${passage.section ? ` › ${passage.section}` : ""}`}
                  >
                    {passage.id}
                  </button>
                ))}
              </span>
            )}
          </div>
        ) : (
          <div className="space-y-2.5 py-1">
            <Skeleton className="h-3.5 w-[92%]" />
            <Skeleton className="h-3.5 w-[84%]" />
            <Skeleton className="h-3.5 w-[64%]" />
            <p className="pt-2 text-[11.5px] text-[var(--fg-faint)]">
              {phase === "retrieving" ? "Retrieving and reranking passages…" : "Composing a grounded answer…"}
            </p>
          </div>
        )}
      </div>

      {answer && (
        <div
          className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t px-4 py-2.5 sm:px-5"
          style={{ borderColor: "var(--line)" }}
        >
          <span className="flex items-center gap-1.5">
            <Label className="!text-[9px]">citation support</Label>
            <span className="num text-[10.5px] text-[var(--color-mint)]">
              {pct(Number(answer.guardrails?.output?.citation?.support_rate ?? 0), 0)}
            </span>
          </span>
          <span className="flex items-center gap-1.5">
            <Label className="!text-[9px]">passages</Label>
            <span className="num text-[10.5px] text-[var(--fg-dim)]">{answer.passages.length}</span>
          </span>
          <span className="flex items-center gap-1.5">
            <Label className="!text-[9px]">cost</Label>
            <span className="num text-[10.5px] text-[var(--fg-dim)]">${answer.cost_usd.toFixed(5)}</span>
          </span>

          <div className="ml-auto flex items-center gap-1">
            <Label className="mr-1 !text-[9px]">useful?</Label>
            {(["up", "down"] as const).map((verdict) => (
              <button
                key={verdict}
                type="button"
                onClick={() => sendFeedback(verdict)}
                aria-label={verdict === "up" ? "Mark answer as useful" : "Mark answer as not useful"}
                className="flex h-6 w-6 items-center justify-center rounded-md transition-colors"
                style={{
                  border: "1px solid var(--line)",
                  background: sent === verdict ? "color-mix(in oklab, var(--color-mint) 14%, transparent)" : "transparent",
                }}
              >
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke={sent === verdict ? "var(--color-mint)" : "var(--fg-faint)"}
                  strokeWidth="1.7"
                  style={{ transform: verdict === "down" ? "rotate(180deg)" : undefined }}
                >
                  <path d="M7 21V9l5-6 1.6 1a3 3 0 0 1 1.2 3.2L14 10h4.5a2.5 2.5 0 0 1 2.4 3L19 19a2 2 0 0 1-2 2H7Z" strokeLinejoin="round" />
                </svg>
              </button>
            ))}
            {sent && <span className="label ml-1 !text-[9px] text-[var(--color-mint)]">recorded</span>}
          </div>
        </div>
      )}
    </section>
  );
}
