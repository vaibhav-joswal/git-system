"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AskComposer } from "@/components/AskComposer";
import { AnswerView } from "@/components/AnswerView";
import { EvidencePanel } from "@/components/EvidencePanel";
import { TelemetryPanel } from "@/components/TelemetryPanel";
import { TracePanel } from "@/components/TracePanel";
import { Card, Dot, Label, Pill, SectionHeading } from "@/components/ui";
import { api, streamQuery } from "@/lib/api";
import { askQuestion, onAsk, takePendingQuestion } from "@/lib/bus";
import { difficultyColor, ms, pct } from "@/lib/format";
import type { AgentStep, Answer, EvalPayload, Example, HealthPayload, Passage } from "@/lib/types";

type Phase = "idle" | "retrieving" | "composing" | "done" | "error";

const STAGES = [
  { label: "Retrieve", detail: "BM25 + dense, fused with RRF" },
  { label: "Rerank", detail: "IDF coverage, proximity, structure" },
  { label: "Compose", detail: "Grounded synthesis, citation per claim" },
  { label: "Verify", detail: "Citation + PII check, refusal gate" },
];

export default function WorkspacePage() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid_rerank");
  const [phase, setPhase] = useState<Phase>("idle");
  const [steps, setSteps] = useState<AgentStep[]>([]);
  const [passages, setPassages] = useState<Passage[]>([]);
  const [streamed, setStreamed] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activePassage, setActivePassage] = useState<number | null>(null);
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [evaluation, setEvaluation] = useState<EvalPayload | null>(null);
  const [examples, setExamples] = useState<Example[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    api.evalLatest().then(setEvaluation).catch(() => setEvaluation(null));
    api
      .examples()
      .then((payload) => setExamples(payload.examples ?? []))
      .catch(() => undefined);
  }, []);

  // The backend answers in ~25 ms, which is faster than a human can read. Steps and tokens are
  // therefore revealed on a short queue: the pipeline strip reads like a pipeline, and the answer
  // is written out at reading speed instead of appearing all at once.
  const stepQueue = useRef<AgentStep[]>([]);
  const stepTimer = useRef<number | null>(null);
  const textQueue = useRef("");
  const textTimer = useRef<number | null>(null);
  const finalAnswer = useRef<Answer | null>(null);

  const clearTimers = useCallback(() => {
    if (stepTimer.current !== null) window.clearTimeout(stepTimer.current);
    if (textTimer.current !== null) window.clearTimeout(textTimer.current);
    stepTimer.current = null;
    textTimer.current = null;
    stepQueue.current = [];
    textQueue.current = "";
    finalAnswer.current = null;
  }, []);

  const finish = useCallback((payload: Answer) => {
    clearTimers();
    setAnswer(payload);
    setPassages(payload.passages);
    setSteps(payload.steps);
    setStreamed("");
    setPhase("done");
  }, [clearTimers]);

  const drainSteps = useCallback(() => {
    if (stepTimer.current !== null) return;
    const tick = () => {
      const next = stepQueue.current.shift();
      if (!next) {
        stepTimer.current = null;
        return;
      }
      setSteps((current) => [...current, next]);
      if (next.name === "compose") setPhase("composing");
      stepTimer.current = window.setTimeout(tick, 110);
    };
    stepTimer.current = window.setTimeout(tick, 0);
  }, []);

  const drainText = useCallback(() => {
    if (textTimer.current !== null) return;
    const tick = () => {
      if (!textQueue.current.length) {
        textTimer.current = null;
        if (finalAnswer.current) finish(finalAnswer.current);
        return;
      }
      // Reveal in proportion to the answer length so a long answer still lands in ~1.4 s.
      const total = finalAnswer.current?.answer.length ?? 600;
      const chunk = Math.max(4, Math.ceil(total / 80));
      const piece = textQueue.current.slice(0, chunk);
      textQueue.current = textQueue.current.slice(chunk);
      setStreamed((current) => current + piece);
      textTimer.current = window.setTimeout(tick, 16);
    };
    textTimer.current = window.setTimeout(tick, 0);
  }, [finish]);

  const run = useCallback(
    async (question: string, selectedMode = mode) => {
      abortRef.current?.abort();
      clearTimers();
      const controller = new AbortController();
      abortRef.current = controller;
      setQuery(question);
      setPhase("retrieving");
      setSteps([]);
      setPassages([]);
      setStreamed("");
      setAnswer(null);
      setError(null);

      try {
        await streamQuery(
          { query: question, mode: selectedMode, use_cache: true },
          (event) => {
            switch (event.type) {
              case "step":
                stepQueue.current.push(event.data);
                drainSteps();
                break;
              case "passages":
                setPassages(event.data);
                break;
              case "token":
                textQueue.current += event.data.text;
                drainText();
                break;
              case "done":
                finalAnswer.current = event.data;
                setPassages(event.data.passages);
                if (!textQueue.current.length && textTimer.current === null) {
                  finish(event.data);
                } else {
                  // safety net: never leave the view mid-typing if a timer is lost
                  window.setTimeout(() => {
                    if (finalAnswer.current) finish(finalAnswer.current);
                  }, 4000);
                }
                break;
              case "error":
                clearTimers();
                setError(event.data.message);
                setPhase("error");
                break;
              default:
                break;
            }
          },
          controller.signal,
        );
      } catch (exception) {
        if ((exception as Error)?.name === "AbortError") return;
        // Streaming can be unavailable behind some proxies/hosts; fall back to the buffered API.
        try {
          const payload = await api.query({ query: question, mode: selectedMode, use_cache: true });
          setPassages(payload.passages);
          finalAnswer.current = payload;
          stepQueue.current.push(...payload.steps);
          textQueue.current = payload.answer;
          drainSteps();
          drainText();
        } catch (fallbackError) {
          clearTimers();
          setError((fallbackError as Error)?.message ?? "Request failed");
          setPhase("error");
        }
      }
    },
    [mode, clearTimers, drainSteps, drainText, finish],
  );

  useEffect(() => clearTimers, [clearTimers]);

  useEffect(() => {
    const pending = takePendingQuestion();
    if (pending) run(pending);
    return onAsk((question) => run(question));
  }, [run]);

  useEffect(() => {
    if (phase === "done" && resultRef.current) {
      const top = resultRef.current.getBoundingClientRect().top + window.scrollY - 76;
      window.scrollTo({ top, behavior: "smooth" });
    }
  }, [phase]);

  const busy = phase === "retrieving" || phase === "composing";
  const showResults = phase !== "idle";

  const stats = [
    { label: "documents", value: health ? health.index.documents.toLocaleString() : "—" },
    { label: "passages", value: health ? health.index.chunks.toLocaleString() : "—" },
    { label: "tables", value: health ? String(health.index.tables) : "—" },
    { label: "recall@5", value: evaluation ? pct(evaluation.scores["recall@5"] ?? 0, 1) : "—" },
    { label: "p50", value: answer ? ms(answer.latency_ms) : evaluation ? ms(evaluation.summary.generation.latency_ms.p50) : "—" },
    { label: "citation support", value: evaluation ? pct(evaluation.summary.generation.citation_support, 0) : "—" },
  ];

  return (
    <div className="relative">
      {/* ambient backdrop */}
      <div className="pointer-events-none absolute inset-x-0 -top-6 h-[420px] overflow-hidden" aria-hidden="true">
        <div className="grid-lines absolute inset-0" />
        <div className="spotlight absolute inset-0" />
      </div>

      {!showResults && (
        <section className="relative animate-rise pt-10 sm:pt-16">
          <div className="mx-auto max-w-[820px] text-center">
            <div className="mb-5 inline-flex items-center gap-2 rounded-full px-3 py-1.5" style={{ border: "1px solid var(--line)" }}>
              <Dot pulse color="var(--color-mint)" />
              <span className="label !text-[9.5px] !tracking-[0.14em]">
                agentic rag · measured, not promised
              </span>
            </div>
            <h1 className="display text-[42px] leading-[1.02] text-[var(--fg)] sm:text-[64px]">
              Ask the docs.
              <br />
              <span className="italic" style={{ color: "var(--color-gold)" }}>
                Get the evidence.
              </span>
            </h1>
            <p className="mx-auto mt-5 max-w-[560px] text-[14.5px] leading-relaxed text-[var(--fg-dim)]">
              DocPilot answers over {health ? health.index.documents : "397"} pages of real Kubernetes documentation.
              Every claim is cited, weak evidence is refused, and the trace, latency and cost behind each answer are
              shown — not estimated.
            </p>
          </div>

          <div className="mx-auto mt-8 max-w-[820px]">
            <AskComposer onSubmit={run} busy={busy} onCancel={() => abortRef.current?.abort()} mode={mode} onMode={setMode} />
          </div>

          <div className="mx-auto mt-6 grid max-w-[980px] gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {examples.slice(0, 6).map((example, index) => (
              <button
                key={example.question}
                type="button"
                onClick={() => run(example.question)}
                className="group surface animate-rise rounded-[12px] p-3.5 text-left transition-all hover:-translate-y-0.5 hover:!border-[color-mix(in_oklab,var(--color-gold)_30%,var(--line))]"
                style={{ animationDelay: `${80 + index * 45}ms` }}
              >
                <div className="mb-2 flex items-center justify-between">
                  <Label className="!text-[9px]">{example.tag}</Label>
                  <span
                    className="font-mono text-[9px] uppercase tracking-[0.1em]"
                    style={{ color: difficultyColor(example.difficulty) }}
                  >
                    {example.difficulty}
                  </span>
                </div>
                <p className="text-[12.5px] leading-snug text-[var(--fg)] group-hover:text-[var(--fg)]">{example.question}</p>
              </button>
            ))}
          </div>

          <div className="mx-auto mt-10 max-w-[980px]">
            <div className="grid gap-px overflow-hidden rounded-[14px] sm:grid-cols-4" style={{ background: "var(--line)" }}>
              {STAGES.map((stage, index) => (
                <div key={stage.label} className="p-4" style={{ background: "var(--bg-surface)" }}>
                  <div className="mb-1.5 flex items-center gap-2">
                    <span className="num text-[10px] text-[var(--fg-faint)]">0{index + 1}</span>
                    <span className="text-[12.5px] text-[var(--fg)]">{stage.label}</span>
                  </div>
                  <p className="text-[11px] leading-snug text-[var(--fg-faint)]">{stage.detail}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="mx-auto mt-4 grid max-w-[980px] grid-cols-3 gap-px overflow-hidden rounded-[14px] sm:grid-cols-6" style={{ background: "var(--line)" }}>
            {stats.map((stat) => (
              <div key={stat.label} className="px-3 py-3.5 text-center" style={{ background: "var(--bg-surface)" }}>
                <div className="num text-[15px] text-[var(--fg)]">{stat.value}</div>
                <div className="label mt-1 !text-[8.5px]">{stat.label}</div>
              </div>
            ))}
          </div>
          <p className="mx-auto mt-3 max-w-[980px] text-center text-[10.5px] text-[var(--fg-faint)]">
            Metrics are produced by the evaluation suite in this repo — run{" "}
            <code className="font-mono text-[10.5px]">python -m evals.run_eval</code> to reproduce them.
          </p>
        </section>
      )}

      {showResults && (
        <div ref={resultRef} className="animate-fade">
          <div className="mb-4 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setPhase("idle");
                setAnswer(null);
                setStreamed("");
                setSteps([]);
                setPassages([]);
                setQuery("");
              }}
              className="label rounded-md px-2 py-1 transition-colors hover:text-[var(--fg)]"
              style={{ border: "1px solid var(--line)" }}
            >
              ← new question
            </button>
            <span className="ml-auto flex items-center gap-2">
              <span className="num hidden max-w-[52vw] truncate text-[11.5px] text-[var(--fg-dim)] sm:block">{query}</span>
              <Pill>{mode.replace("_", " + ")}</Pill>
            </span>
          </div>

          <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_340px]">
            <div className="min-w-0 space-y-4">
              <AnswerView
                query={query}
                streamed={streamed}
                answer={answer}
                pending={busy}
                phase={phase}
                error={error}
                onRetry={() => run(query)}
              />

              <section>
                <div className="mb-2.5 flex items-center justify-between">
                  <SectionHeading
                    eyebrow="retrieved context"
                    title={
                      <span className="text-[17px] sm:text-[19px]">
                        Evidence <span className="text-[var(--fg-faint)]">({passages.length})</span>
                      </span>
                    }
                  />
                  <span className="label hidden !text-[9px] sm:block">hover a citation to locate its source</span>
                </div>
                {passages.length === 0 && busy ? (
                  <div className="grid gap-2.5 sm:grid-cols-2">
                    {[0, 1, 2, 3].map((index) => (
                      <div key={index} className="surface rounded-[12px] p-3.5">
                        <div className="skeleton mb-2.5 h-3 w-1/3 rounded" />
                        <div className="skeleton mb-1.5 h-2.5 w-full rounded" />
                        <div className="skeleton mb-1.5 h-2.5 w-11/12 rounded" />
                        <div className="skeleton h-2.5 w-2/3 rounded" />
                      </div>
                    ))}
                  </div>
                ) : (
                  <EvidencePanel
                    passages={passages}
                    query={query}
                    active={activePassage}
                    onActive={setActivePassage}
                  />
                )}
              </section>
            </div>

            <aside className="min-w-0">
              <div className="lg:sticky lg:top-[76px] lg:max-h-[calc(100dvh-96px)] lg:overflow-y-auto lg:pr-1">
                <Card className="p-4">
                  <TelemetryPanel
                    answer={
                      answer ?? {
                        confidence: 0,
                        refused: false,
                        blocked: false,
                        model: "…",
                        provider: "…",
                        routing: {},
                        passages: [],
                        steps: [],
                        guardrails: {},
                        telemetry: { latency_ms: 0, cache_hit: false, cost_usd: 0 },
                        citations: {},
                        cache: {},
                        trace_id: "…",
                        retrieval_mode: mode,
                        latency_ms: 0,
                        cost_usd: 0,
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        answer: "",
                        suggested: [],
                      }
                    }
                  />
                </Card>
                <Card className="mt-3 p-4">
                  <TracePanel steps={steps} running={busy} total={answer?.latency_ms} />
                </Card>
              </div>
            </aside>
          </div>

          {phase === "done" && (
            <div className="mt-6 flex flex-wrap items-center gap-2">
              <Label className="!text-[9px]">try next</Label>
              {examples
                .filter((example) => example.question !== query)
                .slice(0, 3)
                .map((example) => (
                  <button
                    key={example.question}
                    type="button"
                    onClick={() => {
                      askQuestion(example.question);
                      run(example.question);
                    }}
                    className="rounded-full px-2.5 py-1 text-[11.5px] text-[var(--fg-dim)] transition-colors hover:text-[var(--fg)]"
                    style={{ border: "1px solid var(--line)" }}
                  >
                    {example.question.length > 58 ? `${example.question.slice(0, 58)}…` : example.question}
                  </button>
                ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
