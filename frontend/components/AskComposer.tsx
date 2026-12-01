"use client";

import clsx from "clsx";
import { useEffect, useRef, useState } from "react";

const MODES = [
  { id: "hybrid_rerank", label: "Hybrid + rerank", hint: "BM25 + dense fused, then re-scored by the lexical cross-encoder" },
  { id: "hybrid", label: "Hybrid", hint: "BM25 + dense with reciprocal rank fusion" },
  { id: "bm25", label: "BM25 only", hint: "Sparse keyword retrieval — the classic baseline" },
  { id: "vector", label: "Dense only", hint: "Offline hashed TF-IDF encoder, cosine similarity" },
];

export function AskComposer({
  onSubmit,
  busy,
  onCancel,
  initial = "",
  compact = false,
  mode,
  onMode,
}: {
  onSubmit: (question: string) => void;
  busy: boolean;
  onCancel: () => void;
  initial?: string;
  compact?: boolean;
  mode: string;
  onMode: (mode: string) => void;
}) {
  const [value, setValue] = useState(initial);
  const [focused, setFocused] = useState(false);
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (initial) {
      setValue(initial);
      ref.current?.focus();
    }
  }, [initial]);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    node.style.height = "auto";
    node.style.height = `${Math.min(node.scrollHeight, 200)}px`;
  }, [value]);

  const submit = () => {
    const question = value.trim();
    if (!question || busy) return;
    onSubmit(question);
  };

  return (
    <div
      className={clsx(
        "surface relative overflow-hidden rounded-[16px] transition-all duration-300",
        focused && "!border-[color-mix(in_oklab,var(--color-gold)_38%,var(--line))]",
      )}
      style={{
        boxShadow: focused
          ? "0 0 0 3px color-mix(in oklab, var(--color-gold) 10%, transparent), var(--shadow-card)"
          : undefined,
      }}
    >
      <div className="flex items-start gap-3 px-4 pt-3.5">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="var(--color-gold)" strokeWidth="1.6" className="mt-[3px] shrink-0">
          <path d="M12 3v3M12 18v3M3 12h3M18 12h3M6.3 6.3l2.1 2.1M15.6 15.6l2.1 2.1M17.7 6.3l-2.1 2.1M8.4 15.6l-2.1 2.1" strokeLinecap="round" />
          <circle cx="12" cy="12" r="3" />
        </svg>
        <textarea
          ref={ref}
          value={value}
          rows={compact ? 1 : 2}
          onChange={(event) => setValue(event.target.value)}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={(event) => {
            if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
              event.preventDefault();
              submit();
            }
            if (event.key === "Escape" && busy) onCancel();
          }}
          placeholder="Ask anything about Kubernetes — scheduling, networking, storage, security…"
          className="w-full resize-none bg-transparent text-[15px] leading-relaxed text-[var(--fg)] outline-none placeholder:text-[var(--fg-faint)]"
          style={{ maxHeight: 200 }}
        />
      </div>

      <div className="flex flex-wrap items-center gap-2 px-3 py-2.5">
        <div className="flex items-center gap-0.5 rounded-lg p-0.5" style={{ background: "var(--bg-raised)", border: "1px solid var(--line)" }}>
          {MODES.map((option) => (
            <button
              key={option.id}
              type="button"
              onClick={() => onMode(option.id)}
              title={option.hint}
              className="rounded-md px-2 py-1 text-[11px] transition-colors"
              style={{
                background: mode === option.id ? "color-mix(in oklab, var(--color-gold) 16%, transparent)" : "transparent",
                color: mode === option.id ? "var(--color-gold)" : "var(--fg-faint)",
              }}
            >
              {option.label}
            </button>
          ))}
        </div>

        <span className="label ml-1 hidden !text-[9px] lg:inline">
          {MODES.find((option) => option.id === mode)?.hint}
        </span>

        <div className="ml-auto flex items-center gap-2">
          <kbd className="num hidden rounded border px-1.5 py-0.5 text-[10px] text-[var(--fg-faint)] sm:block" style={{ borderColor: "var(--line)" }}>
            ⌘↵
          </kbd>
          {busy ? (
            <button
              type="button"
              onClick={onCancel}
              className="rounded-md px-3 py-1.5 text-[12.5px] text-[var(--fg-dim)] transition-colors hover:text-[var(--fg)]"
              style={{ border: "1px solid var(--line-strong)" }}
            >
              Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={submit}
              disabled={!value.trim()}
              className="group flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[12.5px] font-medium transition-all disabled:opacity-40"
              style={{
                background: "color-mix(in oklab, var(--color-gold) 92%, white)",
                color: "#15100a",
                boxShadow: "0 1px 0 rgba(255,255,255,0.3) inset, 0 8px 20px -12px rgba(237,184,101,0.7)",
              }}
            >
              Ask
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="transition-transform group-hover:translate-x-0.5">
                <path d="M5 12h13M13 6l6 6-6 6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
