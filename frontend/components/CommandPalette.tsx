"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";

type Item = { id: string; label: string; hint?: string; group: string; run: () => void };

export function CommandPalette({
  open,
  onClose,
  examples,
  onAsk,
}: {
  open: boolean;
  onClose: () => void;
  examples: { question: string; tag: string }[];
  onAsk: (question: string) => void;
}) {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const items: Item[] = useMemo(() => {
    const nav: Item[] = [
      { id: "nav-workspace", label: "Workspace", hint: "Ask a question", group: "Navigate", run: () => router.push("/") },
      { id: "nav-corpus", label: "Corpus", hint: "Browse indexed documents", group: "Navigate", run: () => router.push("/corpus") },
      { id: "nav-eval", label: "Evaluation", hint: "Quality, ablations, gate", group: "Navigate", run: () => router.push("/evaluation") },
      { id: "nav-system", label: "System", hint: "Telemetry and traces", group: "Navigate", run: () => router.push("/system") },
    ];
    const asks: Item[] = examples.slice(0, 6).map((example, index) => ({
      id: `ask-${index}`,
      label: example.question,
      hint: example.tag,
      group: "Ask",
      run: () => onAsk(example.question),
    }));
    return [...nav, ...asks];
  }, [examples, onAsk, router]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter((item) => `${item.label} ${item.hint ?? ""}`.toLowerCase().includes(q));
  }, [items, query]);

  useEffect(() => {
    if (open) {
      setQuery("");
      setCursor(0);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const handler = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
      if (event.key === "ArrowDown") {
        event.preventDefault();
        setCursor((value) => Math.min(value + 1, filtered.length - 1));
      }
      if (event.key === "ArrowUp") {
        event.preventDefault();
        setCursor((value) => Math.max(value - 1, 0));
      }
      if (event.key === "Enter" && filtered[cursor]) {
        event.preventDefault();
        filtered[cursor].run();
        onClose();
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [open, filtered, cursor, onClose]);

  if (!open) return null;

  let lastGroup = "";

  return (
    <div className="fixed inset-0 z-[90] flex items-start justify-center p-4 pt-[12vh]" role="dialog" aria-modal="true">
      <div className="absolute inset-0 animate-fade bg-black/55 backdrop-blur-[3px]" onClick={onClose} />
      <div
        className="animate-rise surface relative w-full max-w-[620px] overflow-hidden rounded-[16px]"
        style={{ background: "var(--bg-float)" }}
      >
        <div className="flex items-center gap-3 border-b px-4 py-3" style={{ borderColor: "var(--line)" }}>
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="var(--fg-faint)" strokeWidth="1.7">
            <circle cx="11" cy="11" r="7" />
            <path d="m20 20-3.5-3.5" strokeLinecap="round" />
          </svg>
          <input
            ref={inputRef}
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setCursor(0);
            }}
            placeholder="Search pages or ask a question…"
            className="w-full bg-transparent text-[14px] text-[var(--fg)] outline-none placeholder:text-[var(--fg-faint)]"
          />
          <kbd className="num rounded border px-1.5 py-0.5 text-[10px] text-[var(--fg-faint)]" style={{ borderColor: "var(--line)" }}>
            esc
          </kbd>
        </div>
        <div className="max-h-[52vh] overflow-y-auto py-1.5">
          {filtered.length === 0 && (
            <div className="px-4 py-6 text-center text-[13px] text-[var(--fg-faint)]">Nothing matches “{query}”.</div>
          )}
          {filtered.map((item, index) => {
            const showGroup = item.group !== lastGroup;
            lastGroup = item.group;
            return (
              <div key={item.id}>
                {showGroup && <div className="label px-4 pb-1 pt-3">{item.group}</div>}
                <button
                  type="button"
                  onMouseEnter={() => setCursor(index)}
                  onClick={() => {
                    item.run();
                    onClose();
                  }}
                  className="flex w-full items-center gap-3 px-4 py-2 text-left"
                  style={{
                    background: index === cursor ? "color-mix(in oklab, var(--color-gold) 12%, transparent)" : "transparent",
                  }}
                >
                  <span className="flex-1 truncate text-[13.5px] text-[var(--fg)]">{item.label}</span>
                  {item.hint && <span className="shrink-0 font-mono text-[10.5px] text-[var(--fg-faint)]">{item.hint}</span>}
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
