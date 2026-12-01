"use client";

import { useEffect, useRef, useState } from "react";
import type { Passage } from "@/lib/types";
import { pct } from "@/lib/format";
import { onCitationFocus } from "@/lib/bus";
import { EmptyHint, Label, Meter, Pill } from "./ui";

function highlight(text: string, query?: string) {
  const terms = Array.from(
    new Set(
      (query ?? "")
        .toLowerCase()
        .replace(/[^a-z0-9\s-]/g, " ")
        .split(/\s+/)
        .filter((word) => word.length > 3),
    ),
  );
  if (terms.length === 0) return text;
  const pattern = new RegExp(`(${terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  return text.split(pattern).map((part, index) =>
    terms.includes(part.toLowerCase()) ? (
      <mark
        key={index}
        style={{
          background: "color-mix(in oklab, var(--color-gold) 22%, transparent)",
          color: "var(--fg)",
          borderRadius: 3,
          padding: "0 2px",
        }}
      >
        {part}
      </mark>
    ) : (
      part
    ),
  );
}

export function EvidencePanel({
  passages,
  query,
  active,
  onActive,
}: {
  passages: Passage[];
  query?: string;
  active: number | null;
  onActive: (id: number | null) => void;
}) {
  const [expanded, setExpanded] = useState<number | null>(null);
  const refs = useRef<Record<number, HTMLDivElement | null>>({});

  useEffect(() => {
    return onCitationFocus((id) => {
      setExpanded(id);
      const node = refs.current[id];
      if (node) {
        node.scrollIntoView({ behavior: "smooth", block: "center" });
        onActive(id);
        window.setTimeout(() => onActive(null), 2600);
      }
    });
  }, [onActive]);

  if (passages.length === 0) {
    return <EmptyHint>No passages retrieved for this question.</EmptyHint>;
  }

  return (
    <div className="grid gap-2.5 sm:grid-cols-2">
      {passages.map((passage) => {
        const isActive = active === passage.id;
        const isOpen = expanded === passage.id;
        return (
          <div
            key={passage.id}
            id={`passage-${passage.id}`}
            ref={(node) => {
              refs.current[passage.id] = node;
            }}
            className="group relative overflow-hidden rounded-[12px] p-3.5 transition-colors"
            style={{
              border: `1px solid ${isActive ? "color-mix(in oklab, var(--color-mint) 45%, transparent)" : "var(--line)"}`,
              background: isActive ? "color-mix(in oklab, var(--color-mint) 6%, var(--bg-surface))" : "var(--bg-surface)",
            }}
            onMouseEnter={() => onActive(passage.id)}
            onMouseLeave={() => onActive(null)}
          >
            <div className="flex items-start gap-2.5">
              <span
                className="num mt-[1px] flex h-[19px] w-[19px] shrink-0 items-center justify-center rounded-full text-[10px]"
                style={{
                  background: "color-mix(in oklab, var(--color-gold) 14%, transparent)",
                  border: "1px solid color-mix(in oklab, var(--color-gold) 34%, transparent)",
                  color: "var(--color-gold)",
                }}
              >
                {passage.id}
              </span>
              <div className="min-w-0 flex-1">
                <p className="truncate text-[12.5px] font-medium text-[var(--fg)]">{passage.title}</p>
                {passage.section && (
                  <p className="mt-0.5 truncate text-[10.5px] text-[var(--fg-faint)]">{passage.section}</p>
                )}
              </div>
              {passage.stage === "table" && <Pill tone="violet">sql</Pill>}
              {passage.quarantined && <Pill tone="rose">flagged</Pill>}
            </div>

            <p
              className="mt-2.5 text-[12px] leading-[1.6] text-[var(--fg-dim)]"
              style={
                isOpen
                  ? undefined
                  : { display: "-webkit-box", WebkitLineClamp: 4, WebkitBoxOrient: "vertical", overflow: "hidden" }
              }
            >
              {highlight(passage.text.slice(0, isOpen ? 4000 : 420), query)}
              {!isOpen && passage.text.length > 420 ? "…" : ""}
            </p>

            <div className="mt-3 flex items-center gap-2">
              <div className="flex-1">
                <div className="mb-1 flex items-center justify-between">
                  <Label className="!text-[9px]">relevance</Label>
                  <span className="num text-[9.5px] text-[var(--fg-dim)]">{pct(Math.min(1, passage.score), 0)}</span>
                </div>
                <Meter value={Math.min(1, passage.score)} color="var(--color-gold)" height={3} />
              </div>
              <button
                type="button"
                onClick={() => setExpanded(isOpen ? null : passage.id)}
                className="label shrink-0 rounded px-1.5 py-1 transition-colors hover:text-[var(--fg)]"
                style={{ border: "1px solid var(--line)" }}
              >
                {isOpen ? "less" : "more"}
              </button>
              {passage.url && (
                <a
                  href={passage.url}
                  target="_blank"
                  rel="noreferrer"
                  className="label shrink-0 rounded px-1.5 py-1 transition-colors hover:text-[var(--fg)]"
                  style={{ border: "1px solid var(--line)" }}
                  title={passage.rel_path}
                >
                  source ↗
                </a>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
