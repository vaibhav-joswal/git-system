"use client";

import { useEffect, useMemo, useState } from "react";
import { Card, Label, Meter, Pill, SectionHeading, Skeleton } from "@/components/ui";
import { api } from "@/lib/api";
import { compact } from "@/lib/format";
import type { DocumentItem } from "@/lib/types";

export default function CorpusPage() {
  const [items, setItems] = useState<DocumentItem[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [limit, setLimit] = useState(36);

  useEffect(() => {
    let live = true;
    setLoading(true);
    api
      .documents({ limit: 400 })
      .then((payload) => {
        if (!live) return;
        setItems(payload.items);
        setTotal(payload.total);
      })
      .catch(() => live && setItems([]))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, []);

  const filtered = useMemo(() => {
    const needle = search.trim().toLowerCase();
    if (!needle) return items;
    return items.filter(
      (item) => item.title.toLowerCase().includes(needle) || item.rel_path.toLowerCase().includes(needle),
    );
  }, [items, search]);

  const maxChunks = Math.max(1, ...items.map((item) => item.chunks));
  const totalChunks = items.reduce((sum, item) => sum + item.chunks, 0);
  const totalChars = items.reduce((sum, item) => sum + item.chars, 0);

  return (
    <div className="animate-fade">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <SectionHeading
          eyebrow="corpus"
          title="The documents behind every answer"
          description="Real Kubernetes documentation — prose, tables, YAML manifests, deprecation notes and cross-references. Ingested structure-aware, so a citation points at a section rather than a blob."
        />
        <div className="flex gap-6">
          {[
            { label: "documents", value: total.toLocaleString() },
            { label: "passages", value: compact(totalChunks) },
            { label: "characters", value: compact(totalChars) },
          ].map((stat) => (
            <div key={stat.label}>
              <div className="num text-[18px] text-[var(--fg)]">{stat.value}</div>
              <Label className="!text-[9px]">{stat.label}</Label>
            </div>
          ))}
        </div>
      </div>

      <div className="mb-4 flex items-center gap-3">
        <div className="flex flex-1 items-center gap-2 rounded-lg px-3 py-2" style={{ border: "1px solid var(--line)", background: "var(--bg-surface)" }}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--fg-faint)" strokeWidth="1.7">
            <circle cx="11" cy="11" r="7" />
            <path d="m20 20-3.5-3.5" strokeLinecap="round" />
          </svg>
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Filter by title or path…"
            className="w-full bg-transparent text-[13px] text-[var(--fg)] outline-none placeholder:text-[var(--fg-faint)]"
          />
          {search && (
            <button type="button" onClick={() => setSearch("")} className="label hover:text-[var(--fg)]">
              clear
            </button>
          )}
        </div>
        <span className="num text-[11px] text-[var(--fg-faint)]">{filtered.length} shown</span>
      </div>

      {loading ? (
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 9 }).map((_, index) => (
            <Card key={index} className="p-3.5">
              <Skeleton className="mb-2 h-3 w-2/3" />
              <Skeleton className="mb-1.5 h-2.5 w-full" />
              <Skeleton className="h-2.5 w-1/3" />
            </Card>
          ))}
        </div>
      ) : (
        <>
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {filtered.slice(0, limit).map((item) => (
              <Card key={item.doc_id} className="group p-3.5 transition-colors hover:!border-[color-mix(in_oklab,var(--color-gold)_26%,var(--line))]">
                <div className="mb-1.5 flex items-start justify-between gap-2">
                  <h3 className="text-[13px] font-medium leading-snug text-[var(--fg)]">{item.title}</h3>
                  {item.url && (
                    <a
                      href={item.url}
                      target="_blank"
                      rel="noreferrer"
                      className="label shrink-0 opacity-0 transition-opacity group-hover:opacity-100 hover:text-[var(--fg)]"
                    >
                      open ↗
                    </a>
                  )}
                </div>
                <p className="truncate font-mono text-[10px] text-[var(--fg-faint)]">{item.rel_path}</p>
                <div className="mt-2.5 flex items-center gap-2">
                  <Meter value={item.chunks} max={maxChunks} color="var(--color-gold)" height={3} />
                  <span className="num shrink-0 text-[9.5px] text-[var(--fg-dim)]">{item.chunks}</span>
                </div>
              </Card>
            ))}
          </div>
          {filtered.length > limit && (
            <div className="mt-4 flex justify-center">
              <button
                type="button"
                onClick={() => setLimit((value) => value + 36)}
                className="rounded-full px-4 py-2 text-[12.5px] text-[var(--fg-dim)] transition-colors hover:text-[var(--fg)]"
                style={{ border: "1px solid var(--line)" }}
              >
                Load more
              </button>
            </div>
          )}
        </>
      )}

      <div className="mt-8 flex flex-wrap items-center gap-2">
        <Pill>structure-aware chunking</Pill>
        <Pill>hugo shortcodes stripped</Pill>
        <Pill>tables → sqlite</Pill>
        <Pill tone="mint">cc by 4.0</Pill>
      </div>
    </div>
  );
}
