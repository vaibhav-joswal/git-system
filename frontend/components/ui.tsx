"use client";

import clsx from "clsx";
import { useEffect, useRef, useState, type ReactNode } from "react";

export function Label({ children, className }: { children: ReactNode; className?: string }) {
  return <span className={clsx("label", className)}>{children}</span>;
}

export function Card({
  children,
  className,
  as: Tag = "div",
  id,
}: {
  children: ReactNode;
  className?: string;
  as?: any;
  id?: string;
}) {
  return (
    <Tag id={id} className={clsx("surface rounded-[14px]", className)}>
      {children}
    </Tag>
  );
}

export function Pill({
  children,
  tone = "neutral",
  className,
  title,
}: {
  children: ReactNode;
  tone?: "neutral" | "gold" | "mint" | "violet" | "rose";
  className?: string;
  title?: string;
}) {
  const map = {
    neutral: { border: "var(--line-strong)", color: "var(--fg-dim)", bg: "transparent" },
    gold: { border: "color-mix(in oklab, var(--color-gold) 40%, transparent)", color: "var(--color-gold)", bg: "color-mix(in oklab, var(--color-gold) 10%, transparent)" },
    mint: { border: "color-mix(in oklab, var(--color-mint) 38%, transparent)", color: "var(--color-mint)", bg: "color-mix(in oklab, var(--color-mint) 10%, transparent)" },
    violet: { border: "color-mix(in oklab, var(--color-violet) 40%, transparent)", color: "var(--color-violet)", bg: "color-mix(in oklab, var(--color-violet) 10%, transparent)" },
    rose: { border: "color-mix(in oklab, var(--color-rose) 40%, transparent)", color: "var(--color-rose)", bg: "color-mix(in oklab, var(--color-rose) 10%, transparent)" },
  }[tone];
  return (
    <span
      title={title}
      className={clsx(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-[3px] font-mono text-[10px] uppercase tracking-[0.1em]",
        className,
      )}
      style={{ borderColor: map.border, color: map.color, background: map.bg }}
    >
      {children}
    </span>
  );
}

export function Dot({ color = "var(--color-mint)", pulse = false }: { color?: string; pulse?: boolean }) {
  return (
    <span className="relative inline-flex h-1.5 w-1.5 shrink-0">
      {pulse && (
        <span
          className="absolute inset-0 rounded-full"
          style={{ background: color, animation: "pulse-ring 2s ease-out infinite" }}
        />
      )}
      <span className="relative inline-flex h-1.5 w-1.5 rounded-full" style={{ background: color }} />
    </span>
  );
}

export function Meter({
  value,
  max = 1,
  color = "var(--color-gold)",
  height = 4,
  track = "color-mix(in oklab, var(--fg) 8%, transparent)",
}: {
  value: number;
  max?: number;
  color?: string;
  height?: number;
  track?: string;
}) {
  const ratio = Math.max(0, Math.min(1, value / max));
  return (
    <div className="w-full overflow-hidden rounded-full" style={{ height, background: track }}>
      <div
        className="h-full rounded-full transition-[width] duration-700"
        style={{ width: `${ratio * 100}%`, background: color }}
      />
    </div>
  );
}

export function Sparkline({
  values,
  width = 120,
  height = 28,
  color = "var(--color-gold)",
}: {
  values: number[];
  width?: number;
  height?: number;
  color?: string;
}) {
  if (values.length < 2) return <div style={{ width, height }} />;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const points = values.map((value, index) => {
    const x = (index / (values.length - 1)) * width;
    const y = height - ((value - min) / span) * (height - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  return (
    <svg width={width} height={height} className="overflow-visible">
      <polyline
        points={points.join(" ")}
        fill="none"
        stroke={color}
        strokeWidth="1.5"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle cx={points[points.length - 1].split(",")[0]} cy={points[points.length - 1].split(",")[1]} r="2" fill={color} />
    </svg>
  );
}

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1600);
    return () => clearTimeout(timer);
  }, [copied]);
  return (
    <button
      type="button"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
        } catch {
          setCopied(false);
        }
      }}
      className="label rounded-md px-2 py-1 transition-colors hover:text-[var(--fg)]"
      style={{ border: "1px solid var(--line)" }}
    >
      {copied ? "Copied" : label}
    </button>
  );
}

export function Tooltip({ text, children }: { text: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLSpanElement>(null);
  return (
    <span
      ref={ref}
      className="relative inline-flex"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
    >
      {children}
      {open && (
        <span
          role="tooltip"
          className="animate-fade pointer-events-none absolute bottom-full left-1/2 z-50 mb-2 w-max max-w-[240px] -translate-x-1/2 rounded-md px-2.5 py-1.5 text-[11px] leading-snug"
          style={{
            background: "var(--bg-float)",
            border: "1px solid var(--line-strong)",
            color: "var(--fg-dim)",
            boxShadow: "0 12px 30px -18px rgba(0,0,0,0.8)",
          }}
        >
          {text}
        </span>
      )}
    </span>
  );
}

export function SectionHeading({
  eyebrow,
  title,
  description,
  right,
}: {
  eyebrow?: string;
  title: ReactNode;
  description?: ReactNode;
  right?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4">
      <div className="max-w-2xl">
        {eyebrow && <Label className="mb-2 block">{eyebrow}</Label>}
        <h2 className="display text-[26px] text-[var(--fg)] sm:text-[32px]">{title}</h2>
        {description && <p className="mt-2 text-[13.5px] leading-relaxed text-[var(--fg-dim)]">{description}</p>}
      </div>
      {right}
    </div>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={clsx("skeleton rounded-md", className)} />;
}

export function EmptyHint({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed px-4 py-6 text-center text-[12.5px] text-[var(--fg-faint)]">
      {children}
    </div>
  );
}
