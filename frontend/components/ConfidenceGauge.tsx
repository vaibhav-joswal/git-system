"use client";

import { useEffect, useState } from "react";

export function ConfidenceGauge({ value, threshold = 0.42 }: { value: number; threshold?: number }) {
  const [animated, setAnimated] = useState(0);
  useEffect(() => {
    const frame = requestAnimationFrame(() => setAnimated(value));
    return () => cancelAnimationFrame(frame);
  }, [value]);

  const size = 108;
  const stroke = 7;
  const radius = (size - stroke) / 2;
  // 240° sweep from 150° to 390°
  const start = 150;
  const sweep = 240;
  const circumference = (sweep / 360) * 2 * Math.PI * radius;
  const offset = circumference * (1 - Math.min(1, Math.max(0, animated)));
  const color = value >= 0.72 ? "var(--color-mint)" : value >= threshold ? "var(--color-gold)" : "var(--color-rose)";
  const label = value >= 0.72 ? "strong" : value >= threshold ? "moderate" : "weak";

  return (
    <div className="relative flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-0">
        <defs>
          <linearGradient id="gauge-grad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.55" />
            <stop offset="100%" stopColor={color} />
          </linearGradient>
        </defs>
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="color-mix(in oklab, var(--fg) 8%, transparent)"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${circumference} ${2 * Math.PI * radius}`}
          transform={`rotate(${start} ${size / 2} ${size / 2})`}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="url(#gauge-grad)"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${circumference} ${2 * Math.PI * radius}`}
          strokeDashoffset={offset}
          transform={`rotate(${start} ${size / 2} ${size / 2})`}
          style={{ transition: "stroke-dashoffset 900ms cubic-bezier(0.16,1,0.3,1)" }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="num text-[21px] font-medium text-[var(--fg)]">{Math.round(value * 100)}</span>
        <span className="label !text-[9px]">{label}</span>
      </div>
    </div>
  );
}
