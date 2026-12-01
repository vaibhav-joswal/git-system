export function Logo({ size = 26 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <rect x="1" y="1" width="30" height="30" rx="9" stroke="var(--line-strong)" />
      <path d="M11 9.5v13" stroke="var(--color-gold)" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M21 9.5v13" stroke="var(--color-gold)" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M11 9.5h3.2M11 22.5h3.2M21 9.5h-3.2M21 22.5h-3.2" stroke="var(--color-gold)" strokeWidth="1.6" strokeLinecap="round" opacity="0.55" />
      <circle cx="16" cy="16" r="2.4" fill="var(--color-mint)" />
      <circle cx="16" cy="16" r="5.2" stroke="var(--color-mint)" strokeOpacity="0.35" />
    </svg>
  );
}

export function Wordmark({ compact = false }: { compact?: boolean }) {
  return (
    <span className="flex items-baseline gap-2">
      <span className="display text-[19px] leading-none tracking-tight text-[var(--fg)]">DocPilot</span>
      {!compact && <span className="label hidden sm:inline">v1.0</span>}
    </span>
  );
}
