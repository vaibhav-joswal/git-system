export const pct = (value: number, digits = 1) =>
  `${(value * 100).toFixed(digits).replace(/\.0$/, "")}%`;

export const ms = (value: number) => (value >= 1000 ? `${(value / 1000).toFixed(2)}s` : `${value.toFixed(value < 10 ? 1 : 0)}ms`);

export const usd = (value: number) => (value === 0 ? "$0" : value < 0.01 ? `$${value.toFixed(5)}` : `$${value.toFixed(3)}`);

export const compact = (value: number) =>
  new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(value);

export const relativeTime = (ts: number) => {
  const diff = Date.now() / 1000 - ts;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
};

export const tierColor = (tier?: string) =>
  tier === "strong" ? "var(--color-violet)" : tier === "cheap" ? "var(--color-mint)" : "var(--fg-faint)";

export const difficultyColor = (difficulty: string) => {
  const d = difficulty.toLowerCase();
  if (d === "hard") return "var(--color-violet)";
  if (d === "medium") return "var(--color-gold)";
  if (d === "easy") return "var(--color-mint)";
  return "var(--fg-faint)";
};

export const truncate = (text: string, max = 140) =>
  text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text;

export const titleCase = (value: string) =>
  value.replace(/(^|[-_\s])([a-z])/g, (_, sep, ch) => `${sep === "-" || sep === "_" ? " " : sep}${ch.toUpperCase()}`);
