import { SystemView } from "@/components/SystemView";
import type { HealthPayload, TraceRecord } from "@/lib/types";

export const dynamic = "force-dynamic";

const API = process.env.API_URL ?? "http://127.0.0.1:8000";

type Metrics = { requests: number; cache_hit_rate: number };

async function safeJson<T>(path: string): Promise<T | null> {
  try {
    const response = await fetch(`${API}${path}`, { cache: "no-store", signal: AbortSignal.timeout(25000) });
    return response.ok ? ((await response.json()) as T) : null;
  } catch {
    return null;
  }
}

export default async function SystemPage() {
  const [health, stats, traces] = await Promise.all([
    safeJson<HealthPayload>("/api/health"),
    safeJson<{ metrics?: Metrics }>("/api/stats"),
    safeJson<{ items?: TraceRecord[] }>("/api/traces?limit=14"),
  ]);

  return (
    <SystemView
      initialHealth={health}
      initialMetrics={(stats?.metrics as never) ?? null}
      initialTraces={traces?.items ?? []}
    />
  );
}
