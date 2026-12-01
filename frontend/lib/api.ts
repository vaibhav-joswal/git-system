import type { Answer, DocumentItem, EvalPayload, Example, HealthPayload, TraceRecord } from "./types";

const BASE = "/api";

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    cache: "no-store",
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}${detail ? ` — ${detail.slice(0, 200)}` : ""}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => json<HealthPayload>("/health"),
  examples: () => json<{ examples: Example[]; modes: string[]; pricing: Record<string, { input_per_m: number; output_per_m: number }> }>("/capabilities"),
  query: (body: { query: string; mode?: string; k?: number; use_cache?: boolean }) =>
    json<Answer>("/query", { method: "POST", body: JSON.stringify(body) }),
  documents: (params: { q?: string; limit?: number; offset?: number } = {}) => {
    const search = new URLSearchParams();
    if (params.q) search.set("q", params.q);
    if (params.limit) search.set("limit", String(params.limit));
    if (params.offset) search.set("offset", String(params.offset));
    return json<{ total: number; items: DocumentItem[] }>(`/documents?${search.toString()}`);
  },
  evalLatest: () => json<EvalPayload>("/eval/latest"),
  evalHistory: () => json<{ runs: { ts: string; scores: Record<string, number> }[]; latest?: EvalPayload }>("/eval/history"),
  golden: () => json<{ total: number; by_category: Record<string, number>; items: any[] }>("/golden"),
  traces: (limit = 12) => json<{ items: TraceRecord[]; summary: Record<string, unknown> }>(`/traces?limit=${limit}`),
  stats: () => json<Record<string, unknown>>("/stats"),
  feedback: (body: { trace_id: string; verdict: "up" | "down"; note?: string; query?: string }) =>
    json<{ status: string }>("/feedback", { method: "POST", body: JSON.stringify(body) }),
};

export type StreamEvent =
  | { type: "step"; data: Answer["steps"][number] }
  | { type: "passages"; data: Answer["passages"] }
  | { type: "token"; data: { text: string } }
  | { type: "done"; data: Answer }
  | { type: "error"; data: { message: string } }
  | { type: "end"; data: { trace_id: string | null } };

/** POST + SSE: EventSource cannot POST, so we parse the stream by hand. */
export async function streamQuery(
  body: { query: string; mode?: string; k?: number; use_cache?: boolean },
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${BASE}/query/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`${res.status} ${res.statusText}`);
  }
  // A proxy or serverless host can return the JSON answer instead of a stream (e.g. buffered
  // responses, unsupported streaming). Treat that as a non-streaming success rather than an error.
  if ((res.headers.get("content-type") ?? "").includes("application/json")) {
    const payload = (await res.json()) as Answer;
    onEvent({ type: "passages", data: payload.passages });
    onEvent({ type: "done", data: payload });
    onEvent({ type: "end", data: { trace_id: payload.trace_id } });
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      const lines = block.split("\n");
      const eventLine = lines.find((line) => line.startsWith("event: "));
      const dataLine = lines.find((line) => line.startsWith("data: "));
      if (!eventLine || !dataLine) continue;
      const type = eventLine.slice(7).trim() as StreamEvent["type"];
      try {
        const data = JSON.parse(dataLine.slice(6));
        onEvent({ type, data } as StreamEvent);
      } catch {
        continue;
      }
    }
  }
}
