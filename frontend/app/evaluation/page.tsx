import { EvaluationView } from "@/components/EvaluationView";
import type { EvalPayload } from "@/lib/types";

export const dynamic = "force-dynamic";

const API = process.env.API_URL ?? "http://127.0.0.1:8000";

export default async function EvaluationPage() {
  let initial: EvalPayload | null = null;
  try {
    const response = await fetch(`${API}/api/eval/latest`, {
      cache: "no-store",
      signal: AbortSignal.timeout(25000),
    });
    if (response.ok) initial = (await response.json()) as EvalPayload;
  } catch {
    initial = null; // the client view retries and shows a harmless empty state
  }
  return <EvaluationView initial={initial} />;
}
