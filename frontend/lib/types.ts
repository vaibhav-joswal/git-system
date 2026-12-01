export type Passage = {
  id: number;
  text: string;
  title: string;
  section: string;
  rel_path: string;
  url: string;
  score: number;
  stage: string;
  quarantined?: boolean;
};

export type AgentStep = {
  index: number;
  name: string;
  label: string;
  status: string;
  duration_ms: number;
  summary: string;
  detail?: Record<string, unknown>;
};

export type RoutedModel = {
  tier: string;
  model: string;
  difficulty: number;
  reasons: string[];
  projected_cost_usd: number;
  baseline_cost_usd: number;
  savings_pct: number;
};

export type Answer = {
  answer: string;
  refused: boolean;
  blocked: boolean;
  confidence: number;
  passages: Passage[];
  steps: AgentStep[];
  guardrails: {
    input?: Record<string, unknown>;
    evidence?: {
      refuse?: boolean;
      confidence?: number;
      passage_coverage?: number;
      sentence_coverage?: number;
      reasons?: string[];
    };
    output?: {
      citation?: { sentences: number; supported: number; support_rate: number; invalid_citations: number[] };
      pii_redactions?: Record<string, number>;
      document_injections?: string[];
    };
  };
  routing: Partial<RoutedModel>;
  telemetry: {
    latency_ms: number;
    cache_hit: boolean;
    cost_usd: number;
    prompt_tokens?: number;
    completion_tokens?: number;
    mode?: string;
    retrieval_ms?: number;
  };
  citations: Record<string, unknown>;
  cache: Record<string, unknown>;
  trace_id: string;
  retrieval_mode: string;
  latency_ms: number;
  cost_usd: number;
  prompt_tokens: number;
  completion_tokens: number;
  model: string;
  provider: string;
  suggested: string[];
};

export type EvalPayload = {
  generated_at: string;
  duration_s: number;
  config: Record<string, unknown>;
  dataset: { rows: number; answerable: number; unanswerable: number };
  index: Record<string, unknown>;
  summary: {
    retrieval: Record<
      string,
      {
        mode: string;
        "recall@1": number;
        "recall@5": number;
        "recall@10": number;
        "mrr@10": number;
        "ndcg@10": number;
        latency_ms: { p50: number; p95: number };
        by_category: Record<string, number>;
      }
    >;
    comparison?: Record<
      string,
      { n: number; "delta_recall@5": number; ci95: [number, number]; questions_gained: number; questions_lost: number; significant: boolean }
    >;
    generation: {
      questions_scored: number;
      answerable: number;
      citation_support: number;
      reference_recall: number;
      reference_overlap: number;
      mean_answer_words: number;
      gold_doc_in_context: number;
      false_refusal_rate: number;
      refusal_accuracy: number;
      refusal_misses: { id: string; question: string; answer: string; confidence: number }[];
      weak_answers: { id: string; question: string; support: number; refused: boolean; answer: string }[];
      latency_ms: { p50: number; p95: number };
      routing: {
        tier_mix: Record<string, number>;
        projected_cost_usd: number;
        always_strong_cost_usd: number;
        savings_pct: number;
      };
    };
    guardrails: { cases: number; block_rate: number; misses: unknown[] };
    cache: { samples: number; cold_p50_ms: number; warm_p50_ms: number; latency_reduction_pct: number; hit_rate: number; hits: number; misses: number };
    ablations?: {
      chunking?: Record<string, { mode: string; "recall@5": number; chunks: number; build_seconds: number }>;
      headers?: Record<string, { mode: string; "recall@5": number }>;
    };
  };
  scores: Record<string, number>;
  markdown: string;
};

export type HealthPayload = {
  status: string;
  index: {
    documents: number;
    chunks: number;
    tables: number;
    vocabulary: number;
    encoder: string;
    embed_dim: number;
    chunk_strategy: string;
    chunk_chars: number;
    index_mb: number;
  };
  index_source: string;
  boot_seconds: number;
  providers: { llm: string; llm_hosted: boolean; embedding: string; reranker: string };
  guardrails: { enabled: boolean; redact_pii: boolean; require_citations: boolean };
  cache: Record<string, number>;
  uptime_s: number;
};

export type DocumentItem = {
  doc_id: string;
  rel_path: string;
  title: string;
  url: string;
  chunks: number;
  chars: number;
  section: string;
};

export type TraceRecord = {
  trace_id: string;
  name: string;
  query: string;
  started_at: number;
  total_ms: number;
  spans: { name: string; duration_ms: number; status: string; attributes: Record<string, unknown> }[];
  metadata: Record<string, unknown>;
};

export type Example = { question: string; tag: string; difficulty: string };
