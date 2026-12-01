"""Runtime configuration.

Everything is environment-driven so the same image runs:
  * fully offline (deterministic encoder + extractive composer) for local dev, CI and the
    public demo, and
  * against hosted models (any OpenAI-compatible endpoint) when keys are present.

No key is ever required to boot the service or to run the evaluation suite.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent


def _b(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _i(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _f(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _s(name: str, default: str) -> str:
    raw = os.getenv(name)
    return default if raw is None or not raw.strip() else raw.strip()


@dataclass(frozen=True)
class Settings:
    # ---- paths -------------------------------------------------------------
    corpus_dir: Path = field(default_factory=lambda: Path(_s("CORPUS_DIR", str(BACKEND_DIR / "data" / "corpus"))))
    index_dir: Path = field(default_factory=lambda: Path(_s("INDEX_DIR", str(BACKEND_DIR / "data" / "index"))))
    golden_path: Path = field(default_factory=lambda: Path(_s("GOLDEN_PATH", str(BACKEND_DIR / "evals" / "golden.jsonl"))))
    eval_results_path: Path = field(
        default_factory=lambda: Path(_s("EVAL_RESULTS_PATH", str(BACKEND_DIR / "evals" / "results" / "latest.json")))
    )
    trace_dir: Path = field(default_factory=lambda: Path(_s("TRACE_DIR", str(BACKEND_DIR / "data" / "traces"))))

    # ---- providers ---------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: _s("LLM_PROVIDER", "offline"))  # offline | openai
    embedding_provider: str = field(default_factory=lambda: _s("EMBEDDING_PROVIDER", "hashing"))  # hashing | openai
    rerank_provider: str = field(default_factory=lambda: _s("RERANK_PROVIDER", "lexical"))  # lexical | cohere | cross-encoder

    openai_base_url: str = field(default_factory=lambda: _s("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    openai_api_key: str = field(default_factory=lambda: _s("OPENAI_API_KEY", ""))
    embed_model: str = field(default_factory=lambda: _s("EMBED_MODEL", "text-embedding-3-small"))
    embed_dim: int = field(default_factory=lambda: _i("EMBED_DIM", 512))

    # model routing: cheap model for easy queries, strong model for hard ones
    model_cheap: str = field(default_factory=lambda: _s("MODEL_CHEAP", "gpt-4o-mini"))
    model_strong: str = field(default_factory=lambda: _s("MODEL_STRONG", "gpt-4o"))
    cohere_api_key: str = field(default_factory=lambda: _s("COHERE_API_KEY", ""))
    cohere_rerank_model: str = field(default_factory=lambda: _s("COHERE_RERANK_MODEL", "rerank-english-v3.0"))

    # ---- retrieval ---------------------------------------------------------
    chunk_strategy: str = field(default_factory=lambda: _s("CHUNK_STRATEGY", "structure"))  # fixed | sentence | structure
    chunk_chars: int = field(default_factory=lambda: _i("CHUNK_CHARS", 1100))
    chunk_overlap: int = field(default_factory=lambda: _i("CHUNK_OVERLAP", 160))
    retrieval_mode: str = field(default_factory=lambda: _s("RETRIEVAL_MODE", "hybrid_rerank"))
    top_k: int = field(default_factory=lambda: _i("TOP_K", 6))
    candidate_k: int = field(default_factory=lambda: _i("CANDIDATE_K", 40))
    rrf_k: int = field(default_factory=lambda: _i("RRF_K", 60))
    hybrid_alpha: float = field(default_factory=lambda: _f("HYBRID_ALPHA", 0.2))  # weight on dense score

    # ---- agent / guardrails ------------------------------------------------
    max_agent_steps: int = field(default_factory=lambda: _i("MAX_AGENT_STEPS", 4))
    min_evidence_score: float = field(default_factory=lambda: _f("MIN_EVIDENCE_SCORE", 0.42))
    refusal_confidence: float = field(default_factory=lambda: _f("REFUSAL_CONFIDENCE", 0.48))
    refusal_sentence_coverage: float = field(
        default_factory=lambda: _f("REFUSAL_SENTENCE_COVERAGE", 0.24)
    )
    refusal_gray_sentence_coverage: float = field(
        default_factory=lambda: _f("REFUSAL_GRAY_SENTENCE_COVERAGE", 0.35)
    )
    refusal_passage_coverage: float = field(
        default_factory=lambda: _f("REFUSAL_PASSAGE_COVERAGE", 0.50)
    )
    require_citations: bool = field(default_factory=lambda: _b("REQUIRE_CITATIONS", True))
    guardrails_enabled: bool = field(default_factory=lambda: _b("GUARDRAILS_ENABLED", True))
    redact_pii: bool = field(default_factory=lambda: _b("REDACT_PII", True))

    # ---- cache / ops -------------------------------------------------------
    semantic_cache_enabled: bool = field(default_factory=lambda: _b("SEMANTIC_CACHE_ENABLED", True))
    semantic_cache_threshold: float = field(default_factory=lambda: _f("SEMANTIC_CACHE_THRESHOLD", 0.75))
    semantic_cache_size: int = field(default_factory=lambda: _i("SEMANTIC_CACHE_SIZE", 512))
    latency_slo_ms: int = field(default_factory=lambda: _i("LATENCY_SLO_MS", 2500))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip()
            for o in _s(
                "CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000,https://*.vercel.app",
            ).split(",")
            if o.strip()
        )
    )
    langfuse_public_key: str = field(default_factory=lambda: _s("LANGFUSE_PUBLIC_KEY", ""))
    langfuse_secret_key: str = field(default_factory=lambda: _s("LANGFUSE_SECRET_KEY", ""))
    langfuse_host: str = field(default_factory=lambda: _s("LANGFUSE_HOST", "https://cloud.langfuse.com"))

    @property
    def llm_is_hosted(self) -> bool:
        return self.llm_provider == "openai" and bool(self.openai_api_key)

    @property
    def fingerprint(self) -> str:
        """Stable identifier for the active index configuration (used by the cache + evals)."""
        return f"{self.chunk_strategy}-{self.chunk_chars}-{self.embedding_provider}-{self.embed_dim}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
