# Architecture

DocPilot is a retrieval system, an agent loop, and the measurement around both. This document
describes the parts that cost thought: how documents become chunks, how chunks become a ranked
evidence set, how the loop decides when to stop, and where each number in the README comes from.

## 1. Shape

```
browser ──HTTPS──▶ Vercel (Next.js 16, App Router)
                     │  /api/* rewrite (server-side, no CORS in the browser path)
                     ▼
                  Render (FastAPI, single Docker container, no vector DB)
                     ├── index cache (.npz + meta.json, built at boot in ~4 s)
                     └── traces (JSON per request, in-memory ring buffer)
```

Two deployables, one repository, no managed vector store. The corpus is 5 MB of Markdown, so an
in-process index is not a compromise — it is the correct size of solution, and it makes the whole
system reproducible on a laptop and in CI.

## 2. Ingestion

Hugo-flavoured Markdown from `kubernetes/website` (`content/en/docs/{concepts,tasks,reference}`).

`corpus.py` performs a *lossless-but-readable* cleaning pass:

* front matter, HTML comments and Hugo shortcodes are removed, but `glossary_tooltip` keeps its
  `text=` payload (it carries real content: "phase", "kubelet", …);
* fenced code becomes `[code:yaml] … [/code]` blocks so retrieval can match a manifest without
  the chunker mistaking YAML for prose;
* anchors (`{#pod-phase}`) are stripped **without** eating the newline after them — a bug we
  shipped, observed as section names like `Interfaces > Score These plugins are used to rank…`,
  and fixed; the fix is visible in the section labels the UI shows;
* tables are extracted separately into a `TableStore` so `sql_tables` can answer
  "what is the default value of X" from rows, not from prose.

Chunking is **structure-aware**: H2/H3 boundaries define sections, sections are packed into
~1100-character windows with 160 characters of overlap, and every chunk keeps its section path
(`Scheduling Framework > Interfaces > Score`). Oversized single paragraphs are split by sentence
so no chunk exceeds the budget. Chunk ids are content-addressed (`sha1(doc_id + text)`), so
rebuilding the index is idempotent.

Metrics that ship in the UI come from this stage: 397 documents, 5,655 chunks, 71 tables, 24,055
term vocabulary, 13.6 MB on disk.

## 3. Retrieval

Two channels, one fusion, one re-ranker, one confidence.

**BM25** (`index.py`): classic Okapi over the tokenizer's output, with identifiers preserved
(`kube-apiserver` indexes both as a compound and as parts) and version strings kept intact.

**Dense** (`embed.py`): the offline encoder is a 512-dimension feature-hashing encoder with
sublinear TF weighting and L2 normalisation — deterministic, dependency-free, and *explicitly not
a trained model*. It exists so the repository can be evaluated with no API key and no network.
`EMBEDDING_PROVIDER=openai` swaps in a real encoder behind the same interface.

**Fusion**: reciprocal rank fusion, `score = Σ 1/(k + rank)` with `k = 60`, weighted α = 0.2 on
the dense channel. α and `candidate_k` were swept, the curve is flat within ±0.05 recall@5, and
the sweep is recorded rather than the winning number alone.

**Re-ranking** (`rerank.py`): a lexical cross-encoder scores (query, passage) pairs on six
features — query-term coverage, IDF mass, proximity of query terms, exact phrase hits, structural
bonus for a matching section title, and a quality prior. It re-orders the top 40 candidates and
the top 6 survive.

**Confidence** is a calibrated blend of the top score, the margin over the median and the mass of
matching IDF, used by the loop to decide whether to rewrite the query and by the refusal gate as
one of three signals.

## 4. The agent loop

```
guard_input → cache_lookup → plan → search_docs → (rewrite_query → search_docs)*
            → sql_tables → compose → verify → evidence gate → answer | refuse
```

* **plan** decides whether the query is multi-part (it splits it), whether it needs a table
  lookup, and whether it needs arithmetic. It is deterministic — a rule set, not a prompt — so the
  trace is reproducible and CI can assert on it.
* **search_docs** runs both channels, fuses, re-ranks, and reports per-stage timings
  (`rewrite`, `bm25`, `embed`, `dense`, `fuse`, `rerank`, `assemble`) that surface in the UI.
* **rewrite** runs at most once, only when fused confidence < 0.42; it expands the query with
  glossary and section-title variants and searches again, then keeps the better set.
* **compose** is either the extractive composer (`llm.py`, offline) or a hosted model. The
  extractive composer scores every candidate sentence with a passage-quality prior
  (keep ≥ 0.62 × best, top 3, + 0.28 × relative), penalises boilerplate ("In this page you will
  learn…"), and emits 3–5 sentences, each with a citation id.
* **verify** enforces citations (unknown ids stripped and counted), redacts PII, and quarantines
  passages that contained injected instructions.
* **evidence gate** (`refusal.py`) is the only stage allowed to overrule composition — see the
  README §3 for the three signals.

Streaming (`/api/query/stream`) emits `step`, `passages`, `token`, `done` events over SSE. The
frontend cannot use `EventSource` (it cannot POST), so `lib/api.ts` parses the event stream by
hand from a `fetch` body — the event names are the contract between the two deployables.

## 5. Caching and routing

The **semantic cache** keys on the query embedding and hits at cosine ≥ 0.75. That threshold is
not a guess: measured paraphrase pairs sit at min 0.753 / p10 0.841 / median 0.899, while random
pairs max out at 0.202. The distribution is recorded next to the constant because it is
encoder-specific.

The **router** scores query difficulty (length, multi-part structure, rare-term density, category
priors) and picks `cheap` or `strong`. On the offline path both are free, so routing's measured
effect is a tier mix (120 cheap / 3 strong), not a dollar figure. On the hosted path the same
decision removes ~40× the cost of a strong call.

## 6. Observability

`tracing.py` records a span tree per request with durations, status and attributes; the record is
served at `/api/traces/{id}` and summarised at `/api/stats`. The UI renders the same spans as a
waterfall, which is how the 16 ms re-rank cost became visible enough to argue about.

Cost accounting is explicit: prompt/completion tokens per answer, per-model prices in `llm.py`,
and a `cost_usd` field on every telemetry record. With the offline composer the number is
truthfully 0 — the panels show it rather than implying a saving that is not measured.

## 7. Deliberate limitations

* The offline encoder cannot represent paraphrase; the evaluation measures rather than hides it.
* The re-ranker is lexical and CPU-only: fast, explainable, and weaker than a cross-encoder
  transformer on conceptual questions.
* Traces are in-memory and per-instance on the free Render plan (ephemeral disk); a real
  deployment would export spans to Langfuse (`LANGFUSE_*` is already wired) or OTLP.
* Single-node index. At ~10⁵ chunks this design needs a pre-filtered ANN index — stated, not
  pretended.
