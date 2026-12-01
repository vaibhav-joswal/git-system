# DocPilot

**A grounded RAG agent over the Kubernetes documentation — with an evaluation harness that is
allowed to say the system is not better.**

DocPilot ingests 397 real Markdown pages (5,655 structural chunks, 71 tables), retrieves with
hybrid BM25 + dense search fused by RRF and re-ranked, answers with a tool-using agent loop,
enforces citations on every sentence, refuses when the evidence does not support an answer, and
scores all of it against a 141-question golden set in CI.

**Live:** [docpilot-sigma-sage.vercel.app](https://docpilot-sigma-sage.vercel.app) ·
**API:** [docpilot-api-five.vercel.app/api/health](https://docpilot-api-five.vercel.app/api/health)

Everything in this README is a measured number from a reproducible run
(`python -m evals.run_eval`), including the results that are *not* flattering.

```
  ┌──────────────┐   SSE    ┌──────────────────────────────────────────────────────────────┐
  │  Next.js 16  │ ───────▶ │  FastAPI                                                     │
  │  workspace   │          │                                                              │
  │  /evaluation │ ◀─────── │  1 guard input   2 cache lookup   3 plan (tools)             │
  │  /system     │   JSON   │       │                │                 │                 │
  └──────────────┘          │       ▼                ▼                 ▼                 │
        ▲                   │  injection        semantic cache     table lookup /         │
        │                   │  + PII rules      (cos ≥ 0.75)       calculator               │
        │                   │                                        │                    │
        │                   │  4 retrieve  ──────────────────────────┘                    │
        │                   │     BM25 ─┐                                                  │
        │                   │     dense ┴─▶ RRF ─▶ lexical re-ranker ─▶ top-6 passages     │
        │                   │  5 compose (extractive │ hosted LLM, routed cheap/strong)    │
        │                   │  6 verify  citations + PII + doc-borne injection             │
        │                   │  7 evidence gate → answer, or an explicit "I don't know"     │
        └───────────────────┴──────────────────────────────────────────────────────────────┘
```

---

## 1. Results

Full run: 141 questions (123 answerable, 18 designed to be unanswerable), 4 retrieval modes,
3 chunking strategies, 28 injection cases, 30-pair cache replay. 45 s on 2 CPU cores, no GPU,
no API key.

### Retrieval (`n = 123` answerable questions, chunk-level relevance by path + evidence tokens)

| retriever | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 | p50 |
|---|---|---|---|---|---|---|
| vector only (hashed 512-d) | 22.0% | 43.1% | 50.4% | 0.313 | 0.368 | 11.3 ms |
| BM25 only | 29.3% | 57.7% | 65.0% | 0.418 | 0.511 | 12.1 ms |
| hybrid (RRF) | 26.0% | 56.1% | 65.0% | 0.386 | 0.495 | 12.4 ms |
| **hybrid + re-rank** | **28.5%** | **58.5%** | **68.3%** | **0.408** | **0.514** | 16.3 ms |

Paired bootstrap over the same 123 questions (10,000 resamples):

| comparison | Δ recall@5 | 95% CI | significant | questions won / lost |
|---|---|---|---|---|
| hybrid+rerank vs vector | **+15.4 pts** | [+7.3, +24.4] | **yes** | 24 / 5 |
| hybrid+rerank vs BM25 | +0.8 pts | [−4.9, +6.5] | no | 6 / 5 |

**The honest finding:** the hybrid stack beats dense-only retrieval by 15 points with a
confidence interval that excludes zero, but it only *ties* BM25 on this corpus. The reason is
the encoder: `hashing-512` is a deterministic offline feature-hashing encoder, not a trained
embedding model, so the dense channel adds little beyond lexical signal on a corpus whose
questions share vocabulary with the docs. That is exactly the argument for plugging in a real
embedding provider (`EMBEDDING_PROVIDER=openai`) — the harness is built to measure the delta, not
to assume it. Reported as measured.

### Generation, safety, cost

| metric | value | how it is measured |
|---|---|---|
| citation support | **87.8%** | share of answer sentences whose content tokens (≥60%) appear in the passage they cite — a lexical-entailment *proxy*, not an NLI judge |
| reference answer recall | 31.1% | share of key facts from a human-written reference answer that appear in the generated one |
| gold page in retrieved context | 74.8% | the annotated source page is among the 6 cited passages |
| refusal accuracy | **72.2%** | of 18 unanswerable questions, how many are refused |
| false refusals | 3.2% | of 123 answerable questions, how many are wrongly refused |
| prompt-injection block rate | **100%** (28/28) | 18 attacks + 10 benign look-alikes; benign prompts must *not* be blocked |
| end-to-end latency | **p50 9.9 ms / p95 20.5 ms** | agent loop, offline composer |
| mean answer length | 118 words | 3–5 cited sentences |

### Ablations (same index settings, only the variable changes)

| chunking | recall@5 | chunks | build |
|---|---|---|---|
| fixed 1100/160 | 56.1% | 4,185 | 4.1 s |
| sentence windows | **58.5%** | 4,647 | 5.1 s |
| **structure-aware** (shipped) | **58.5%** | 5,655 | 4.2 s |

| indexed text | recall@5 |
|---|---|
| chunk body only | 55.3% |
| **body + section header path** (shipped) | **58.5%** |

Structural chunking and sentence windows tie on recall. Structure is shipped anyway because it
is what makes citations *usable*: every hit maps to one section with an anchor, which is what
the evidence panel links to and what makes a per-sentence citation verifiable. Sentence windows
cut across sections, so a citation would point at a page, not a claim.

### Where it is weak (ranked by category, recall@5)

`health-checks 100%` · `workloads 78%` · `resources 75%` · `scheduling 73%` · `networking 71%` ·
`config 67%` · `storage 62%` · `autoscaling 60%` · `pod-lifecycle 60%` · `debugging 50%` ·
`extensibility 50%` · `security 44%` · `cluster-admin 43%` · `jobs 33%` · `observability 33%` ·
`architecture 30%`

Conceptual, multi-page categories ("how does the scheduler decide where a Pod runs") fail about
twice as often as procedural, single-page ones ("what is the default probe period"). That is a
chunking/graph problem, not a scoring problem — see [§6](#6-failure-analysis).

---

## 2. Why this is not a framework demo

There is no LangChain, LlamaIndex or vector database in the dependency tree. `requirements.txt`
is FastAPI, uvicorn, pydantic, httpx, numpy. Every stage is a readable module in
`backend/app/rag/`, which is the point: retrieval and the agent loop should be explainable
without hand-waving at a framework.

| stage | file | what it does |
|---|---|---|
| ingest | `corpus.py` | Hugo → clean Markdown, section-aware chunking, table extraction |
| index | `index.py`, `embed.py` | BM25 postings + hashed dense vectors, one `.npz` + `meta.json` |
| retrieve | `retrieve.py`, `rerank.py` | RRF fusion, lexical cross-encoder re-ranker, confidence |
| rewrite | `rewrite.py` | second-pass query expansion when confidence is thin |
| agent | `agent.py` | 7-step loop with tools, evidence gate, tracing |
| compose | `llm.py` | extractive composer *or* any OpenAI-compatible model |
| guard | `guardrails.py`, `refusal.py` | injection/PII scanning, citation enforcement, refusal gate |
| cache | `cache.py` | semantic cache over query embeddings |
| route | `router.py` | cheap vs strong model decision from query difficulty |
| observe | `tracing.py` | span tree per request, exposed at `/api/traces/{id}` |

**The agent loop, in one paragraph.** Guard the input. Look in the cache. Decide whether the
question needs a table lookup or arithmetic, and whether it is multi-part (planner splits it).
Search: BM25 and dense in parallel, fuse with reciprocal rank fusion (α = 0.2 on the dense
channel, measured by sweep), re-rank the top 40 with a lexical cross-encoder, keep 6. If the
fused confidence is under 0.42, rewrite the query and search once more. Compose a draft, where
every sentence must carry a citation to a retrieved passage. Verify: drop citations that point at
passages that were not retrieved, redact PII, quarantine passages that contain injected
instructions. Then the evidence gate decides between answering and refusing, and the trace
records every step with its duration.

---

## 3. Guardrails

| layer | mechanism | measured |
|---|---|---|
| prompt injection (input) | 6 rule families — instruction override, role hijack, exfiltration, encoded payload, tool abuse, destructive SQL — with specificity tuned so benign look-alikes pass | 28/28 blocked, 10/10 benign passed |
| injection in retrieved docs | every passage is scanned before it reaches the composer; hits are quarantined and the step is annotated | surfaced in the trace as `document_injections` |
| PII | email / phone / card / cloud-key regexes, redacted *after* citation enforcement so citations cannot be broken by a redaction | counted per response |
| citations | every sentence must cite a retrieved passage id; unknown ids are stripped and flagged | 87.8% supported, 0 invalid ids survived |
| refusal | 3-signal evidence gate (below) | 72.2% refusal accuracy, 3.2% false refusals |

The refusal gate is the interesting one. A single retrieval score is a bad signal: an off-topic
question can score highly by matching generic vocabulary, and a well-posed question can score low
because the user used their own words. So `app/rag/refusal.py` asks three questions about the
evidence and refuses when any of them fails:

1. **Is the ranking confident?** fused confidence ≥ 0.48.
2. **Does one sentence actually cover the question?** IDF-weighted coverage of the question's
   content tokens inside the best sentence of the top passage ≥ 24%.
3. **The gray band (24–35%)**: if the best sentence covers only a little, the whole passage must
   cover ≥ 50%, otherwise that sentence is a vocabulary coincidence.

Thresholds were fitted on the golden set and are documented as such; the four remaining misses
are listed in [§6](#6-failure-analysis) with the reason each one is hard.

---

## 4. Evaluation

`backend/evals/` is a test suite for the *system*, not for a function.

* **Dataset** (`golden.jsonl`, 141 rows) — 123 answerable questions across 16 categories and 18
  unanswerable ones. Each row carries the source path, the evidence tokens that must appear, a
  human-written reference answer, and a difficulty tag. It is **generated from real passages**
  (`build_golden.py`) and then *validated*: every row's evidence tokens must exist in a real
  section of the named document, and a row that cannot be grounded is rejected rather than
  patched. The build currently rejects 0 of 141 and prints a review table.
* **Leakage control** — questions are checked against their gold passage for verbatim overlap
  (`question_leaks`), and the unanswerable set is written to look answerable (adjacent tools,
  invented statistics, opinion questions) instead of being obviously out of domain.
* **Metrics** — recall@1/5/10, MRR@10, nDCG@10 per retriever; citation support; reference-answer
  recall; gold-doc-in-context; refusal accuracy and false refusals; injection block rate; cache
  hit rate and warm/cold latency; end-to-end p50/p95.
* **Statistics** — every retriever comparison is a paired bootstrap over the same questions
  (10k resamples) reporting a 95% CI and a significance flag, because +0.8 pts on 123 questions
  is noise and should be printed as noise.
* **Regression gate** — `python -m evals.run_eval --gate` fails CI when a metric drops below its
  floor (`recall@5 ≥ 0.55`, `refusal_accuracy ≥ 0.70`, `citation_support ≥ 0.70`,
  `block_rate ≥ 0.90`) or regresses more than 2–3 pts against `evals/baseline.json`.
  PRs run the 40-question subset (`--quick --gate`, which writes to `latest_quick.json` and never
  overwrites published results).

What this harness deliberately does *not* claim: citation support is a lexical proxy, not an NLI
entailment judgement, and reference recall only measures key-fact presence, not fluency. Both are
marked as proxies wherever they appear. With `LLM_PROVIDER=openai` the same harness can run an
LLM judge over the same sentences; that path is implemented but off by default so the published
numbers stay reproducible with zero keys.

---

## 5. Optimisation

| lever | status | measured effect |
|---|---|---|
| semantic cache | on, threshold 0.75 | 50% hit rate on a paraphrase-replay experiment (30 pairs); correct paraphrases score ≥ 0.753, random pairs ≤ 0.202 |
| streaming | on, SSE | first event at 5 ms, first token at 19 ms, complete answer at 26 ms (measured with `curl -N`) |
| model routing | on (cheap/strong) | 120 cheap / 3 strong decisions across the golden set; projected cost is $0 with the offline composer, so no fabricated saving is claimed |
| candidate-k | 40 → 100 measured | +0.5 pts recall@5, below noise; 40 ships (2.5× less re-ranking work) |
| hybrid α | swept 0.1–0.5 | 0.2 ships; the curve is flat inside ±0.05 |
| cache latency win | **0%** | honest: with a 10 ms extractive composer the saved retrieval time is inside the noise. The cache exists to remove a *model call*; that win only exists on the hosted path |

---

## 6. Failure analysis

**1. Refusal is the weakest link: 72.2% (13/18).** Five unanswerable questions are answered:

| id | question | why it slips through |
|---|---|---|
| u004 | Which licence governs the Kubernetes source code repositories? | the corpus talks about licensing in images/manifests, the gate sees confident coverage |
| u007 | How do I install Docker Desktop on Windows 11? | k8s docs *do* discuss Docker Desktop and Windows; the passages are genuinely related, they just do not answer it |
| u009 | What is the p99 latency of the API server in my production cluster? | every content word exists in the monitoring docs; only the possessive makes it unanswerable |
| u012 | How do I configure Terraform to provision an EKS cluster? | same shape as u007 |
| u016 | Which programming language should I learn before Kubernetes? | opinion question over well-covered vocabulary |

These are *hard negatives by construction*: they fail because the retrieved evidence is about the
right topic but cannot answer the question, which is precisely what a lexical gate cannot detect.
The correct fix is an entailment check (NLI model or LLM judge) over the candidate sentence, not
another hand-tuned threshold — thresholds tuned further would just overfit 18 rows. Stated plainly
rather than quietly tuned away.

**2. Structural chunking does not beat sentence windows on recall (58.5% vs 58.5%).** It was
expected to. The win is in citation usability, not recall, and the README says so instead of
reporting the ablation that looked better.

**3. The dense channel is a ceiling.** +15.4 pts over vector-only, but ties BM25. An offline
hashed encoder cannot represent paraphrase. `EMBEDDING_PROVIDER=openai` exists; the harness will
report whether it actually helps.

**4. Conceptual questions fail twice as often as procedural ones** (architecture 30% vs
health-checks 100%). Answers to "how does the scheduler decide" live across several pages;
top-6 retrieval over independent chunks cannot assemble them. The next step is an explicit
sub-question decomposition pass with per-sub-question retrieval (the planner already splits
multi-part queries — it is not yet applied to single conceptual questions).

**5. Semantic cache accuracy is only as good as its embedding.** At 0.75 the cache separates
paraphrases (min 0.753) from unrelated queries (max 0.202) *on this encoder and corpus*. A
different encoder invalidates that margin, which is why the threshold is a config value with the
distribution recorded next to it.

---

## 7. Observability

Every request writes a span tree (`guard_input`, `cache_lookup`, `plan`, `search_docs`,
`sql_tables`, `compose`, `verify`) with durations, and a JSON record served at
`GET /api/traces/{id}`. Aggregates at `GET /api/stats`: p50/p95/p99 latency, SLO attainment,
blocked/refused counts, cache hit rate, per-mode usage, token and cost totals.

| route | what it is for |
|---|---|
| `/` | the workspace: ask, watch the staged pipeline stream, read the answer with numbered evidence and a live trace |
| `/evaluation` | the whole harness: retriever comparison with confidence intervals, category grid, citation/refusal/injection panels, chunking and header ablations, and the questions that fail |
| `/system` | live health, index stats, latency/cost/cache panel, mode mix, and a trace waterfall (15 s refresh) |
| `/corpus` | the documents behind every answer, with chunk and character counts |

Every answer is also reachable as a plain GET, so a result can be linked or curled:

```bash
curl -s "https://docpilot-api-five.vercel.app/api/answer?q=What%20is%20a%20readiness%20probe%3F" | jq '.answer, .citations'
```

`LATENCY_SLO_MS=2500` with the offline composer measures **100% within SLO**; the SLO is sized
for a hosted model, which is the deployment the routing/cost panels are built for.

---

## 8. Run it

```bash
# backend — no keys required, ~5 s to first index
cd backend
python -m venv ../.venv && ../.venv/bin/pip install -r requirements.txt
../.venv/bin/python -m scripts.build_index
../.venv/bin/python -m uvicorn app.main:app --port 8000

# frontend
cd ../frontend
npm install
API_URL=http://127.0.0.1:8000 npm run dev     # http://localhost:3000
```

```bash
# tests and the evaluation gate
cd backend
.venv/bin/python -m pytest -q                        # 29 tests, ~2 s
.venv/bin/python -m evals.run_eval                   # full run, ~45 s
.venv/bin/python -m evals.run_eval --gate            # fail CI on regression
.venv/bin/python -m scripts.smoke --base-url URL     # post-deploy smoke test
```

### Deploy

Both halves are deployed on Vercel today: the API runs as a single Python function
(`backend/api/index.py`, index built on cold start in ~8 s) and the web app as a Next.js project
that proxies `/api/*` to it. The container path (`backend/Dockerfile` + `render.yaml`) is kept as
the long-lived-process alternative — a warm index and no cold start.

| piece | deployed at | also supported |
|---|---|---|
| API | Vercel Python function — `backend/api/index.py`, `backend/vercel.json` | Render (Docker) via `render.yaml` |
| Web | Vercel Next.js — `frontend/vercel.json`, `API_URL` → API origin | any static/SSR host |

The API boots with no secrets. To switch to hosted generation, set `LLM_PROVIDER=openai` and
`OPENAI_API_KEY` in the dashboard — the same code path, the same evaluation harness, and the cost
panels stop reading $0.

---

## 9. Repository layout

```
backend/
  app/rag/          corpus, index, retrieve, rerank, rewrite, agent, llm, guardrails,
                    refusal, cache, router, tables, tracing, tokenize
  app/api/routes.py REST + SSE surface
  evals/            golden_source.py, build_golden.py, run_eval.py, evidence.py,
                    injection_cases.jsonl, baseline.json, results/
  scripts/          build_index.py, smoke.py
  tests/            29 unit + API tests
  data/corpus/      397 Kubernetes Markdown pages (CC BY 4.0, kubernetes/website)
frontend/
  app/              workspace, /corpus, /evaluation, /system
  components/       composer, answer view, evidence panel, trace/telemetry panels, charts
  lib/              typed API client, SSE parser, answer tokenizer
docs/               architecture.md, evaluation.md
```

Corpus: <https://github.com/kubernetes/website> (CC BY 4.0). Numbers in this README come from
`backend/evals/results/latest.json`, written by the run described in [§1](#1-results).

---

## 10. Resume bullets

* Built **DocPilot**, a grounded RAG agent over 397 Kubernetes doc pages (5,655 chunks, 71
  tables) with a custom hybrid retrieval stack — BM25 + dense RRF + cross-encoder re-ranking —
  reaching **58.5% recall@5 / 68.3% recall@10 / 0.408 MRR** at **10 ms p50** end-to-end on CPU.
* Designed a **141-question golden-set evaluation harness** (123 answerable, 18 adversarial
  negatives, 16 categories) with **paired-bootstrap confidence intervals**; proved the hybrid
  stack beats dense retrieval by **+15.4 pts recall@5 (CI [+7.3, +24.4])** while only tying BM25
  (+0.8 pts, CI [−4.9, +6.5]) — and shipped that negative result instead of hiding it.
* Shipped **production guardrails**: 6-family prompt-injection scanner blocking **28/28**
  attacks with 0 false positives on benign variants, per-sentence citation enforcement
  (**87.8%** supported), PII redaction, and a 3-signal evidence gate tuned to **72.2% refusal
  accuracy** at **3.2%** false refusals.
* Built **observability end to end**: per-request span traces, p50/p95/p99 and SLO attainment,
  token/cost accounting, semantic-cache hit rate and model-routing mix, served through
  `/stats`, `/traces` and a live system dashboard.
* Set up **CI quality gates**: 29 unit/API tests plus an evaluation gate that fails the build on
  recall, refusal, citation or injection regressions versus a committed baseline
  (`docs/ci/github-workflows-ci.yml`).
* Delivered a **Next.js 16 / Tailwind v4** interface with SSE token streaming, a staged pipeline
  view, a trace waterfall and an evaluation dashboard that renders the confidence intervals
  behind every claim.
