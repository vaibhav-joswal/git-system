# Deployment

Two deployables, no managed database, no vector service, no scheduler.

| piece | host | root | config |
|---|---|---|---|
| `frontend/` | Vercel (Next.js) | `frontend` | `frontend/vercel.json` |
| `backend/` | Vercel (Python function) — **current live deploy** | `backend` | `backend/vercel.json` + `backend/api/index.py` |
| `backend/` | Render (Docker) — long-lived alternative | repository root | `render.yaml` + `backend/Dockerfile` |

## 0. What is live

* Web: <https://docpilot-sigma-sage.vercel.app> (project `docpilot`, root `frontend`)
* API: <https://docpilot-api-five.vercel.app/api/health> (project `docpilot-api`, root `backend`)

Both deploy from the `arena/39ea88ee-git-system` branch of `vaibhav-joswal/git-system`. The API
function rebuilds the index on a cold start (~8 s) because the serverless filesystem is read-only
apart from `/tmp`; everything else is identical to the container (`CORPUS_DIR`/`GOLDEN_PATH` still
resolve inside the bundle, thanks to `includeFiles`).

```
GET  /api/answer?q=what+is+a+readiness+probe    # GET twin of POST /query, for links and smoke tests
```

## 1. Backend → Render

1. Dashboard → **New → Blueprint** → select this repository. Render reads `render.yaml` and
   creates the `docpilot-api` web service from `backend/Dockerfile`.
2. Wait for the first build (~90 s: install deps, warm the index with
   `python -m scripts.build_index`). Health check is `GET /api/health`.
3. Copy the service URL, e.g. `https://docpilot-api.onrender.com`.
4. Verify from anywhere:

   ```bash
   cd backend && python -m scripts.smoke --base-url https://docpilot-api.onrender.com
   ```

Notes

* The image ships the corpus (5 MB) and builds the 5,655-chunk index at build time, so a cold
  start is a container start, not an indexing job.
* `TRACE_DIR=/tmp/docpilot-traces` because the free plan has an ephemeral disk. Spans are also
  exportable to Langfuse by setting `LANGFUSE_*`.
* Free instances sleep after inactivity; the first request after a sleep takes ~30 s. The frontend
  handles that (server-rendered routes fall back to client-side fetch on timeout).

### Optional: hosted generation

Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in the Render dashboard. Nothing else changes:
the router starts choosing `cheap` vs `strong`, the cost panels stop reading $0, and
`python -m evals.run_eval` measures the hosted path against the same golden set.

## 2. Frontend → Vercel

1. **Add New → Project** → import this repository.
2. Set **Root Directory** to `frontend`. Framework preset: Next.js (auto-detected).
3. Environment variable: `API_URL=https://docpilot-api.onrender.com`.
4. Deploy. `vercel.json` pins `npm ci`, `npm run build` and the security headers.

`API_URL` is used twice:

* `next.config.ts` rewrites `/api/:path*` to `${API_URL}/api/:path*`, so the browser only ever
  talks to its own origin (no CORS in the request path);
* `/evaluation` and `/system` fetch their data server-side at request time, then hydrate.

If `API_URL` is missing, those two routes fall back to client-side fetching through the rewrite,
which still works on localhost.

## 3. Local

```bash
# terminal 1
cd backend && ../.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# terminal 2
cd frontend && API_URL=http://127.0.0.1:8000 npm run dev
```

## 4. CI

`docs/ci/github-workflows-ci.yml` runs on every push and PR — copy it to
`.github/workflows/ci.yml` to activate it. (It lives outside `.github/workflows/` because the
GitHub App used to push from this workspace lacks the `workflows` scope; with a full-scope token
or the GitHub UI you can move it back.)

* **backend** — 29 tests, index build, evaluation gate (`--quick --gate` on PRs, full `--gate` on
  `main`), then boots the API and runs `scripts/smoke.py` against it.
* **frontend** — `npm ci`, `tsc --noEmit`, `next build`.

The evaluation gate is what makes "the numbers did not regress" a build condition instead of a
promise: floors of `recall@5 ≥ 0.55`, `refusal_accuracy ≥ 0.70`, `citation_support ≥ 0.70`,
`block_rate ≥ 0.90`, plus a 2–3 pt regression tolerance against `evals/baseline.json`.
