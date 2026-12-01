# DocPilot API — one container, no external vector database, no GPU.
#
# The corpus (5 MB of Markdown) ships inside the image and the index is built at boot in
# ~4 seconds, so a deploy is a single artifact with no migration or seed step.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Dependencies first so the layer is cached across code changes.
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./

# Warm the index at build time so the first request after a cold start is not the slow one.
RUN python -m scripts.build_index

RUN useradd --create-home --uid 10001 docpilot && chown -R docpilot:docpilot /app
USER docpilot

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\",\"8000\")}/api/health',timeout=4)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
