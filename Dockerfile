# Base image pinned by digest (python:3.12-slim, Python 3.12.16, pulled 19 Dec 2026).
# Refresh: docker pull python:3.12-slim && docker image inspect python:3.12-slim --format '{{index .RepoDigests 0}}'
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1

WORKDIR /app

# Dependencies first so this layer is cached. requirements.lock pins every package,
# including CPU-only PyTorch, to a SHA-256; pip refuses anything that does not match.
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY . .
RUN useradd --create-home --uid 10001 appuser && mkdir -p logs && chown -R appuser /app/logs
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"]
# One worker: each holds the models in memory. Cap open connections, drop idle
# keep-alives quickly and do not advertise the server version.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--no-server-header", "--limit-concurrency", "64", \
     "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "20"]
