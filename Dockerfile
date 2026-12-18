FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    S2V_HOST=0.0.0.0 \
    S2V_PORT=7860 \
    S2V_JOBS_DIR=/app/workspace_jobs \
    S2V_STORAGE_MODE=auto \
    S2V_ALLOW_UNAUTHENTICATED_DEV=false

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg curl && \
    rm -rf /var/lib/apt/lists/*

# Non-root UID 1000 (required by Hugging Face Spaces Docker runtime and good container practice)
RUN useradd -m -u 1000 appuser

WORKDIR /app

COPY requirements-orchestrator.txt ./
RUN pip install --no-cache-dir -r requirements-orchestrator.txt

COPY app ./app
COPY start.sh ./start.sh

RUN mkdir -p /app/workspace_jobs && \
    chmod +x /app/start.sh && \
    chown -R appuser:appuser /app

USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD sh -c 'curl -fsS "http://127.0.0.1:${PORT:-${S2V_PORT:-7860}}/api/v1/health" || exit 1'

CMD ["./start.sh"]
