#!/usr/bin/env sh
set -eu

EFFECTIVE_PORT="${PORT:-${S2V_PORT:-7860}}"
EFFECTIVE_HOST="${S2V_HOST:-0.0.0.0}"
JOBS_DIR="${S2V_JOBS_DIR:-/app/workspace_jobs}"

mkdir -p "${JOBS_DIR}"

echo "[Story2Video Orchestrator] Starting v2.6.0 on ${EFFECTIVE_HOST}:${EFFECTIVE_PORT}"
echo "[Story2Video Orchestrator] Storage mode=${S2V_STORAGE_MODE:-auto}, jobs_dir=${JOBS_DIR}"

if [ -z "${S2V_API_AUTH_TOKENS:-}" ] && [ "${S2V_ALLOW_UNAUTHENTICATED_DEV:-false}" != "true" ]; then
  echo "[Story2Video Orchestrator] Note: S2V_API_AUTH_TOKENS is unset; protected endpoints will fail closed with 401 until configured."
fi

exec uvicorn app.main:app \
  --host "${EFFECTIVE_HOST}" \
  --port "${EFFECTIVE_PORT}" \
  --workers 1 \
  --proxy-headers
