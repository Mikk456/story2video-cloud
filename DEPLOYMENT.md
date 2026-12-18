# Story2Video AI — Standalone Cloud Deployment Reference (`story2video-cloud`)

This document supplements `README.md` with storage boundaries, Render blueprint usage, and ephemeral GPU worker connection steps.

## 1. Storage & Checkpoint Persistence Boundaries

1. **Works Temporarily Without External Storage (Active Container Session):**
   - SQLite WAL database (`orchestrator_state.db`): job metadata, 12-stage checkpoints, transcription segments, story analysis, character/location profiles, scenes, and worker heartbeats.
   - Uploaded narration audio (`original_*`) and finished `final_output.mp4` awaiting HTTPS download by the Android client.
2. **Requires External Persistent Storage (Across Restarts / Rebuilds / Sleep Eviction):**
   - Retaining queued/paused job metadata, checkpoints, and un-downloaded MP4s across free-tier container resets.
   - If you mount a persistent volume (e.g. `/data`), set `S2V_STORAGE_MODE=persistent_volume` and `S2V_JOBS_DIR=/data/story2video_jobs`.

## 2. Render Free Web Service (Alternative Browser Deployment)

1. Upload `story2video-cloud` to GitHub.
2. Open **https://dashboard.render.com** → **New +** → **Blueprint** and select `render.yaml` from your repository root.
3. Supply `S2V_API_AUTH_TOKENS` and `S2V_WORKER_AUTH_TOKENS` when prompted, then deploy.
4. Note that Render free instances spin down when idle and wipe ephemeral container storage on spin-down/redeploy.

## 3. Ephemeral GPU Worker (`worker/cloud_worker.py`)

Run `worker/cloud_worker.py` only inside a remote GPU session (Kaggle / Google Colab) with CUDA >= 10 GB VRAM, `ffmpeg`, `whisper.cpp` (`ggml-small-q5_1.bin`), `Qwen2.5-1.5B-Instruct` quantized GGUF, and **Wan2.1 T2V-1.3B** (`Wan-Video/Wan2.1`). Set `S2V_ORCHESTRATOR_URL` (`https://...`) and `S2V_WORKER_TOKEN` in the notebook's secret/environment store before starting.
