---
title: Story2Video Cloud Orchestrator
emoji: 🎬
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Story2Video AI — Cloud Orchestrator Deployment Package (`story2video-cloud`)

This standalone repository contains the **CPU-only HTTPS cloud orchestrator** (plus the separate ephemeral GPU worker script) for **Story2Video AI**.

> **Architecture & Zero-Laptop-Compute Rules**
> - Your **Windows laptop** and **Android phone** never run Python, FastAPI, Whisper.cpp, Qwen2.5-1.5B-Instruct, FFmpeg, or Wan2.1.
> - This orchestrator runs **zero AI models**. It handles HTTPS API routing, Bearer authentication, job ownership isolation, SQLite checkpoint persistence, and MP4 delivery.
> - **Wan2.1 T2V-1.3B** remains the sole approved video-generation model and executes strictly on a decoupled remote GPU worker (`worker/cloud_worker.py`). When no verified GPU worker is active, jobs pause cleanly as `WAITING_FOR_FREE_COMPUTE`.

---

## 1. Included Package Structure

```text
story2video-cloud/
├── Dockerfile                        # CPU-only container (non-root UID 1000, port 7860/$PORT)
├── .dockerignore                     # Excludes tests, worker, caches, SQLite DBs, and secrets
├── .gitignore                        # Prevents committing .env, __pycache__, or workspace files
├── .env.example                      # Safe placeholder variables (zero real secrets)
├── start.sh                          # Container entrypoint bound to $PORT / $S2V_PORT
├── render.yaml                       # Render Web Service Blueprint (dockerContext: .)
├── requirements-orchestrator.txt     # Minimal CPU orchestrator Python dependencies
├── requirements.txt                  # Orchestrator deps + pytest/httpx for CI tests
├── DEPLOYMENT.md                     # Detailed deployment & storage durability reference
├── app/
│   ├── __init__.py
│   ├── main.py                       # FastAPI app, startup worker recovery, /, /health
│   ├── config.py                     # Pydantic settings (S2V_* env vars)
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py                 # /api/v1/health, /diagnostics, /cloud/status, /jobs/*, /workers/*
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py                # 12-stage schemas & diagnostic models
│   └── services/
│       ├── __init__.py
│       ├── auth.py                   # Constant-time Bearer token auth & owner isolation
│       ├── storage_manager.py        # Atomic SQLite WAL persistence & disk diagnostics
│       ├── worker_registry.py        # Ephemeral GPU worker heartbeat & VRAM verification
│       ├── job_manager.py            # Job lifecycle, disconnect recovery & MP4 streaming
│       ├── model_checker.py          # Resource & worker readiness reporting
│       ├── audio_processor.py        # Shared audio validation & worker helper
│       ├── audio_sync.py             # Narration timestamp synchronization helper
│       ├── qwen_engine.py            # Worker-side Qwen2.5-1.5B-Instruct helper
│       └── script_chunker.py         # Full-script overlap chunker
├── worker/
│   ├── __init__.py
│   ├── cloud_worker.py               # Remote GPU worker (Whisper -> Qwen -> Wan2.1 T2V-1.3B -> FFmpeg)
│   └── requirements-worker.txt       # Worker environment dependencies
└── tests/
    └── test_backend_pipeline.py      # Auth, ownership, SQLite persistence & recovery tests
```

---

## 2. GitHub Browser-Upload Instructions (No Git CLI or Windows CMD Needed)

1. Sign in to **https://github.com** in your browser and click **+** → **New repository**.
2. Name the repository `story2video-cloud`, choose **Private** (recommended) or **Public**, leave initialization checkboxes **unchecked**, and click **Create repository**.
3. On the new repository page, click **uploading an existing file**.
4. Extract `story2video-cloud.zip` on your computer/device, open the extracted `story2video-cloud` folder, and select **all files and folders inside it** (`app/`, `worker/`, `tests/`, `Dockerfile`, `start.sh`, `requirements-orchestrator.txt`, `README.md`, `render.yaml`, `.env.example`, `.dockerignore`, `.gitignore`).
5. Drag and drop them into the GitHub browser upload area.
   - *Verify before committing:* confirm `Dockerfile` and `app/` are at the **root** of the repository (not nested inside another subfolder), and confirm **no `.env` file** or `workspace_jobs/` folder is included.
6. Enter commit message `Initial Story2Video Cloud Orchestrator package` and click **Commit changes**.

---

## 3. Hugging Face Docker Space Deployment Instructions

> **Important Eligibility & Free-Tier Disclaimer:** Free hosting eligibility, account verification rules, CPU/RAM quotas, sleep timeouts, and hardware availability are controlled solely by Hugging Face (or your chosen host) and are **not guaranteed**. Do not assume permanent uptime, unlimited execution, or persistent disk on any free tier.

1. Sign in to **https://huggingface.co/spaces** in your browser and click **Create new Space**.
2. Configure the Space:
   - **Space name:** e.g. `story2video-orchestrator`
   - **License:** choose an open-source license (e.g. `apache-2.0` or `mit`)
   - **Space SDK:** select **Docker** → **Blank**
   - **Space hardware:** select CPU basic (if eligible on your account)
   - **Visibility:** **Private** or **Public**
3. Upload the contents of `story2video-cloud/` directly in the Space's **Files → Add file → Upload files** browser UI (preserving `Dockerfile`, `start.sh`, `requirements-orchestrator.txt`, `README.md`, and `app/` at the Space root), **or** connect your GitHub `story2video-cloud` repository.
   - Because this `README.md` already includes the `sdk: docker` and `app_port: 7860` YAML header at the top, Hugging Face Spaces detects the Docker port automatically.
4. Open your Space's **Settings → Variables and secrets** in the browser and create two **Secrets** (never paste real tokens into files):
   - **`S2V_API_AUTH_TOKENS`**: `user1:<long-random-user-secret>`
   - **`S2V_WORKER_AUTH_TOKENS`**: `worker1:<different-long-random-worker-secret>`
5. Wait for the container build log to finish and status to show **Running**.
6. Verify the public health endpoint in your browser:
   - `https://<your-hf-username>-<your-space-name>.hf.space/api/v1/health`
7. Copy your `https://...hf.space` base URL and the user token value into **Story2Video AI** on Android (**Settings → Remote HTTPS Backend URL** & **Cloud API Access Token**).

---

## 4. Health-Check & Diagnostics Endpoints

- `GET /api/v1/health` (also aliased at `GET /health` and `GET /`): Unauthenticated container liveness/readiness check reporting `orchestrator_status`, `storage_status`, `storage_is_persistent`, `ffmpeg_available`, `worker_registered`, and `auth_required` without exposing secrets.
- `GET /api/v1/diagnostics` (requires `Authorization: Bearer <user-token>`): Detailed deployment report covering orchestrator CPU/RAM/uptime, SQLite WAL & ephemeral vs. persistent storage boundaries, FFmpeg availability, and active verified GPU workers.

---

## 5. Required Environment Variables

See `.env.example` for all supported `S2V_*` variables. At minimum, configure `S2V_API_AUTH_TOKENS` and `S2V_WORKER_AUTH_TOKENS` in your cloud provider's Secrets UI while keeping `S2V_ALLOW_UNAUTHENTICATED_DEV=false`.
