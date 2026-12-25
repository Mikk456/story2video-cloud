from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from app.config import BackendSettings
from app.models.schemas import StorageDiagnosticDto


class StorageManager:
    """
    Atomic SQLite WAL persistence + filesystem artifact store for Story2Video AI.

    Storage durability boundaries (strict ₹0 free hosting):
    - Temporary without external storage (ephemeral container disk):
      uploaded narration audio bytes, transient job working directories, and
      completed MP4 files before the Android app downloads them.
    - Requires external persistent volume / database for long-term survival:
      job metadata, intermediate stage checkpoints, transcription/scene JSON, and
      completed MP4 files across free-tier container sleeps, restarts, or redeploys.
    """

    def __init__(self, cfg: BackendSettings) -> None:
        self.cfg = cfg
        self.jobs_dir: Path = cfg.ensure_jobs_dir()
        self.db_path: Path = cfg.resolved_state_db_path()
        self._lock = threading.Lock()
        self._init_schema()
        self._migrate_legacy_json_jobs()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    assigned_worker_id TEXT,
                    video_ready INTEGER NOT NULL DEFAULT 0,
                    state_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs (status, created_at_ms)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_owner ON jobs (owner_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workers (
                    worker_id TEXT PRIMARY KEY,
                    verified_for_full_pipeline INTEGER NOT NULL DEFAULT 0,
                    last_heartbeat_epoch_ms INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _migrate_legacy_json_jobs(self) -> None:
        """Import any Phase 2.5 state.json job records into SQLite once on boot."""
        legacy_files = sorted(self.jobs_dir.glob("job_*/state.json"))
        if not legacy_files:
            return
        now_ms = int(time.time() * 1000)
        with self._lock, self._connect() as conn:
            for state_file in legacy_files:
                try:
                    raw = json.loads(state_file.read_text(encoding="utf-8"))
                    job_id = str(raw.get("job_id") or state_file.parent.name)
                    existing = conn.execute(
                        "SELECT 1 FROM jobs WHERE job_id = ?",
                        (job_id,),
                    ).fetchone()
                    if existing:
                        continue
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            job_id, owner_id, status, assigned_worker_id,
                            video_ready, state_json, created_at_ms, updated_at_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            job_id,
                            str(raw.get("owner_id") or "local_dev"),
                            str(raw.get("status") or "QUEUED"),
                            raw.get("assigned_worker_id"),
                            1 if raw.get("video_ready") else 0,
                            json.dumps(raw, ensure_ascii=False),
                            now_ms,
                            now_ms,
                        ),
                    )
                except Exception:
                    continue
            conn.commit()

    def save_job_state(self, state: Dict) -> None:
        now_ms = int(time.time() * 1000)
        job_id = str(state["job_id"])
        created_at_ms = int(state.get("created_at_ms") or now_ms)
        state["created_at_ms"] = created_at_ms
        state["updated_at_ms"] = now_ms
        encoded = json.dumps(state, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, owner_id, status, assigned_worker_id,
                    video_ready, state_json, created_at_ms, updated_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    owner_id = excluded.owner_id,
                    status = excluded.status,
                    assigned_worker_id = excluded.assigned_worker_id,
                    video_ready = excluded.video_ready,
                    state_json = excluded.state_json,
                    updated_at_ms = excluded.updated_at_ms
                """,
                (
                    job_id,
                    str(state.get("owner_id") or "local_dev"),
                    str(state["status"]),
                    state.get("assigned_worker_id"),
                    1 if state.get("video_ready") else 0,
                    encoded,
                    created_at_ms,
                    now_ms,
                ),
            )
            conn.commit()

    def load_job_state(self, job_id: str) -> Optional[Dict]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["state_json"])

    def list_jobs_by_statuses(self, statuses: List[str]) -> List[Dict]:
        if not statuses:
            return []
        placeholders = ",".join("?" for _ in statuses)
        query = (
            f"SELECT state_json FROM jobs WHERE status IN ({placeholders}) "
            "ORDER BY created_at_ms ASC"
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, tuple(statuses)).fetchall()
        return [json.loads(r["state_json"]) for r in rows]

    def count_jobs_by_status(self) -> Dict[str, int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status"
            ).fetchall()
        return {str(r["status"]): int(r["cnt"]) for r in rows}

    def count_total_jobs(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs").fetchone()
        return int(row["cnt"]) if row else 0

    def save_worker_record(
        self,
        worker_id: str,
        verified_for_full_pipeline: bool,
        last_heartbeat_epoch_ms: int,
        payload: Dict,
    ) -> None:
        encoded = json.dumps(payload, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workers (
                    worker_id, verified_for_full_pipeline, last_heartbeat_epoch_ms, payload_json
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    verified_for_full_pipeline = excluded.verified_for_full_pipeline,
                    last_heartbeat_epoch_ms = excluded.last_heartbeat_epoch_ms,
                    payload_json = excluded.payload_json
                """,
                (
                    worker_id,
                    1 if verified_for_full_pipeline else 0,
                    last_heartbeat_epoch_ms,
                    encoded,
                ),
            )
            conn.commit()

    def load_and_prune_workers(self, cutoff_epoch_ms: int) -> List[Dict]:
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM workers WHERE last_heartbeat_epoch_ms < ?",
                (cutoff_epoch_ms,),
            )
            rows = conn.execute(
                "SELECT payload_json FROM workers ORDER BY last_heartbeat_epoch_ms DESC"
            ).fetchall()
            conn.commit()
        return [json.loads(r["payload_json"]) for r in rows]

    def touch_worker_heartbeat(self, worker_id: str, now_epoch_ms: int) -> bool:
        """Refresh heartbeat timestamp for an already-registered worker without changing capabilities."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM workers WHERE worker_id = ?",
                (worker_id,),
            ).fetchone()
            if row is None:
                return False
            payload = json.loads(row["payload_json"])
            payload["last_heartbeat_epoch_ms"] = now_epoch_ms
            conn.execute(
                "UPDATE workers SET last_heartbeat_epoch_ms = ?, payload_json = ? WHERE worker_id = ?",
                (now_epoch_ms, json.dumps(payload, ensure_ascii=False), worker_id),
            )
            conn.commit()
            return True

    @staticmethod
    def detect_host_platform() -> str:
        if os.environ.get("SPACE_ID"):
            return "huggingface_spaces"
        if os.environ.get("RENDER"):
            return "render_free_web"
        if os.environ.get("KOYEB_APP_NAME"):
            return "koyeb"
        return "docker_or_vm"

    def inspect_storage(self) -> StorageDiagnosticDto:
        is_writable = False
        probe_path = self.jobs_dir / ".s2v_write_probe"
        try:
            self.jobs_dir.mkdir(parents=True, exist_ok=True)
            probe_path.write_text("ok", encoding="utf-8")
            probe_path.unlink(missing_ok=True)
            is_writable = True
        except Exception:
            is_writable = False

        database_ok = False
        tracked_jobs = 0
        try:
            with self._lock, self._connect() as conn:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs").fetchone()
                tracked_jobs = int(row["cnt"]) if row else 0
            database_ok = True
        except Exception:
            database_ok = False

        usage = shutil.disk_usage(self.jobs_dir)
        free_mb = int(usage.free // (1024 * 1024))
        total_mb = int(usage.total // (1024 * 1024))

        mode_setting = self.cfg.storage_mode.strip().lower()
        if mode_setting == "persistent_volume":
            is_persistent = True
            mode_label = "persistent_volume"
        else:
            is_persistent = False
            mode_label = "ephemeral_local"

        if not is_writable or not database_ok:
            status = "read_only_error"
        elif is_persistent:
            status = "writable_persistent"
        else:
            status = "writable_ephemeral"

        warning = None
        if not is_persistent:
            warning = (
                "Running on ephemeral container disk: job metadata, checkpoints, and un-downloaded MP4 files "
                "survive only while this container stays active and will reset on free-tier sleep/rebuilds. "
                "Download completed MP4s promptly in the Android app or mount an external persistent volume."
            )

        return StorageDiagnosticDto(
            mode=mode_label,
            status=status,
            is_writable=is_writable,
            is_persistent=is_persistent,
            database_engine="sqlite_wal",
            database_ok=database_ok,
            free_disk_mb=free_mb,
            total_disk_mb=total_mb,
            tracked_jobs_count=tracked_jobs,
            temporary_without_external_storage=[
                "Uploaded narration audio files while awaiting/processing on a worker",
                "Active container SQLite checkpoints during a single awake session",
                "Completed MP4 exports buffered for immediate Android HTTPS download",
            ],
            requires_external_persistent_storage=[
                "Durable job history and stage checkpoints across free-host restarts or rebuilds",
                "Long-term cloud MP4 storage if the user does not download the video before Space sleep",
            ],
            warning=warning,
        )
