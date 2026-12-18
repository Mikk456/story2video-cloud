from __future__ import annotations

import os
from pathlib import Path
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class BackendSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="S2V_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    orchestrator_version: str = "2.6.0"
    host: str = "0.0.0.0"
    port: int = 8000
    jobs_dir: Path = Field(default_factory=lambda: Path("./workspace_jobs").resolve())
    storage_mode: str = "auto"  # "auto" | "ephemeral" | "persistent_volume"
    state_db_path: str = ""
    cpu_threads: int = Field(default_factory=lambda: max(1, min(4, (os.cpu_count() or 2) // 2 or 2)))
    min_free_ram_mb: int = 1200
    max_upload_mb: int = 250

    # Cloud auth & worker orchestration
    api_auth_tokens: str = ""
    worker_auth_tokens: str = ""
    allow_unauthenticated_dev: bool = False
    cors_origins: str = ""
    worker_heartbeat_ttl_sec: int = 90
    min_wan_vram_mb: int = 10000

    # Free-compute worker execution configuration (unused on CPU orchestrator)
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    whisper_bin: str = ""
    whisper_model_path: str = ""
    qwen_model_path: str = ""
    qwen_ctx_size: int = 2048
    wan_repo_dir: str = ""
    wan_ckpt_dir: str = ""

    def parsed_cors_origins(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def get_effective_port(self) -> int:
        raw_port = os.environ.get("PORT", "").strip()
        if raw_port.isdigit():
            return int(raw_port)
        return self.port

    def ensure_jobs_dir(self) -> Path:
        resolved = self.jobs_dir.resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def resolved_state_db_path(self) -> Path:
        if self.state_db_path.strip():
            target = Path(self.state_db_path).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            return target
        return self.ensure_jobs_dir() / "orchestrator_state.db"


settings = BackendSettings()
