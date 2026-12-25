from __future__ import annotations

import time
from typing import List, Optional

from app.config import BackendSettings
from app.models.schemas import (
    CloudStatusResponse,
    WorkerCapabilitiesDto,
    WorkerHeartbeatRequest,
)
from app.services.auth import auth_is_enabled
from app.services.storage_manager import StorageManager


class WorkerRegistry:
    """
    SQLite-backed ephemeral free-compute GPU worker registry.
    Separated from cloud orchestration so jobs cleanly pause as WAITING_FOR_FREE_COMPUTE
    whenever no verified Wan2.1 T2V-1.3B worker is actively sending heartbeats.
    """

    def __init__(
        self,
        cfg: BackendSettings,
        storage_manager: Optional[StorageManager] = None,
    ) -> None:
        self.cfg = cfg
        self.storage = storage_manager or StorageManager(cfg)

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    def record_heartbeat(self, req: WorkerHeartbeatRequest) -> WorkerCapabilitiesDto:
        now_ms = self._now_ms()
        verified = bool(
            req.ffmpeg_ready
            and req.whisper_ready
            and req.qwen_ready
            and req.wan21_ready
            and req.vram_mb >= self.cfg.min_wan_vram_mb
        )
        dto = WorkerCapabilitiesDto(
            worker_id=req.worker_id,
            provider_label=req.provider_label,
            gpu_name=req.gpu_name,
            vram_mb=req.vram_mb,
            ffmpeg_ready=req.ffmpeg_ready,
            whisper_ready=req.whisper_ready,
            qwen_ready=req.qwen_ready,
            wan21_ready=req.wan21_ready,
            verified_for_full_pipeline=verified,
            last_heartbeat_epoch_ms=now_ms,
            detail=req.detail or (
                f"Verified GPU worker ({req.gpu_name}, {req.vram_mb} MB VRAM) ready for Whisper + Qwen + Wan2.1 T2V-1.3B + FFmpeg."
                if verified
                else f"Worker connected ({req.gpu_name or 'CPU'}, {req.vram_mb} MB VRAM) — missing required models or < {self.cfg.min_wan_vram_mb} MB VRAM."
            ),
        )
        self.storage.save_worker_record(
            worker_id=req.worker_id,
            verified_for_full_pipeline=verified,
            last_heartbeat_epoch_ms=now_ms,
            payload=dto.model_dump(mode="json"),
        )
        return dto

    def touch_worker_heartbeat(self, worker_id: str) -> bool:
        return self.storage.touch_worker_heartbeat(worker_id, self._now_ms())

    def get_active_workers(self) -> List[WorkerCapabilitiesDto]:
        cutoff_ms = self._now_ms() - (self.cfg.worker_heartbeat_ttl_sec * 1000)
        rows = self.storage.load_and_prune_workers(cutoff_ms)
        return [WorkerCapabilitiesDto(**item) for item in rows]

    def has_verified_wan_worker(self) -> bool:
        return any(w.verified_for_full_pipeline for w in self.get_active_workers())

    def get_verified_worker_ids(self) -> set[str]:
        return {w.worker_id for w in self.get_active_workers() if w.verified_for_full_pipeline}

    def get_cloud_status(self) -> CloudStatusResponse:
        active = self.get_active_workers()
        verified = [w for w in active if w.verified_for_full_pipeline]
        worker_available = len(verified) > 0
        wan_ready = worker_available
        gpu_summary = (
            f"{verified[0].gpu_name or 'Free GPU'} ({verified[0].vram_mb} MB VRAM)"
            if verified
            else (
                f"{active[0].gpu_name or 'Unverified worker'} (models/VRAM incomplete)"
                if active
                else None
            )
        )
        if worker_available:
            summary = (
                f"Cloud orchestrator online • {len(verified)} verified free-compute worker(s) ready "
                f"({gpu_summary}) for Wan2.1 T2V-1.3B."
            )
        elif active:
            summary = (
                "Cloud orchestrator online, but connected worker has not verified Wan2.1 T2V-1.3B + VRAM requirements. "
                "Jobs remain in WAITING_FOR_FREE_COMPUTE."
            )
        else:
            summary = (
                "Cloud orchestrator online • 0 active free-compute GPU workers. "
                "Submitted jobs stay safely queued as WAITING_FOR_FREE_COMPUTE until a free GPU worker connects."
            )

        return CloudStatusResponse(
            orchestrator_reachable=True,
            orchestrator_version=self.cfg.orchestrator_version,
            auth_required=auth_is_enabled(self.cfg),
            worker_available=worker_available,
            active_worker_count=len(active),
            wan21_worker_ready=wan_ready,
            worker_gpu_summary=gpu_summary,
            status_summary=summary,
            active_workers=active,
        )
