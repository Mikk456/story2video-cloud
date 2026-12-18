from __future__ import annotations

import os
import shutil
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.models.schemas import (
    CloudStatusResponse,
    DeploymentDiagnosticReport,
    FfmpegDiagnosticDto,
    HealthCheckResponse,
    JobLifecycleStatus,
    JobResultsResponse,
    JobStatusResponse,
    ModelAvailabilityReport,
    OrchestratorDiagnosticDto,
    SceneBreakdownDto,
    SceneUpdateRequest,
    WorkerCapabilitiesDto,
    WorkerCheckpointRequest,
    WorkerClaimRequest,
    WorkerClaimResponse,
    WorkerDiagnosticDto,
)
from app.services.audio_processor import AudioProcessingError
from app.services.auth import (
    AuthenticatedCaller,
    _parse_token_entries,
    auth_is_enabled,
    require_user_auth,
    require_worker_auth,
)
from app.services.job_manager import JobManager, JobOwnershipError
from app.services.model_checker import _get_ram_mb, inspect_models_and_resources
from app.services.storage_manager import StorageManager
from app.services.worker_registry import WorkerHeartbeatRequest, WorkerRegistry

_BOOT_EPOCH = time.monotonic()

storage_manager = StorageManager(settings)
worker_registry = WorkerRegistry(settings, storage_manager=storage_manager)
job_manager = JobManager(settings, worker_registry=worker_registry, storage_manager=storage_manager)

router = APIRouter(prefix="/api/v1", tags=["story2video-cloud"])


@router.get("/health", response_model=HealthCheckResponse)
def health_check() -> HealthCheckResponse:
    job_manager.reconcile_disconnected_workers()
    cloud = worker_registry.get_cloud_status()
    storage_diag = storage_manager.inspect_storage()
    ffmpeg_ok = bool(shutil.which(settings.ffmpeg_bin) and shutil.which(settings.ffprobe_bin))
    verified_count = sum(1 for w in cloud.active_workers if w.verified_for_full_pipeline)
    overall_status = "ok" if (storage_diag.is_writable and storage_diag.database_ok) else "degraded"
    return HealthCheckResponse(
        status=overall_status,
        service="Story2Video AI Cloud Orchestrator",
        version=settings.orchestrator_version,
        orchestrator_status="online",
        storage_status=storage_diag.status,
        storage_is_persistent=storage_diag.is_persistent,
        ffmpeg_available=ffmpeg_ok,
        worker_registered=cloud.active_worker_count > 0,
        active_worker_count=cloud.active_worker_count,
        verified_worker_count=verified_count,
        worker_available=cloud.worker_available,
        auth_required=cloud.auth_required,
        zero_budget=True,
        video_engine="Wan2.1 T2V-1.3B (remote free-compute GPU worker only)",
    )


@router.get("/diagnostics", response_model=DeploymentDiagnosticReport)
def deployment_diagnostics(
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> DeploymentDiagnosticReport:
    _ = caller
    job_manager.reconcile_disconnected_workers()
    cloud = worker_registry.get_cloud_status()
    storage_diag = storage_manager.inspect_storage()
    job_counts = storage_manager.count_jobs_by_status()

    ffmpeg_path = shutil.which(settings.ffmpeg_bin)
    ffprobe_path = shutil.which(settings.ffprobe_bin)
    ffmpeg_ok = bool(ffmpeg_path)
    ffprobe_ok = bool(ffprobe_path)

    total_ram_mb, avail_ram_mb = _get_ram_mb()
    verified_count = sum(1 for w in cloud.active_workers if w.verified_for_full_pipeline)

    orchestrator_diag = OrchestratorDiagnosticDto(
        version=settings.orchestrator_version,
        status="online",
        ai_models_executed_on_orchestrator=False,
        zero_budget=True,
        host_platform=storage_manager.detect_host_platform(),
        uptime_seconds=int(time.monotonic() - _BOOT_EPOCH),
        auth_configured=auth_is_enabled(settings),
        worker_auth_configured=bool(_parse_token_entries(settings.worker_auth_tokens, "worker")),
        allow_unauthenticated_dev=settings.allow_unauthenticated_dev,
        cors_origins_configured=len(settings.parsed_cors_origins()),
        cpu_count=os.cpu_count() or 1,
        ram_total_mb=total_ram_mb,
        ram_available_mb=avail_ram_mb,
    )

    ffmpeg_diag = FfmpegDiagnosticDto(
        ffmpeg_available=ffmpeg_ok,
        ffprobe_available=ffprobe_ok,
        detail=(
            f"FFmpeg={ffmpeg_path}, FFprobe={ffprobe_path}"
            if (ffmpeg_ok and ffprobe_ok)
            else "FFmpeg/FFprobe not installed on orchestrator container (handled on remote GPU worker)."
        ),
    )

    workers_diag = WorkerDiagnosticDto(
        worker_registered=cloud.active_worker_count > 0,
        active_worker_count=cloud.active_worker_count,
        verified_worker_count=verified_count,
        wan21_worker_ready=cloud.wan21_worker_ready,
        heartbeat_ttl_sec=settings.worker_heartbeat_ttl_sec,
        min_wan_vram_mb=settings.min_wan_vram_mb,
        waiting_jobs_count=job_counts.get(JobLifecycleStatus.WAITING_FOR_FREE_COMPUTE.value, 0)
        + job_counts.get(JobLifecycleStatus.QUEUED.value, 0),
        running_jobs_count=job_counts.get(JobLifecycleStatus.RUNNING.value, 0),
        active_workers=cloud.active_workers,
    )

    return DeploymentDiagnosticReport(
        orchestrator=orchestrator_diag,
        storage=storage_diag,
        ffmpeg=ffmpeg_diag,
        workers=workers_diag,
    )


@router.get("/cloud/status", response_model=CloudStatusResponse)
def get_cloud_status(
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> CloudStatusResponse:
    _ = caller
    job_manager.reconcile_disconnected_workers()
    return worker_registry.get_cloud_status()


@router.get("/models/status", response_model=ModelAvailabilityReport)
def get_model_availability(
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> ModelAvailabilityReport:
    _ = caller
    job_manager.reconcile_disconnected_workers()
    cloud = worker_registry.get_cloud_status()
    return inspect_models_and_resources(
        settings,
        cloud_worker_available=cloud.worker_available,
        wan21_worker_ready=cloud.wan21_worker_ready,
        worker_gpu_summary=cloud.worker_gpu_summary,
    )


@router.post("/jobs", response_model=JobStatusResponse)
async def create_analysis_job(
    project_title: str = Form(...),
    script_text: str = Form(...),
    language: str = Form("auto"),
    audio_file: UploadFile = File(...),
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> JobStatusResponse:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await audio_file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Audio upload exceeds {settings.max_upload_mb} MB limit.")
    try:
        return job_manager.create_job(
            project_title=project_title,
            script_text=script_text,
            audio_filename=audio_file.filename or "narration.mp3",
            audio_bytes=raw_bytes,
            language=language,
            owner_id=caller.owner_id,
        )
    except (ValueError, AudioProcessingError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/start", response_model=JobStatusResponse)
def start_or_resume_job(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> JobStatusResponse:
    try:
        return job_manager.start_or_resume_async(job_id, owner_id=caller.owner_id)
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/pause", response_model=JobStatusResponse)
def pause_job(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> JobStatusResponse:
    try:
        return job_manager.pause_job(job_id, owner_id=caller.owner_id)
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel", response_model=JobStatusResponse)
def cancel_job(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> JobStatusResponse:
    try:
        return job_manager.cancel_job(job_id, owner_id=caller.owner_id)
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/resume", response_model=JobStatusResponse)
def resume_job(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> JobStatusResponse:
    try:
        return job_manager.start_or_resume_async(job_id, owner_id=caller.owner_id)
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/retry", response_model=JobStatusResponse)
def retry_job(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> JobStatusResponse:
    try:
        return job_manager.retry_job_async(job_id, owner_id=caller.owner_id)
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> JobStatusResponse:
    try:
        return job_manager.get_status(job_id, owner_id=caller.owner_id)
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/results", response_model=JobResultsResponse)
def get_job_results(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> JobResultsResponse:
    try:
        return job_manager.get_results(job_id, owner_id=caller.owner_id)
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/video")
def download_completed_mp4(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> FileResponse:
    try:
        video_path = job_manager.get_video_file_path(job_id, owner_id=caller.owner_id)
        return FileResponse(
            path=video_path,
            media_type="video/mp4",
            filename=f"story2video_{job_id}.mp4",
        )
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/jobs/{job_id}/scenes/{scene_id}", response_model=SceneBreakdownDto)
def update_scene_details(
    job_id: str,
    scene_id: str,
    body: SceneUpdateRequest,
    caller: AuthenticatedCaller = Depends(require_user_auth),
) -> SceneBreakdownDto:
    try:
        return job_manager.update_scene(job_id, scene_id, body, owner_id=caller.owner_id)
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Ephemeral Free-Compute Worker APIs (Authenticated with Worker Token) ---

@router.post("/workers/heartbeat", response_model=WorkerCapabilitiesDto)
def worker_heartbeat(
    body: WorkerHeartbeatRequest,
    caller: AuthenticatedCaller = Depends(require_worker_auth),
) -> WorkerCapabilitiesDto:
    _ = caller
    return worker_registry.record_heartbeat(body)


@router.post("/workers/claim", response_model=WorkerClaimResponse)
def worker_claim_job(
    body: WorkerClaimRequest,
    caller: AuthenticatedCaller = Depends(require_worker_auth),
) -> WorkerClaimResponse:
    _ = caller
    try:
        return job_manager.claim_next_job_for_worker(body.worker_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/workers/jobs/{job_id}/audio")
def worker_download_audio(
    job_id: str,
    caller: AuthenticatedCaller = Depends(require_worker_auth),
) -> FileResponse:
    _ = caller
    try:
        audio_path = job_manager.get_worker_audio_path(job_id)
        return FileResponse(path=audio_path, filename=audio_path.name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/workers/jobs/{job_id}/checkpoint", response_model=JobStatusResponse)
def worker_push_checkpoint(
    job_id: str,
    body: WorkerCheckpointRequest,
    caller: AuthenticatedCaller = Depends(require_worker_auth),
) -> JobStatusResponse:
    _ = caller
    try:
        return job_manager.apply_worker_checkpoint(job_id, body)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/workers/jobs/{job_id}/upload-mp4", response_model=JobStatusResponse)
async def worker_upload_final_mp4(
    job_id: str,
    worker_id: str = Form(...),
    video_file: UploadFile = File(...),
    caller: AuthenticatedCaller = Depends(require_worker_auth),
) -> JobStatusResponse:
    _ = caller
    max_mp4_bytes = 512 * 1024 * 1024
    raw = await video_file.read(max_mp4_bytes + 1)
    if len(raw) > max_mp4_bytes:
        raise HTTPException(status_code=413, detail="Final MP4 exceeds 512 MB upload limit.")
    try:
        return job_manager.store_completed_mp4(job_id, worker_id=worker_id, mp4_bytes=raw)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
