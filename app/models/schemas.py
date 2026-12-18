from __future__ import annotations

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class PipelineStageKey(str, Enum):
    AUDIO_PREPARATION = "AUDIO_PREPARATION"
    AUDIO_TRANSCRIPTION = "AUDIO_TRANSCRIPTION"
    SCRIPT_UNDERSTANDING = "SCRIPT_UNDERSTANDING"
    CHARACTER_EXTRACTION = "CHARACTER_EXTRACTION"
    LOCATION_EXTRACTION = "LOCATION_EXTRACTION"
    SCENE_BREAKDOWN = "SCENE_BREAKDOWN"
    CONTINUITY_VERIFICATION = "CONTINUITY_VERIFICATION"
    AUDIO_SYNCHRONIZATION = "AUDIO_SYNCHRONIZATION"
    WAN_PROMPT_PREPARATION = "WAN_PROMPT_PREPARATION"
    WAN_SCENE_RENDERING = "WAN_SCENE_RENDERING"
    FFMPEG_VIDEO_ASSEMBLY = "FFMPEG_VIDEO_ASSEMBLY"
    MP4_READY = "MP4_READY"


class StageExecutionStatus(str, Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    PAUSED = "PAUSED"
    FAILED = "FAILED"
    COMPLETED = "COMPLETED"


class JobLifecycleStatus(str, Enum):
    WAITING_FOR_FREE_COMPUTE = "WAITING_FOR_FREE_COMPUTE"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    COMPLETED = "COMPLETED"


class StageProgressDto(BaseModel):
    order: int
    key: PipelineStageKey
    title: str
    status: StageExecutionStatus = StageExecutionStatus.PENDING
    progress_percent: int = 0
    detail: str = "Pending execution"


class ModelComponentStatus(BaseModel):
    name: str
    installed: bool
    configured_path: Optional[str] = None
    detail: str
    setup_instruction: str


class SystemResourceReport(BaseModel):
    cpu_count: int
    configured_threads: int
    total_ram_mb: int
    available_ram_mb: int
    sequential_execution_required: bool = True
    resource_warning: Optional[str] = None


class WorkerCapabilitiesDto(BaseModel):
    worker_id: str
    provider_label: str = "ephemeral-free-gpu"
    gpu_name: Optional[str] = None
    vram_mb: int = 0
    ffmpeg_ready: bool = False
    whisper_ready: bool = False
    qwen_ready: bool = False
    wan21_ready: bool = False
    verified_for_full_pipeline: bool = False
    last_heartbeat_epoch_ms: int = 0
    detail: str = ""


class CloudStatusResponse(BaseModel):
    orchestrator_reachable: bool = True
    orchestrator_version: str = "2.6.0"
    auth_required: bool = True
    worker_available: bool = False
    active_worker_count: int = 0
    wan21_worker_ready: bool = False
    worker_gpu_summary: Optional[str] = None
    status_summary: str
    free_compute_note: str = (
        "Free GPU compute (Kaggle/Colab/HF) is ephemeral and has finite session limits. "
        "When no verified Wan2.1 T2V-1.3B worker is active, jobs pause safely as WAITING_FOR_FREE_COMPUTE."
    )
    active_workers: List[WorkerCapabilitiesDto] = Field(default_factory=list)


class HealthCheckResponse(BaseModel):
    status: str = "ok"
    service: str = "Story2Video AI Cloud Orchestrator"
    version: str = "2.6.0"
    orchestrator_status: str = "online"
    storage_status: str = "writable_ephemeral"
    storage_is_persistent: bool = False
    ffmpeg_available: bool = False
    worker_registered: bool = False
    active_worker_count: int = 0
    verified_worker_count: int = 0
    worker_available: bool = False
    auth_required: bool = True
    zero_budget: bool = True
    video_engine: str = "Wan2.1 T2V-1.3B (remote free-compute GPU worker only)"


class OrchestratorDiagnosticDto(BaseModel):
    service: str = "Story2Video AI Cloud Orchestrator"
    version: str = "2.6.0"
    status: str = "online"
    execution_role: str = "lightweight_cpu_control_plane_only"
    ai_models_executed_on_orchestrator: bool = False
    zero_budget: bool = True
    host_platform: str = "docker_or_vm"
    uptime_seconds: int = 0
    auth_configured: bool = True
    worker_auth_configured: bool = True
    allow_unauthenticated_dev: bool = False
    cors_origins_configured: int = 0
    cpu_count: int = 0
    ram_total_mb: int = 0
    ram_available_mb: int = 0


class StorageDiagnosticDto(BaseModel):
    mode: str
    status: str
    is_writable: bool
    is_persistent: bool
    database_engine: str = "sqlite_wal"
    database_ok: bool
    free_disk_mb: int
    total_disk_mb: int
    tracked_jobs_count: int = 0
    temporary_without_external_storage: List[str] = Field(default_factory=list)
    requires_external_persistent_storage: List[str] = Field(default_factory=list)
    warning: Optional[str] = None


class FfmpegDiagnosticDto(BaseModel):
    ffmpeg_available: bool
    ffprobe_available: bool
    detail: str
    orchestrator_note: str = (
        "FFmpeg audio preparation and final MP4 assembly run on remote GPU workers; "
        "orchestrator FFmpeg availability is informational only."
    )


class WorkerDiagnosticDto(BaseModel):
    worker_registered: bool
    active_worker_count: int
    verified_worker_count: int
    wan21_worker_ready: bool
    heartbeat_ttl_sec: int
    min_wan_vram_mb: int
    waiting_jobs_count: int = 0
    running_jobs_count: int = 0
    active_workers: List[WorkerCapabilitiesDto] = Field(default_factory=list)


class DeploymentDiagnosticReport(BaseModel):
    orchestrator: OrchestratorDiagnosticDto
    storage: StorageDiagnosticDto
    ffmpeg: FfmpegDiagnosticDto
    workers: WorkerDiagnosticDto


class WorkerHeartbeatRequest(BaseModel):
    worker_id: str = Field(..., min_length=2, max_length=64)
    provider_label: str = "free-gpu-worker"
    gpu_name: Optional[str] = None
    vram_mb: int = 0
    ffmpeg_ready: bool = False
    whisper_ready: bool = False
    qwen_ready: bool = False
    wan21_ready: bool = False
    detail: str = ""


class WorkerClaimRequest(BaseModel):
    worker_id: str = Field(..., min_length=2, max_length=64)


class TranscriptionSegmentDto(BaseModel):
    segment_index: int
    start_ms: int
    end_ms: int
    text: str
    language: Optional[str] = None


class CharacterProfileDto(BaseModel):
    character_id: str
    name: str
    appearance_description: str
    clothing: str
    hair_and_facial_details: str
    approximate_age: str
    personality: str
    voice_dialogue_reference: str
    visual_continuity_rules: str


class LocationProfileDto(BaseModel):
    location_id: str
    name: str
    location_description: str
    environment: str
    lighting: str
    important_objects: List[str] = Field(default_factory=list)
    continuity_rules: str


class SceneBreakdownDto(BaseModel):
    scene_id: str
    scene_number: int
    scene_title: str
    original_script_excerpt: str
    narration_text: str
    start_time_ms: int
    end_time_ms: int
    estimated_duration_ms: int
    characters_present: List[str] = Field(default_factory=list)
    character_appearance_references: List[str] = Field(default_factory=list)
    location_and_environment: str
    time_of_day: str
    character_actions_and_movements: str
    facial_expressions: str
    body_language: str
    emotional_tone: str
    camera_framing: str
    camera_movement: str
    lighting_and_atmosphere: str
    background_details: str
    continuity_notes: str
    wan_video_prompt: str
    negative_prompt: str
    processing_status: str = "READY_FOR_WAN2_1"
    is_user_edited: bool = False


class StoryAnalysisDto(BaseModel):
    normalized_script: str
    chunk_count: int
    story_structure_summary: str
    timeline_summary: str
    continuity_report: str


class WorkerClaimResponse(BaseModel):
    claimed: bool
    job_id: Optional[str] = None
    project_title: Optional[str] = None
    language: str = "auto"
    script_text: Optional[str] = None
    audio_filename: Optional[str] = None
    audio_duration_ms: Optional[int] = None
    last_completed_stage: Optional[PipelineStageKey] = None
    stages: List[StageProgressDto] = Field(default_factory=list)
    transcription_segments: List[TranscriptionSegmentDto] = Field(default_factory=list)
    story_analysis: Optional[StoryAnalysisDto] = None
    characters: List[CharacterProfileDto] = Field(default_factory=list)
    locations: List[LocationProfileDto] = Field(default_factory=list)
    scenes: List[SceneBreakdownDto] = Field(default_factory=list)


class ModelAvailabilityReport(BaseModel):
    ready_for_full_pipeline: bool
    ffmpeg: ModelComponentStatus
    whisper_binary: ModelComponentStatus
    whisper_model: ModelComponentStatus
    qwen_runtime: ModelComponentStatus
    qwen_model: ModelComponentStatus
    resources: SystemResourceReport
    wan_note: str = (
        "Wan2.1 T2V-1.3B runs strictly on a verified remote free-compute GPU worker, "
        "never on the user's Windows laptop or Android phone."
    )
    cloud_worker_available: bool = False
    wan21_worker_ready: bool = False
    worker_gpu_summary: Optional[str] = None


class WorkerCheckpointRequest(BaseModel):
    worker_id: str
    status: JobLifecycleStatus
    current_stage_index: int
    progress_percent: int
    status_message: str
    error_message: Optional[str] = None
    audio_duration_ms: Optional[int] = None
    last_completed_stage: Optional[PipelineStageKey] = None
    stages: List[StageProgressDto] = Field(default_factory=list)
    transcription_segments: Optional[List[TranscriptionSegmentDto]] = None
    story_analysis: Optional[StoryAnalysisDto] = None
    characters: Optional[List[CharacterProfileDto]] = None
    locations: Optional[List[LocationProfileDto]] = None
    scenes: Optional[List[SceneBreakdownDto]] = None


class JobStatusResponse(BaseModel):
    job_id: str
    project_title: str
    status: JobLifecycleStatus
    current_stage_index: int
    progress_percent: int
    status_message: str
    error_message: Optional[str] = None
    audio_duration_ms: Optional[int] = None
    stages: List[StageProgressDto]
    last_completed_stage: Optional[PipelineStageKey] = None
    model_report: Optional[ModelAvailabilityReport] = None
    worker_available: bool = False
    assigned_worker_id: Optional[str] = None
    video_ready: bool = False
    video_size_bytes: Optional[int] = None


class JobResultsResponse(BaseModel):
    job_id: str
    status: JobLifecycleStatus
    audio_duration_ms: Optional[int] = None
    video_ready: bool = False
    video_size_bytes: Optional[int] = None
    transcription_segments: List[TranscriptionSegmentDto] = Field(default_factory=list)
    story_analysis: Optional[StoryAnalysisDto] = None
    characters: List[CharacterProfileDto] = Field(default_factory=list)
    locations: List[LocationProfileDto] = Field(default_factory=list)
    scenes: List[SceneBreakdownDto] = Field(default_factory=list)


class SceneUpdateRequest(BaseModel):
    scene_title: Optional[str] = None
    character_actions_and_movements: Optional[str] = None
    facial_expressions: Optional[str] = None
    body_language: Optional[str] = None
    camera_framing: Optional[str] = None
    camera_movement: Optional[str] = None
    lighting_and_atmosphere: Optional[str] = None
    background_details: Optional[str] = None
    continuity_notes: Optional[str] = None
    wan_video_prompt: Optional[str] = None
    negative_prompt: Optional[str] = None
