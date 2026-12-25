from __future__ import annotations

import os
import re
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from app.config import BackendSettings
from app.models.schemas import (
    CharacterProfileDto,
    JobLifecycleStatus,
    JobResultsResponse,
    JobStatusResponse,
    LocationProfileDto,
    PipelineStageKey,
    SceneBreakdownDto,
    SceneUpdateRequest,
    StageExecutionStatus,
    StageProgressDto,
    StoryAnalysisDto,
    TranscriptionSegmentDto,
    WorkerCheckpointRequest,
    WorkerClaimResponse,
)
from app.services.audio_processor import AudioProcessingError, AudioProcessor
from app.services.audio_sync import synchronize_scenes_with_transcription
from app.services.model_checker import inspect_models_and_resources
from app.services.qwen_engine import QwenInferenceError, QwenStoryEngine
from app.services.storage_manager import StorageManager
from app.services.worker_registry import WorkerRegistry

STAGE_DEFINITIONS = [
    (1, PipelineStageKey.AUDIO_PREPARATION, "Audio preparation"),
    (2, PipelineStageKey.AUDIO_TRANSCRIPTION, "Audio transcription"),
    (3, PipelineStageKey.SCRIPT_UNDERSTANDING, "Script understanding"),
    (4, PipelineStageKey.CHARACTER_EXTRACTION, "Character extraction"),
    (5, PipelineStageKey.LOCATION_EXTRACTION, "Location extraction"),
    (6, PipelineStageKey.SCENE_BREAKDOWN, "Scene breakdown"),
    (7, PipelineStageKey.CONTINUITY_VERIFICATION, "Continuity verification"),
    (8, PipelineStageKey.AUDIO_SYNCHRONIZATION, "Audio synchronization"),
    (9, PipelineStageKey.WAN_PROMPT_PREPARATION, "Wan2.1 prompt preparation"),
    (10, PipelineStageKey.WAN_SCENE_RENDERING, "Wan2.1 T2V-1.3B scene rendering"),
    (11, PipelineStageKey.FFMPEG_VIDEO_ASSEMBLY, "FFmpeg MP4 assembly"),
    (12, PipelineStageKey.MP4_READY, "Final MP4 ready for download"),
]

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class JobOwnershipError(PermissionError):
    """Raised when a caller attempts to access a job owned by another user."""


class JobManager:
    """
    Thread-safe, SQLite-checkpointed cloud orchestrator job manager.

    - Executes ZERO AI/video inference on the orchestrator itself.
    - Enforces per-user job ownership isolation across all user routes.
    - Reconciles disconnected ephemeral workers automatically so RUNNING jobs whose
      worker heartbeat timed out return safely to WAITING_FOR_FREE_COMPUTE (or QUEUED)
      with all completed checkpoints preserved for the next free GPU worker.
    """

    def __init__(
        self,
        cfg: BackendSettings,
        audio_processor: Optional[AudioProcessor] = None,
        qwen_engine: Optional[QwenStoryEngine] = None,
        worker_registry: Optional[WorkerRegistry] = None,
        storage_manager: Optional[StorageManager] = None,
    ) -> None:
        self.cfg = cfg
        self.storage = storage_manager or StorageManager(cfg)
        self.base_dir = self.storage.jobs_dir
        self.audio_processor = audio_processor or AudioProcessor(cfg)
        self._qwen_engine = qwen_engine
        self.worker_registry = worker_registry or WorkerRegistry(cfg, storage_manager=self.storage)
        self._lock = threading.Lock()
        self._pause_flags: Dict[str, threading.Event] = {}

    @property
    def qwen_engine(self) -> QwenStoryEngine:
        if self._qwen_engine is None:
            self._qwen_engine = QwenStoryEngine(self.cfg)
        return self._qwen_engine

    def _job_dir(self, job_id: str) -> Path:
        if not _SAFE_JOB_ID_RE.match(job_id):
            raise ValueError("Invalid job_id format.")
        candidate = (self.base_dir / job_id).resolve()
        candidate.relative_to(self.base_dir.resolve())
        return candidate

    def _load_state(self, job_id: str, owner_id: Optional[str] = None) -> Dict:
        self._job_dir(job_id)  # Validate format & confinement before DB lookup
        state = self.storage.load_job_state(job_id)
        if state is None:
            raise FileNotFoundError(f"Job '{job_id}' not found.")
        if owner_id is not None:
            stored_owner = state.get("owner_id", "local_dev")
            if stored_owner != owner_id:
                raise JobOwnershipError("Access denied: this project job belongs to another account.")
        return state

    def _save_state(self, state: Dict) -> None:
        self.storage.save_job_state(state)

    @staticmethod
    def _initial_stages() -> List[Dict]:
        return [
            StageProgressDto(order=order, key=key, title=title).model_dump(mode="json")
            for order, key, title in STAGE_DEFINITIONS
        ]

    def reconcile_disconnected_workers(self) -> int:
        """
        Detect RUNNING jobs whose assigned free-compute worker stopped sending heartbeats
        beyond S2V_WORKER_HEARTBEAT_TTL_SEC (or disappeared across an orchestrator restart).
        Preserves every checkpoint and moves the job cleanly to WAITING_FOR_FREE_COMPUTE
        or QUEUED without losing stage progress.
        """
        with self._lock:
            verified_ids = self.worker_registry.get_verified_worker_ids()
            running_jobs = self.storage.list_jobs_by_statuses([JobLifecycleStatus.RUNNING.value])
            recovered = 0
            for state in running_jobs:
                assigned = state.get("assigned_worker_id")
                if assigned and assigned in verified_ids:
                    continue
                old_worker = assigned or "unknown"
                for stage in state.get("stages", []):
                    if stage.get("status") == StageExecutionStatus.IN_PROGRESS.value:
                        stage["status"] = StageExecutionStatus.PAUSED.value
                        stage["detail"] = (
                            f"Worker '{old_worker}' disconnected before stage finished; checkpoint preserved."
                        )
                state["assigned_worker_id"] = None
                if verified_ids:
                    state["status"] = JobLifecycleStatus.QUEUED.value
                    state["status_message"] = (
                        f"Worker '{old_worker}' disconnected. Job re-queued from last checkpoint for another verified GPU worker."
                    )
                else:
                    state["status"] = JobLifecycleStatus.WAITING_FOR_FREE_COMPUTE.value
                    state["status_message"] = (
                        f"Worker '{old_worker}' disconnected. Job paused in WAITING_FOR_FREE_COMPUTE with checkpoints preserved."
                    )
                self._save_state(state)
                recovered += 1
            return recovered

    def create_job(
        self,
        project_title: str,
        script_text: str,
        audio_filename: str,
        audio_bytes: bytes,
        language: str = "auto",
        owner_id: str = "local_dev",
    ) -> JobStatusResponse:
        if not project_title.strip():
            raise ValueError("Project title cannot be blank.")
        if not script_text.strip():
            raise ValueError("Story script cannot be blank.")
        self.audio_processor.validate_audio_extension(audio_filename)
        if not audio_bytes:
            raise ValueError("Narration audio file is empty.")

        job_id = f"job_{uuid.uuid4().hex[:16]}"
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        safe_audio_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(audio_filename).name)
        original_audio_path = (job_dir / f"original_{safe_audio_name}").resolve()
        original_audio_path.relative_to(job_dir)
        original_audio_path.write_bytes(audio_bytes)
        (job_dir / "script.txt").write_text(script_text, encoding="utf-8")

        state = {
            "job_id": job_id,
            "owner_id": owner_id,
            "project_title": project_title.strip(),
            "language": language,
            "script_text": script_text,
            "original_audio_file": original_audio_path.name,
            "prepared_wav_file": None,
            "final_video_file": None,
            "video_ready": False,
            "video_size_bytes": None,
            "assigned_worker_id": None,
            "status": JobLifecycleStatus.QUEUED.value,
            "current_stage_index": 0,
            "progress_percent": 0,
            "status_message": "Uploaded narration & script to cloud orchestrator. Ready to schedule.",
            "error_message": None,
            "audio_duration_ms": None,
            "last_completed_stage": None,
            "stages": self._initial_stages(),
            "transcription_segments": [],
            "story_analysis": None,
            "characters": [],
            "locations": [],
            "scenes": [],
        }
        self._save_state(state)
        return self.get_status(job_id, owner_id=owner_id)

    def get_status(self, job_id: str, owner_id: Optional[str] = None) -> JobStatusResponse:
        self.reconcile_disconnected_workers()
        state = self._load_state(job_id, owner_id=owner_id)
        cloud_status = self.worker_registry.get_cloud_status()
        report = inspect_models_and_resources(
            self.cfg,
            cloud_worker_available=cloud_status.worker_available,
            wan21_worker_ready=cloud_status.wan21_worker_ready,
            worker_gpu_summary=cloud_status.worker_gpu_summary,
        )
        return JobStatusResponse(
            job_id=state["job_id"],
            project_title=state["project_title"],
            status=JobLifecycleStatus(state["status"]),
            current_stage_index=state["current_stage_index"],
            progress_percent=state["progress_percent"],
            status_message=state["status_message"],
            error_message=state.get("error_message"),
            audio_duration_ms=state.get("audio_duration_ms"),
            stages=[StageProgressDto(**s) for s in state["stages"]],
            last_completed_stage=(
                PipelineStageKey(state["last_completed_stage"])
                if state.get("last_completed_stage")
                else None
            ),
            model_report=report,
            worker_available=cloud_status.worker_available,
            assigned_worker_id=state.get("assigned_worker_id"),
            video_ready=bool(state.get("video_ready", False)),
            video_size_bytes=state.get("video_size_bytes"),
        )

    def get_results(self, job_id: str, owner_id: Optional[str] = None) -> JobResultsResponse:
        state = self._load_state(job_id, owner_id=owner_id)
        return JobResultsResponse(
            job_id=state["job_id"],
            status=JobLifecycleStatus(state["status"]),
            audio_duration_ms=state.get("audio_duration_ms"),
            video_ready=bool(state.get("video_ready", False)),
            video_size_bytes=state.get("video_size_bytes"),
            transcription_segments=[
                TranscriptionSegmentDto(**seg) for seg in state.get("transcription_segments", [])
            ],
            story_analysis=(
                StoryAnalysisDto(**state["story_analysis"]) if state.get("story_analysis") else None
            ),
            characters=[CharacterProfileDto(**c) for c in state.get("characters", [])],
            locations=[LocationProfileDto(**l) for l in state.get("locations", [])],
            scenes=[SceneBreakdownDto(**s) for s in state.get("scenes", [])],
        )

    def pause_job(self, job_id: str, owner_id: Optional[str] = None) -> JobStatusResponse:
        state = self._load_state(job_id, owner_id=owner_id)
        flag = self._pause_flags.setdefault(job_id, threading.Event())
        flag.set()
        if state["status"] not in (JobLifecycleStatus.COMPLETED.value, JobLifecycleStatus.CANCELLED.value):
            state["status"] = JobLifecycleStatus.PAUSED.value
            state["assigned_worker_id"] = None
            state["status_message"] = "Job paused in cloud orchestrator. Completed checkpoints remain preserved."
            for stage in state["stages"]:
                if stage["status"] == StageExecutionStatus.IN_PROGRESS.value:
                    stage["status"] = StageExecutionStatus.PAUSED.value
            self._save_state(state)
        return self.get_status(job_id, owner_id=owner_id)

    def cancel_job(self, job_id: str, owner_id: Optional[str] = None) -> JobStatusResponse:
        state = self._load_state(job_id, owner_id=owner_id)
        flag = self._pause_flags.setdefault(job_id, threading.Event())
        flag.set()
        if state["status"] != JobLifecycleStatus.COMPLETED.value:
            state["status"] = JobLifecycleStatus.CANCELLED.value
            state["assigned_worker_id"] = None
            state["status_message"] = "Job cancelled by user. Completed checkpoints remain preserved."
            for stage in state["stages"]:
                if stage["status"] == StageExecutionStatus.IN_PROGRESS.value:
                    stage["status"] = StageExecutionStatus.PAUSED.value
            self._save_state(state)
        return self.get_status(job_id, owner_id=owner_id)

    def start_or_resume_async(self, job_id: str, owner_id: Optional[str] = None) -> JobStatusResponse:
        state = self._load_state(job_id, owner_id=owner_id)
        if state["status"] == JobLifecycleStatus.COMPLETED.value:
            return self.get_status(job_id, owner_id=owner_id)

        flag = self._pause_flags.setdefault(job_id, threading.Event())
        flag.clear()

        if not self.worker_registry.has_verified_wan_worker():
            state["status"] = JobLifecycleStatus.WAITING_FOR_FREE_COMPUTE.value
            state["assigned_worker_id"] = None
            state["error_message"] = None
            state["status_message"] = (
                "Waiting for Free Compute: No verified free GPU worker with Wan2.1 T2V-1.3B is currently online. "
                "Job checkpoints are safely preserved on the cloud orchestrator."
            )
            self._save_state(state)
            return self.get_status(job_id, owner_id=owner_id)

        state["status"] = JobLifecycleStatus.QUEUED.value
        state["assigned_worker_id"] = None
        state["error_message"] = None
        state["status_message"] = "Queued for verified free-compute GPU worker (Whisper -> Qwen2.5-1.5B -> Wan2.1 T2V-1.3B -> FFmpeg)…"
        self._save_state(state)
        return self.get_status(job_id, owner_id=owner_id)

    def retry_job_async(self, job_id: str, owner_id: Optional[str] = None) -> JobStatusResponse:
        state = self._load_state(job_id, owner_id=owner_id)
        for stage in state["stages"]:
            if stage["status"] == StageExecutionStatus.FAILED.value:
                stage["status"] = StageExecutionStatus.PENDING.value
                stage["detail"] = "Pending retry"
        state["error_message"] = None
        state["assigned_worker_id"] = None
        state["status"] = JobLifecycleStatus.QUEUED.value
        self._save_state(state)
        return self.start_or_resume_async(job_id, owner_id=owner_id)

    def update_scene(
        self,
        job_id: str,
        scene_id: str,
        patch: SceneUpdateRequest,
        owner_id: Optional[str] = None,
    ) -> SceneBreakdownDto:
        state = self._load_state(job_id, owner_id=owner_id)
        scenes = state.get("scenes", [])
        updated_scene: Optional[SceneBreakdownDto] = None
        for idx, raw in enumerate(scenes):
            if raw.get("scene_id") == scene_id:
                model = SceneBreakdownDto(**raw)
                updates = patch.model_dump(exclude_none=True)
                updates["is_user_edited"] = True
                model = model.model_copy(update=updates)
                scenes[idx] = model.model_dump(mode="json")
                updated_scene = model
                break
        if updated_scene is None:
            raise FileNotFoundError(f"Scene '{scene_id}' not found in job '{job_id}'.")
        state["scenes"] = scenes
        self._save_state(state)
        return updated_scene

    # --- Ephemeral Free-Compute Worker Coordination Endpoints ---

    def claim_next_job_for_worker(self, worker_id: str) -> WorkerClaimResponse:
        self.reconcile_disconnected_workers()
        workers = self.worker_registry.get_active_workers()
        worker_obj = next((w for w in workers if w.worker_id == worker_id), None)
        if worker_obj is None or not worker_obj.verified_for_full_pipeline:
            raise ValueError(
                f"Worker '{worker_id}' has not sent a verified GPU + Wan2.1 T2V-1.3B capability heartbeat."
            )

        with self._lock:
            candidates = self.storage.list_jobs_by_statuses(
                [
                    JobLifecycleStatus.QUEUED.value,
                    JobLifecycleStatus.WAITING_FOR_FREE_COMPUTE.value,
                ]
            )
            for state in candidates:
                job_id = state["job_id"]
                job_dir = self._job_dir(job_id)
                script_file = job_dir / "script.txt"
                script_text = (
                    script_file.read_text(encoding="utf-8")
                    if script_file.is_file()
                    else str(state.get("script_text") or "")
                )
                state["status"] = JobLifecycleStatus.RUNNING.value
                state["assigned_worker_id"] = worker_id
                state["status_message"] = (
                    f"Claimed by verified worker '{worker_id}'. "
                    + (
                        f"Resuming from checkpoint {state['last_completed_stage']}…"
                        if state.get("last_completed_stage")
                        else "Executing pipeline…"
                    )
                )
                self._save_state(state)
                return WorkerClaimResponse(
                    claimed=True,
                    job_id=job_id,
                    project_title=state["project_title"],
                    language=state.get("language", "auto"),
                    script_text=script_text,
                    audio_filename=state["original_audio_file"],
                    audio_duration_ms=state.get("audio_duration_ms"),
                    last_completed_stage=(
                        PipelineStageKey(state["last_completed_stage"])
                        if state.get("last_completed_stage")
                        else None
                    ),
                    stages=[StageProgressDto(**s) for s in state["stages"]],
                    transcription_segments=[
                        TranscriptionSegmentDto(**seg)
                        for seg in state.get("transcription_segments", [])
                    ],
                    story_analysis=(
                        StoryAnalysisDto(**state["story_analysis"])
                        if state.get("story_analysis")
                        else None
                    ),
                    characters=[
                        CharacterProfileDto(**c) for c in state.get("characters", [])
                    ],
                    locations=[
                        LocationProfileDto(**l) for l in state.get("locations", [])
                    ],
                    scenes=[SceneBreakdownDto(**s) for s in state.get("scenes", [])],
                )
        return WorkerClaimResponse(claimed=False)

    def get_worker_audio_path(self, job_id: str) -> Path:
        state = self._load_state(job_id)
        job_dir = self._job_dir(job_id)
        candidate = (job_dir / Path(state["original_audio_file"]).name).resolve()
        candidate.relative_to(job_dir)
        if not candidate.is_file():
            raise FileNotFoundError("Original narration audio file missing on orchestrator.")
        return candidate

    def apply_worker_checkpoint(self, job_id: str, checkpoint: WorkerCheckpointRequest) -> JobStatusResponse:
        state = self._load_state(job_id)
        if state["status"] in (JobLifecycleStatus.PAUSED.value, JobLifecycleStatus.CANCELLED.value):
            return self.get_status(job_id)

        self.worker_registry.touch_worker_heartbeat(checkpoint.worker_id)
        state["assigned_worker_id"] = checkpoint.worker_id
        state["status"] = checkpoint.status.value
        state["current_stage_index"] = checkpoint.current_stage_index
        state["progress_percent"] = checkpoint.progress_percent
        state["status_message"] = checkpoint.status_message
        state["error_message"] = checkpoint.error_message
        if checkpoint.audio_duration_ms is not None:
            state["audio_duration_ms"] = checkpoint.audio_duration_ms
        if checkpoint.last_completed_stage is not None:
            state["last_completed_stage"] = checkpoint.last_completed_stage.value
        if checkpoint.stages:
            state["stages"] = [s.model_dump(mode="json") for s in checkpoint.stages]
        if checkpoint.transcription_segments is not None:
            state["transcription_segments"] = [s.model_dump(mode="json") for s in checkpoint.transcription_segments]
        if checkpoint.story_analysis is not None:
            state["story_analysis"] = checkpoint.story_analysis.model_dump(mode="json")
        if checkpoint.characters is not None:
            state["characters"] = [c.model_dump(mode="json") for c in checkpoint.characters]
        if checkpoint.locations is not None:
            state["locations"] = [l.model_dump(mode="json") for l in checkpoint.locations]
        if checkpoint.scenes is not None:
            state["scenes"] = [s.model_dump(mode="json") for s in checkpoint.scenes]

        self._save_state(state)
        return self.get_status(job_id)

    def store_completed_mp4(self, job_id: str, worker_id: str, mp4_bytes: bytes) -> JobStatusResponse:
        if not mp4_bytes or len(mp4_bytes) < 64:
            raise ValueError("Uploaded MP4 payload is empty or invalid.")
        state = self._load_state(job_id)
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        target_mp4 = (job_dir / "final_output.mp4").resolve()
        target_mp4.relative_to(job_dir)
        part_mp4 = (job_dir / "final_output.mp4.part").resolve()
        part_mp4.relative_to(job_dir)
        part_mp4.write_bytes(mp4_bytes)
        os.replace(part_mp4, target_mp4)

        for stage in state["stages"]:
            if stage["order"] in (10, 11, 12):
                stage["status"] = StageExecutionStatus.COMPLETED.value
                stage["progress_percent"] = 100
                stage["detail"] = f"Completed by worker {worker_id}"
        state["last_completed_stage"] = PipelineStageKey.MP4_READY.value
        state["current_stage_index"] = 12
        state["progress_percent"] = 100
        state["status"] = JobLifecycleStatus.COMPLETED.value
        state["status_message"] = "Completed remote Wan2.1 T2V-1.3B + FFmpeg MP4 assembly. Ready to download."
        state["final_video_file"] = target_mp4.name
        state["video_ready"] = True
        state["video_size_bytes"] = len(mp4_bytes)
        self._save_state(state)
        return self.get_status(job_id)

    def get_video_file_path(self, job_id: str, owner_id: Optional[str] = None) -> Path:
        state = self._load_state(job_id, owner_id=owner_id)
        if not state.get("video_ready") or state.get("status") != JobLifecycleStatus.COMPLETED.value:
            raise FileNotFoundError("Final MP4 is not ready for this job yet.")
        job_dir = self._job_dir(job_id)
        filename = state.get("final_video_file") or "final_output.mp4"
        candidate = (job_dir / Path(filename).name).resolve()
        candidate.relative_to(job_dir)
        if not candidate.is_file() or candidate.stat().st_size <= 0:
            raise FileNotFoundError("Completed MP4 file was not found on cloud storage.")
        return candidate

    def _is_paused(self, job_id: str) -> bool:
        flag = self._pause_flags.get(job_id)
        return bool(flag and flag.is_set())

    def _mark_stage(
        self,
        state: Dict,
        order: int,
        status: StageExecutionStatus,
        progress: int,
        detail: str,
    ) -> None:
        for stage in state["stages"]:
            if stage["order"] == order:
                stage["status"] = status.value
                stage["progress_percent"] = progress
                stage["detail"] = detail
                if status == StageExecutionStatus.COMPLETED:
                    state["last_completed_stage"] = stage["key"]
                break
        completed_count = sum(
            1 for s in state["stages"] if s["status"] == StageExecutionStatus.COMPLETED.value
        )
        state["current_stage_index"] = order
        state["progress_percent"] = int((completed_count / len(STAGE_DEFINITIONS)) * 100)
        state["status_message"] = detail
        self._save_state(state)

    def execute_preproduction_stages(self, job_id: str) -> None:
        """
        Helper used only by worker/integration tests to execute Whisper.cpp + Qwen2.5-1.5B-Instruct
        checkpoints (stages 1-9). Never invoked by orchestrator HTTP routes.
        """
        state = self._load_state(job_id)
        job_dir = self._job_dir(job_id)
        original_audio = job_dir / Path(state["original_audio_file"]).name
        script_text = (job_dir / "script.txt").read_text(encoding="utf-8")

        def stage_done(order: int) -> bool:
            return any(
                s["order"] == order and s["status"] == StageExecutionStatus.COMPLETED.value
                for s in state["stages"]
            )

        try:
            if not stage_done(1):
                if self._is_paused(job_id):
                    return
                self._mark_stage(state, 1, StageExecutionStatus.IN_PROGRESS, 20, "Probing audio duration & preparing 16 kHz mono WAV…")
                duration_ms = self.audio_processor.probe_duration_ms(original_audio)
                wav_path = job_dir / "prepared_16k.wav"
                self.audio_processor.prepare_wav_for_whisper(original_audio, wav_path)
                state["audio_duration_ms"] = duration_ms
                state["prepared_wav_file"] = wav_path.name
                self._mark_stage(state, 1, StageExecutionStatus.COMPLETED, 100, "Narration audio prepared while preserving original file.")

            if not stage_done(2):
                if self._is_paused(job_id):
                    return
                self._mark_stage(state, 2, StageExecutionStatus.IN_PROGRESS, 15, "Transcribing narration with Whisper.cpp…")
                wav_path = job_dir / (state.get("prepared_wav_file") or "prepared_16k.wav")
                segments = self.audio_processor.transcribe_with_whisper_cpp(
                    wav_path=wav_path,
                    output_prefix=job_dir / "whisper_output",
                    language=state.get("language", "auto"),
                )
                state["transcription_segments"] = [seg.model_dump(mode="json") for seg in segments]
                self._mark_stage(state, 2, StageExecutionStatus.COMPLETED, 100, f"Transcribed {len(segments)} timestamped segments.")

            if not all(stage_done(i) for i in (3, 4, 5, 6, 7)):
                if self._is_paused(job_id):
                    return
                self._mark_stage(state, 3, StageExecutionStatus.IN_PROGRESS, 20, "Running Qwen2.5-1.5B-Instruct across full script chunks…")
                segments = [TranscriptionSegmentDto(**s) for s in state["transcription_segments"]]
                qwen_result = self.qwen_engine.analyze_full_story(script_text, segments)

                state["story_analysis"] = qwen_result["story_analysis"].model_dump(mode="json")
                self._mark_stage(state, 3, StageExecutionStatus.COMPLETED, 100, "Script segmented and story structure analyzed.")

                state["characters"] = [c.model_dump(mode="json") for c in qwen_result["characters"]]
                self._mark_stage(state, 4, StageExecutionStatus.COMPLETED, 100, f"Extracted {len(state['characters'])} persistent character profiles.")

                state["locations"] = [l.model_dump(mode="json") for l in qwen_result["locations"]]
                self._mark_stage(state, 5, StageExecutionStatus.COMPLETED, 100, f"Extracted {len(state['locations'])} persistent location profiles.")

                state["scenes"] = [s.model_dump(mode="json") for s in qwen_result["scenes"]]
                self._mark_stage(state, 6, StageExecutionStatus.COMPLETED, 100, f"Generated {len(state['scenes'])} structured 2D animation scenes.")

                self._mark_stage(state, 7, StageExecutionStatus.COMPLETED, 100, qwen_result["story_analysis"].continuity_report)

            if not stage_done(8):
                if self._is_paused(job_id):
                    return
                self._mark_stage(state, 8, StageExecutionStatus.IN_PROGRESS, 50, "Aligning scene boundaries with Whisper timestamps…")
                segments = [TranscriptionSegmentDto(**s) for s in state["transcription_segments"]]
                scenes = [SceneBreakdownDto(**s) for s in state["scenes"]]
                synced = synchronize_scenes_with_transcription(
                    scenes=scenes,
                    segments=segments,
                    total_audio_duration_ms=state.get("audio_duration_ms"),
                )
                state["scenes"] = [s.model_dump(mode="json") for s in synced]
                self._mark_stage(state, 8, StageExecutionStatus.COMPLETED, 100, "Synchronized scenes across complete narration timeline.")

            if not stage_done(9):
                if self._is_paused(job_id):
                    return
                self._mark_stage(state, 9, StageExecutionStatus.IN_PROGRESS, 50, "Validating Wan2.1 T2V-1.3B 2D animation prompts…")
                scenes = [SceneBreakdownDto(**s) for s in state["scenes"]]
                prepared = [
                    s.model_copy(update={"processing_status": "READY_FOR_WAN2_1"}).model_dump(mode="json")
                    for s in scenes
                ]
                state["scenes"] = prepared
                self._mark_stage(state, 9, StageExecutionStatus.COMPLETED, 100, f"Prepared {len(prepared)} Wan2.1 T2V-1.3B scene prompts.")

        except (AudioProcessingError, QwenInferenceError, Exception) as exc:
            failed_order = max(1, state.get("current_stage_index", 1))
            state["status"] = JobLifecycleStatus.FAILED.value
            state["error_message"] = str(exc)
            self._mark_stage(state, failed_order, StageExecutionStatus.FAILED, 0, str(exc))
