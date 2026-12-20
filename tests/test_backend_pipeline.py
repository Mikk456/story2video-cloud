from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import routes as api_routes
from app.config import BackendSettings
from app.main import app
from app.models.schemas import (
    CharacterProfileDto,
    JobLifecycleStatus,
    LocationProfileDto,
    PipelineStageKey,
    SceneBreakdownDto,
    SceneUpdateRequest,
    StageExecutionStatus,
    StageProgressDto,
    StoryAnalysisDto,
    TranscriptionSegmentDto,
    WorkerCheckpointRequest,
    WorkerHeartbeatRequest,
)
from app.services.audio_sync import synchronize_scenes_with_transcription
from app.services.auth import authenticate_user_token, authenticate_worker_token
from app.services.job_manager import STAGE_DEFINITIONS, JobManager, JobOwnershipError
from app.services.storage_manager import StorageManager
from app.services.worker_registry import WorkerRegistry


def _make_stage_list(completed_until: int) -> list[StageProgressDto]:
    out: list[StageProgressDto] = []
    for order, key, title in STAGE_DEFINITIONS:
        if order <= completed_until:
            out.append(
                StageProgressDto(
                    order=order,
                    key=key,
                    title=title,
                    status=StageExecutionStatus.COMPLETED,
                    progress_percent=100,
                    detail="Completed",
                )
            )
        else:
            out.append(
                StageProgressDto(
                    order=order,
                    key=key,
                    title=title,
                    status=StageExecutionStatus.PENDING,
                    progress_percent=0,
                    detail="Pending",
                )
            )
    return out


def _sample_scene(number: int = 1) -> SceneBreakdownDto:
    return SceneBreakdownDto(
        scene_id=f"scene_{number:03d}",
        scene_number=number,
        scene_title=f"Scene {number}",
        original_script_excerpt="A lantern glows on the ridge.",
        narration_text="A lantern glows on the ridge.",
        start_time_ms=0,
        end_time_ms=4500,
        estimated_duration_ms=4500,
        characters_present=["Aarav"],
        character_appearance_references=["char_01: Aarav"],
        location_and_environment="Misty Ridge",
        time_of_day="Night",
        character_actions_and_movements="Aarav lifts the brass lantern",
        facial_expressions="Determined",
        body_language="Steady stride",
        emotional_tone="Suspense",
        camera_framing="Medium wide",
        camera_movement="Slow dolly forward",
        lighting_and_atmosphere="Amber lantern glow against blue mist",
        background_details="Pine silhouettes",
        continuity_notes="Keep brass lantern in right hand",
        wan_video_prompt="Realistic cinematic 2D animation of Aarav walking on misty ridge",
        negative_prompt="3D render, static",
    )


def test_authentication_fail_closed_and_role_separation(tmp_path: Path) -> None:
    cfg = BackendSettings(
        jobs_dir=tmp_path / "jobs",
        api_auth_tokens="alice:alice_secret_token,bob:bob_secret_token",
        worker_auth_tokens="kaggle1:worker_secret_token",
        allow_unauthenticated_dev=False,
    )
    # Fail closed when unauthenticated
    client = TestClient(app)
    assert client.get("/api/v1/cloud/status").status_code == 401
    assert client.get("/api/v1/diagnostics").status_code == 401

    # Direct auth helper checks
    alice = authenticate_user_token(cfg, "Bearer alice_secret_token")
    assert alice.owner_id == "alice"
    assert alice.is_worker is False

    bob = authenticate_user_token(cfg, "Bearer bob_secret_token")
    assert bob.owner_id == "bob"

    worker = authenticate_worker_token(cfg, "Bearer worker_secret_token")
    assert worker.owner_id == "kaggle1"
    assert worker.is_worker is True

    # Cross-role tokens rejected
    with pytest.raises(Exception):
        authenticate_user_token(cfg, "Bearer worker_secret_token")
    with pytest.raises(Exception):
        authenticate_worker_token(cfg, "Bearer alice_secret_token")


def test_health_and_diagnostics_endpoints_with_isolated_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = BackendSettings(
        jobs_dir=tmp_path / "jobs",
        api_auth_tokens="alice:test_user_token",
        worker_auth_tokens="worker1:test_worker_token",
        allow_unauthenticated_dev=False,
        storage_mode="ephemeral",
    )
    storage = StorageManager(cfg)
    registry = WorkerRegistry(cfg, storage_manager=storage)
    manager = JobManager(cfg, worker_registry=registry, storage_manager=storage)

    monkeypatch.setattr(api_routes, "settings", cfg)
    monkeypatch.setattr("app.services.auth.settings", cfg)
    monkeypatch.setattr(api_routes, "storage_manager", storage)
    monkeypatch.setattr(api_routes, "worker_registry", registry)
    monkeypatch.setattr(api_routes, "job_manager", manager)

    client = TestClient(app)

    # Unauthenticated health probes work for HF Spaces / Render without leaking tokens
    for path in ("/api/v1/health", "/health", "/"):
        health_res = client.get(path)
        assert health_res.status_code == 200
        body = health_res.json()
        assert body["status"] == "ok"
        assert body["orchestrator_status"] == "online"
        assert body["storage_is_persistent"] is False
        assert body["auth_required"] is True
        assert body["worker_registered"] is False

    # Authenticated diagnostics endpoint returns full operational breakdown
    assert client.get("/api/v1/diagnostics").status_code == 401
    diag_res = client.get(
        "/api/v1/diagnostics",
        headers={"Authorization": "Bearer test_user_token"},
    )
    assert diag_res.status_code == 200
    diag = diag_res.json()
    assert diag["orchestrator"]["ai_models_executed_on_orchestrator"] is False
    assert diag["storage"]["mode"] == "ephemeral_local"
    assert diag["storage"]["database_ok"] is True
    assert diag["storage"]["is_writable"] is True
    assert len(diag["storage"]["requires_external_persistent_storage"]) >= 1
    assert diag["workers"]["worker_registered"] is False


def test_ownership_isolation_across_all_job_operations(tmp_path: Path) -> None:
    cfg = BackendSettings(jobs_dir=tmp_path / "jobs")
    storage = StorageManager(cfg)
    manager = JobManager(cfg, worker_registry=WorkerRegistry(cfg, storage), storage_manager=storage)

    created = manager.create_job(
        project_title="Private Story",
        script_text="Only Alice may view or mutate this job.",
        audio_filename="narration.mp3",
        audio_bytes=b"ID3fakeaudio",
        owner_id="alice",
    )

    for action in (
        lambda: manager.get_status(created.job_id, owner_id="bob"),
        lambda: manager.get_results(created.job_id, owner_id="bob"),
        lambda: manager.pause_job(created.job_id, owner_id="bob"),
        lambda: manager.cancel_job(created.job_id, owner_id="bob"),
        lambda: manager.start_or_resume_async(created.job_id, owner_id="bob"),
        lambda: manager.retry_job_async(created.job_id, owner_id="bob"),
        lambda: manager.update_scene(created.job_id, "scene_001", SceneUpdateRequest(scene_title="Hack"), owner_id="bob"),
        lambda: manager.get_video_file_path(created.job_id, owner_id="bob"),
    ):
        with pytest.raises(JobOwnershipError):
            action()


def test_sqlite_job_persistence_across_orchestrator_restart(tmp_path: Path) -> None:
    cfg = BackendSettings(jobs_dir=tmp_path / "jobs", min_wan_vram_mb=10000)
    storage_1 = StorageManager(cfg)
    registry_1 = WorkerRegistry(cfg, storage_manager=storage_1)
    manager_1 = JobManager(cfg, worker_registry=registry_1, storage_manager=storage_1)

    registry_1.record_heartbeat(
        WorkerHeartbeatRequest(
            worker_id="kaggle-t4-1",
            gpu_name="Tesla T4",
            vram_mb=15360,
            ffmpeg_ready=True,
            whisper_ready=True,
            qwen_ready=True,
            wan21_ready=True,
        )
    )
    created = manager_1.create_job(
        project_title="Persistent SQLite Story",
        script_text="The lighthouse shines through the storm.",
        audio_filename="storm.wav",
        audio_bytes=b"RIFF\x00\x00\x00\x00WAVEfmt ",
        owner_id="alice",
    )
    manager_1.start_or_resume_async(created.job_id, owner_id="alice")
    claim = manager_1.claim_next_job_for_worker("kaggle-t4-1")
    assert claim.claimed is True

    manager_1.apply_worker_checkpoint(
        created.job_id,
        WorkerCheckpointRequest(
            worker_id="kaggle-t4-1",
            status=JobLifecycleStatus.RUNNING,
            current_stage_index=10,
            progress_percent=75,
            status_message="Pre-production saved.",
            audio_duration_ms=4500,
            last_completed_stage=PipelineStageKey.WAN_PROMPT_PREPARATION,
            stages=_make_stage_list(9),
            transcription_segments=[
                TranscriptionSegmentDto(segment_index=0, start_ms=0, end_ms=4500, text="The lighthouse shines.", language="en")
            ],
            story_analysis=StoryAnalysisDto(
                normalized_script="The lighthouse shines through the storm.",
                chunk_count=1,
                story_structure_summary="1 act",
                timeline_summary="4.5s",
                continuity_report="Consistent",
            ),
            characters=[
                CharacterProfileDto(
                    character_id="char_01",
                    name="Aarav",
                    appearance_description="Traveler",
                    clothing="Coat",
                    hair_and_facial_details="Dark hair",
                    approximate_age="25",
                    personality="Calm",
                    voice_dialogue_reference="Narration",
                    visual_continuity_rules="Keep coat",
                )
            ],
            locations=[
                LocationProfileDto(
                    location_id="loc_01",
                    name="Lighthouse",
                    location_description="Stone tower",
                    environment="Coastal cliff",
                    lighting="Stormy moonlight",
                    important_objects=["Lantern"],
                    continuity_rules="Keep tower on cliff",
                )
            ],
            scenes=[_sample_scene(1)],
        ),
    )

    # Simulate fresh orchestrator process booting from the same SQLite DB
    storage_2 = StorageManager(cfg)
    registry_2 = WorkerRegistry(cfg, storage_manager=storage_2)
    manager_2 = JobManager(cfg, worker_registry=registry_2, storage_manager=storage_2)

    restored_status = manager_2.get_status(created.job_id, owner_id="alice")
    assert restored_status.project_title == "Persistent SQLite Story"
    assert restored_status.last_completed_stage == PipelineStageKey.WAN_PROMPT_PREPARATION
    assert restored_status.audio_duration_ms == 4500

    restored_results = manager_2.get_results(created.job_id, owner_id="alice")
    assert len(restored_results.transcription_segments) == 1
    assert len(restored_results.characters) == 1
    assert len(restored_results.locations) == 1
    assert len(restored_results.scenes) == 1


def test_worker_disconnection_returns_job_to_waiting_and_new_worker_resumes_from_checkpoint(
    tmp_path: Path,
) -> None:
    cfg = BackendSettings(
        jobs_dir=tmp_path / "jobs",
        worker_heartbeat_ttl_sec=30,
        min_wan_vram_mb=10000,
    )
    storage = StorageManager(cfg)
    registry = WorkerRegistry(cfg, storage_manager=storage)
    manager = JobManager(cfg, worker_registry=registry, storage_manager=storage)

    # Worker 1 connects & claims job
    registry.record_heartbeat(
        WorkerHeartbeatRequest(
            worker_id="kaggle-worker-1",
            gpu_name="Tesla T4",
            vram_mb=15360,
            ffmpeg_ready=True,
            whisper_ready=True,
            qwen_ready=True,
            wan21_ready=True,
        )
    )
    created = manager.create_job(
        project_title="Disconnect Recovery Story",
        script_text="A traveler crosses the bridge.",
        audio_filename="bridge.mp3",
        audio_bytes=b"ID3bridgeaudio",
        owner_id="alice",
    )
    manager.start_or_resume_async(created.job_id, owner_id="alice")
    claim1 = manager.claim_next_job_for_worker("kaggle-worker-1")
    assert claim1.claimed is True

    # Worker 1 uploads stages 1-9 checkpoint before disconnecting
    manager.apply_worker_checkpoint(
        created.job_id,
        WorkerCheckpointRequest(
            worker_id="kaggle-worker-1",
            status=JobLifecycleStatus.RUNNING,
            current_stage_index=10,
            progress_percent=75,
            status_message="Rendering Wan2.1 clip 1",
            audio_duration_ms=4500,
            last_completed_stage=PipelineStageKey.WAN_PROMPT_PREPARATION,
            stages=_make_stage_list(9),
            transcription_segments=[
                TranscriptionSegmentDto(segment_index=0, start_ms=0, end_ms=4500, text="A traveler crosses.", language="en")
            ],
            scenes=[_sample_scene(1)],
        ),
    )

    # Simulate Worker 1 heartbeat expiring (> TTL)
    expired_epoch_ms = int(time.time() * 1000) - 120_000
    storage.save_worker_record(
        worker_id="kaggle-worker-1",
        verified_for_full_pipeline=True,
        last_heartbeat_epoch_ms=expired_epoch_ms,
        payload={
            "worker_id": "kaggle-worker-1",
            "provider_label": "kaggle",
            "gpu_name": "Tesla T4",
            "vram_mb": 15360,
            "ffmpeg_ready": True,
            "whisper_ready": True,
            "qwen_ready": True,
            "wan21_ready": True,
            "verified_for_full_pipeline": True,
            "last_heartbeat_epoch_ms": expired_epoch_ms,
            "detail": "Expired",
        },
    )

    # Reconcile disconnected worker: job moves cleanly to WAITING_FOR_FREE_COMPUTE with checkpoints preserved
    recovered_count = manager.reconcile_disconnected_workers()
    assert recovered_count == 1
    waiting_status = manager.get_status(created.job_id, owner_id="alice")
    assert waiting_status.status == JobLifecycleStatus.WAITING_FOR_FREE_COMPUTE
    assert waiting_status.assigned_worker_id is None
    assert waiting_status.last_completed_stage == PipelineStageKey.WAN_PROMPT_PREPARATION

    # Worker 2 connects and claims the recovered job WITH its saved checkpoints!
    registry.record_heartbeat(
        WorkerHeartbeatRequest(
            worker_id="colab-worker-2",
            gpu_name="Tesla T4",
            vram_mb=15360,
            ffmpeg_ready=True,
            whisper_ready=True,
            qwen_ready=True,
            wan21_ready=True,
        )
    )
    claim2 = manager.claim_next_job_for_worker("colab-worker-2")
    assert claim2.claimed is True
    assert claim2.job_id == created.job_id
    assert claim2.last_completed_stage == PipelineStageKey.WAN_PROMPT_PREPARATION
    assert len(claim2.scenes) == 1
    assert len(claim2.transcription_segments) == 1

    # Worker 2 finishes and uploads final MP4
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128
    done = manager.store_completed_mp4(created.job_id, "colab-worker-2", mp4_bytes)
    assert done.status == JobLifecycleStatus.COMPLETED
    assert done.video_ready is True
    assert manager.get_video_file_path(created.job_id, owner_id="alice").read_bytes() == mp4_bytes


def test_pause_resume_retry_cancel_and_unverified_worker_rejection(tmp_path: Path) -> None:
    cfg = BackendSettings(jobs_dir=tmp_path / "jobs", min_wan_vram_mb=10000)
    storage = StorageManager(cfg)
    registry = WorkerRegistry(cfg, storage_manager=storage)
    manager = JobManager(cfg, worker_registry=registry, storage_manager=storage)

    unverified = registry.record_heartbeat(
        WorkerHeartbeatRequest(
            worker_id="cpu-only-worker",
            gpu_name=None,
            vram_mb=0,
            ffmpeg_ready=True,
            whisper_ready=True,
            qwen_ready=True,
            wan21_ready=False,
        )
    )
    assert unverified.verified_for_full_pipeline is False
    with pytest.raises(ValueError):
        manager.claim_next_job_for_worker("cpu-only-worker")

    created = manager.create_job(
        project_title="Lifecycle Test",
        script_text="Testing pause resume retry cancel.",
        audio_filename="life.mp3",
        audio_bytes=b"ID3life",
        owner_id="alice",
    )
    waiting = manager.start_or_resume_async(created.job_id, owner_id="alice")
    assert waiting.status == JobLifecycleStatus.WAITING_FOR_FREE_COMPUTE

    paused = manager.pause_job(created.job_id, owner_id="alice")
    assert paused.status == JobLifecycleStatus.PAUSED

    resumed = manager.start_or_resume_async(created.job_id, owner_id="alice")
    assert resumed.status == JobLifecycleStatus.WAITING_FOR_FREE_COMPUTE

    retried = manager.retry_job_async(created.job_id, owner_id="alice")
    assert retried.status == JobLifecycleStatus.WAITING_FOR_FREE_COMPUTE

    cancelled = manager.cancel_job(created.job_id, owner_id="alice")
    assert cancelled.status == JobLifecycleStatus.CANCELLED


def test_audio_sync_produces_contiguous_non_overlapping_variable_durations() -> None:
    segments = [
        TranscriptionSegmentDto(segment_index=0, start_ms=0, end_ms=3200, text="Opening valley mist and lantern glow"),
        TranscriptionSegmentDto(segment_index=1, start_ms=3200, end_ms=9800, text="Aarav crosses the stone bridge carefully"),
        TranscriptionSegmentDto(segment_index=2, start_ms=9800, end_ms=14500, text="The ancient gate creaks open slowly"),
    ]
    base_scenes = [
        SceneBreakdownDto(
            scene_id=f"scene_00{i}",
            scene_number=i,
            scene_title=f"Scene {i}",
            original_script_excerpt="Excerpt",
            narration_text=seg.text,
            start_time_ms=0,
            end_time_ms=0,
            estimated_duration_ms=0,
            location_and_environment="Valley",
            time_of_day="Night",
            character_actions_and_movements="Walks",
            facial_expressions="Focused",
            body_language="Alert",
            emotional_tone="Mystery",
            camera_framing="Wide",
            camera_movement="Pan",
            lighting_and_atmosphere="Moonlight",
            background_details="Pines",
            continuity_notes="Lantern",
            wan_video_prompt="2D animated scene",
            negative_prompt="3D",
        )
        for i, seg in enumerate(segments, start=1)
    ]
    synced = synchronize_scenes_with_transcription(base_scenes, segments, total_audio_duration_ms=14500)
    assert synced[0].start_time_ms == 0
    assert synced[-1].end_time_ms == 14500
    assert len({s.estimated_duration_ms for s in synced}) > 1
