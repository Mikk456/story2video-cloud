from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import httpx
import pytest

from app.config import BackendSettings
from app.models.schemas import (
    CharacterProfileDto,
    JobLifecycleStatus,
    LocationProfileDto,
    PipelineStageKey,
    SceneBreakdownDto,
    StageExecutionStatus,
    StageProgressDto,
    StoryAnalysisDto,
    TranscriptionSegmentDto,
)
from worker.cloud_worker import (
    STAGE_DEFINITIONS,
    CloudGpuWorker,
    detect_disk_space_mb,
    resolve_worker_credentials,
    verify_free_compute_environment,
)


def _stages(completed_until: int) -> list[dict]:
    return [
        StageProgressDto(
            order=order,
            key=key,
            title=title,
            status=StageExecutionStatus.COMPLETED if order <= completed_until else StageExecutionStatus.PENDING,
            progress_percent=100 if order <= completed_until else 0,
            detail="Done" if order <= completed_until else "Pending",
        ).model_dump(mode="json")
        for order, key, title in STAGE_DEFINITIONS
    ]


def test_resolve_worker_credentials_prefers_kaggle_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_secrets_mod = types.ModuleType("kaggle_secrets")

    class _Client:
        def get_secret(self, name: str) -> str:
            return {
                "ORCHESTRATOR_URL": "https://kaggle-orch.hf.space",
                "WORKER_TOKEN": "tok_from_kaggle",
                "WORKER_ID": "kaggle-t4-secret-1",
            }[name]

    fake_secrets_mod.UserSecretsClient = _Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_secrets_mod)
    monkeypatch.setenv("S2V_ORCHESTRATOR_URL", "https://fallback.example.com")
    monkeypatch.setenv("S2V_WORKER_TOKEN", "fallback_tok")
    monkeypatch.setenv("S2V_WORKER_ID", "fallback_id")

    url, token, worker_id = resolve_worker_credentials()
    assert url == "https://kaggle-orch.hf.space"
    assert token == "tok_from_kaggle"
    assert worker_id == "kaggle-t4-secret-1"


def test_environment_not_verified_without_gpu_or_with_low_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wan_repo = tmp_path / "Wan2.1"
    wan_repo.mkdir()
    (wan_repo / "generate.py").write_text("# wan", encoding="utf-8")
    wan_ckpt = tmp_path / "Wan2.1-T2V-1.3B"
    wan_ckpt.mkdir()
    (wan_ckpt / "config.json").write_text("{}", encoding="utf-8")
    whisper_bin = tmp_path / "whisper-cli"
    whisper_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    whisper_model = tmp_path / "ggml-small-q5_1.bin"
    whisper_model.write_bytes(b"GGML")
    qwen_model = tmp_path / "qwen.gguf"
    qwen_model.write_bytes(b"GGUF")

    cfg = BackendSettings(
        jobs_dir=tmp_path / "jobs",
        whisper_bin=str(whisper_bin),
        whisper_model_path=str(whisper_model),
        qwen_model_path=str(qwen_model),
        wan_repo_dir=str(wan_repo),
        wan_ckpt_dir=str(wan_ckpt),
        min_wan_vram_mb=10000,
    )

    monkeypatch.setattr("worker.cloud_worker.detect_gpu_vram", lambda: (None, 0))
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name == "llama_cpp" else None)

    env = verify_free_compute_environment(cfg, work_dir=tmp_path)
    assert env.is_ready is False
    assert env.wan21_ready is False

    # Low disk check blocks readiness even when GPU is present
    monkeypatch.setattr("worker.cloud_worker.detect_gpu_vram", lambda: ("Tesla T4", 15360))
    monkeypatch.setattr("worker.cloud_worker.detect_disk_space_mb", lambda _p=None: (512, 20000))
    low_disk_env = verify_free_compute_environment(cfg, work_dir=tmp_path)
    assert low_disk_env.disk_ready is False
    assert low_disk_env.is_ready is False


def test_heartbeat_interval_and_five_endpoint_contract_with_resume_and_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = BackendSettings(jobs_dir=tmp_path / "jobs", worker_heartbeat_ttl_sec=90)
    calls: list[tuple[str, str]] = []
    checkpoint_calls = 0
    upload_called = False
    wan_rendered_scenes: list[str] = []

    scene = SceneBreakdownDto(
        scene_id="scene_001",
        scene_number=1,
        scene_title="Opening",
        original_script_excerpt="Rain falls.",
        narration_text="Rain falls.",
        start_time_ms=0,
        end_time_ms=4000,
        estimated_duration_ms=4000,
        location_and_environment="Street",
        time_of_day="Night",
        character_actions_and_movements="Walks",
        facial_expressions="Calm",
        body_language="Steady",
        emotional_tone="Moody",
        camera_framing="Wide",
        camera_movement="Slow pan",
        lighting_and_atmosphere="Neon reflections",
        background_details="Alley",
        continuity_notes="Coat",
        wan_video_prompt="Realistic cinematic 2D animation of rain in alley",
        negative_prompt="3D",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal checkpoint_calls, upload_called
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/workers/heartbeat":
            return httpx.Response(200, json={"worker_id": "kaggle-1", "verified_for_full_pipeline": True})
        if request.url.path == "/api/v1/workers/claim":
            return httpx.Response(
                200,
                json={
                    "claimed": True,
                    "job_id": "job_test12345678",
                    "project_title": "Resume Test",
                    "language": "auto",
                    "script_text": "Rain falls.",
                    "audio_filename": "original_rain.mp3",
                    "audio_duration_ms": 4000,
                    "last_completed_stage": PipelineStageKey.WAN_PROMPT_PREPARATION.value,
                    "stages": _stages(9),  # Stages 1-9 ALREADY completed!
                    "transcription_segments": [
                        TranscriptionSegmentDto(segment_index=0, start_ms=0, end_ms=4000, text="Rain falls.").model_dump(mode="json")
                    ],
                    "story_analysis": StoryAnalysisDto(
                        normalized_script="Rain falls.",
                        chunk_count=1,
                        story_structure_summary="Short",
                        timeline_summary="4s",
                        continuity_report="OK",
                    ).model_dump(mode="json"),
                    "characters": [
                        CharacterProfileDto(
                            character_id="char_01",
                            name="Aarav",
                            appearance_description="Traveler",
                            clothing="Coat",
                            hair_and_facial_details="Short hair",
                            approximate_age="25",
                            personality="Calm",
                            voice_dialogue_reference="Narration",
                            visual_continuity_rules="Keep coat",
                        ).model_dump(mode="json")
                    ],
                    "locations": [
                        LocationProfileDto(
                            location_id="loc_01",
                            name="Street",
                            location_description="Wet alley",
                            environment="City",
                            lighting="Night",
                            important_objects=[],
                            continuity_rules="Keep wet street",
                        ).model_dump(mode="json")
                    ],
                    "scenes": [scene.model_dump(mode="json")],
                },
            )
        if request.url.path == "/api/v1/workers/jobs/job_test12345678/audio":
            return httpx.Response(200, content=b"ID3" + b"\x00" * 128)
        if request.url.path == "/api/v1/workers/jobs/job_test12345678/checkpoint":
            checkpoint_calls += 1
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["status"] != JobLifecycleStatus.FAILED.value
            return httpx.Response(
                200,
                json={
                    "job_id": "job_test12345678",
                    "project_title": "Resume Test",
                    "status": JobLifecycleStatus.PAUSED.value,
                    "current_stage_index": 10,
                    "progress_percent": 72,
                    "status_message": "Paused by user",
                    "stages": _stages(9),
                    "assigned_worker_id": None,
                },
            )
        if request.url.path == "/api/v1/workers/jobs/job_test12345678/upload-mp4":
            upload_called = True
            return httpx.Response(200, json={"status": "COMPLETED", "video_ready": True})
        raise AssertionError(f"Unexpected endpoint called: {request.method} {request.url.path}")

    worker = CloudGpuWorker(
        orchestrator_url="https://orch.example.com",
        worker_token="secret_tok",
        worker_id="kaggle-1",
        cfg=cfg,
        work_root=tmp_path / "worker_jobs",
        heartbeat_interval_sec=25,
        transport=httpx.MockTransport(handler),
    )
    assert 25 <= worker.heartbeat_interval_sec <= 30

    monkeypatch.setattr(
        "worker.cloud_worker.verify_free_compute_environment",
        lambda *_a, **_kw: type(
            "Env",
            (),
            {
                "gpu_name": "Tesla T4",
                "vram_mb": 15360,
                "ffmpeg_ready": True,
                "whisper_ready": True,
                "qwen_ready": True,
                "wan21_ready": True,
                "detail": "OK",
                "is_ready": True,
            },
        )(),
    )
    # Fail if Whisper or Qwen were called (stages 1-9 already completed!)
    monkeypatch.setattr("app.services.audio_processor.AudioProcessor.transcribe_with_whisper_cpp", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Whisper should be skipped")))
    monkeypatch.setattr("app.services.qwen_engine.QwenStoryEngine.analyze_full_story", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Qwen should be skipped")))
    monkeypatch.setattr(worker, "_render_scene_with_wan21", lambda s, _p, seed=None, **_kw: wan_rendered_scenes.append(s.scene_id))

    assert worker.run_once() is True
    assert checkpoint_calls == 1
    assert wan_rendered_scenes == []  # Stopped cleanly BEFORE Wan2.1 when orchestrator returned PAUSED
    assert upload_called is False
    allowed_paths = {
        "/api/v1/workers/heartbeat",
        "/api/v1/workers/claim",
        "/api/v1/workers/jobs/job_test12345678/audio",
        "/api/v1/workers/jobs/job_test12345678/checkpoint",
        "/api/v1/workers/jobs/job_test12345678/upload-mp4",
    }
    assert all(path in allowed_paths for _m, path in calls)
    worker.close()
