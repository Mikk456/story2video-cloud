from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import BackendSettings  # noqa: E402
from app.models.schemas import (  # noqa: E402
    CharacterProfileDto,
    JobLifecycleStatus,
    LocationProfileDto,
    PipelineStageKey,
    SceneBreakdownDto,
    StageExecutionStatus,
    StageProgressDto,
    StoryAnalysisDto,
    TranscriptionSegmentDto,
    WorkerCheckpointRequest,
)
from app.services.audio_processor import AudioProcessor  # noqa: E402
from app.services.audio_sync import synchronize_scenes_with_transcription  # noqa: E402
from app.services.job_manager import STAGE_DEFINITIONS  # noqa: E402
from app.services.qwen_engine import QwenStoryEngine  # noqa: E402


@dataclass
class VerifiedWorkerEnvironment:
    gpu_name: Optional[str]
    vram_mb: int
    ffmpeg_ready: bool
    whisper_ready: bool
    qwen_ready: bool
    wan21_ready: bool
    detail: str

    @property
    def is_ready(self) -> bool:
        return (
            self.ffmpeg_ready
            and self.whisper_ready
            and self.qwen_ready
            and self.wan21_ready
            and self.vram_mb >= 10000
        )


def detect_gpu_vram() -> tuple[Optional[str], int]:
    """Verify real CUDA GPU & VRAM without fabricating hardware capabilities."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return str(props.name), int(props.total_memory // (1024 * 1024))
    except Exception:
        pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                name_part, vram_part = [p.strip() for p in first_line.split(",", 1)]
                return name_part, int(float(vram_part))
        except Exception:
            pass
    return None, 0


def verify_wan21_checkpoint(wan_repo_dir: str, wan_ckpt_dir: str) -> tuple[bool, str]:
    """
    Strictly verifies that the official Wan2.1 repository (generate.py) and
    Wan2.1-T2V-1.3B weights exist on disk before accepting jobs.
    Never swaps models or generates placeholder clips.
    """
    if not wan_repo_dir.strip() or not wan_ckpt_dir.strip():
        return False, "S2V_WAN_REPO_DIR or S2V_WAN_CKPT_DIR is not configured."
    repo_path = Path(wan_repo_dir).expanduser()
    ckpt_path = Path(wan_ckpt_dir).expanduser()
    generate_script = repo_path / "generate.py"
    if not generate_script.is_file():
        return False, f"Missing Wan2.1 generate.py at {generate_script}"
    if not ckpt_path.is_dir():
        return False, f"Missing Wan2.1 T2V-1.3B checkpoint directory at {ckpt_path}"
    has_weights = any(
        ckpt_path.glob(pattern)
        for pattern in ("*.safetensors", "*.pth", "*.bin", "config.json")
    )
    if not has_weights:
        return False, f"No Wan2.1 T2V-1.3B weight files found inside {ckpt_path}"
    return True, f"Verified Wan2.1 T2V-1.3B at {ckpt_path}"


def verify_free_compute_environment(cfg: BackendSettings) -> VerifiedWorkerEnvironment:
    gpu_name, vram_mb = detect_gpu_vram()
    ffmpeg_ok = bool(shutil.which(cfg.ffmpeg_bin) and shutil.which(cfg.ffprobe_bin))
    whisper_ok = bool(
        (shutil.which(cfg.whisper_bin) or Path(cfg.whisper_bin).is_file())
        and cfg.whisper_model_path
        and Path(cfg.whisper_model_path).is_file()
    )
    qwen_ok = bool(
        cfg.qwen_model_path
        and Path(cfg.qwen_model_path).is_file()
    )
    wan_ok, wan_detail = verify_wan21_checkpoint(cfg.wan_repo_dir, cfg.wan_ckpt_dir)

    details = [
        f"GPU={gpu_name or 'None'} ({vram_mb} MB VRAM)",
        f"FFmpeg={'OK' if ffmpeg_ok else 'Missing'}",
        f"Whisper.cpp={'OK' if whisper_ok else 'Missing'}",
        f"Qwen2.5-1.5B={'OK' if qwen_ok else 'Missing'}",
        f"Wan2.1-T2V-1.3B={'OK' if wan_ok else wan_detail}",
    ]
    return VerifiedWorkerEnvironment(
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        ffmpeg_ready=ffmpeg_ok,
        whisper_ready=whisper_ok,
        qwen_ready=qwen_ok,
        wan21_ready=wan_ok,
        detail=" | ".join(details),
    )


class CloudGpuWorker:
    """
    Remote free-compute worker client intended to run in Kaggle / Google Colab / Lightning
    sessions over HTTPS against the lightweight CPU cloud orchestrator.
    Executes Whisper.cpp -> Qwen2.5-1.5B-Instruct -> Wan2.1 T2V-1.3B -> FFmpeg sequentially,
    supports resuming from saved pre-production checkpoints, and maintains background heartbeats.
    """

    def __init__(
        self,
        orchestrator_url: str,
        worker_token: str,
        worker_id: str,
        cfg: BackendSettings,
        provider_label: str = "free-gpu-worker",
    ) -> None:
        cleaned_url = orchestrator_url.strip().rstrip("/")
        if not cleaned_url.startswith("https://"):
            raise ValueError("S2V_ORCHESTRATOR_URL must use https:// for remote cloud security.")
        if not worker_token.strip():
            raise ValueError("S2V_WORKER_TOKEN must be configured.")
        self.orchestrator_url = cleaned_url
        self.worker_token = worker_token.strip()
        self.worker_id = worker_id.strip() or "free-gpu-worker-1"
        self.provider_label = provider_label
        self.cfg = cfg
        self.client = httpx.Client(
            base_url=self.orchestrator_url,
            headers={"Authorization": f"Bearer {self.worker_token}"},
            timeout=120.0,
        )

    def send_heartbeat(self, env: VerifiedWorkerEnvironment) -> Dict[str, Any]:
        resp = self.client.post(
            "/api/v1/workers/heartbeat",
            json={
                "worker_id": self.worker_id,
                "provider_label": self.provider_label,
                "gpu_name": env.gpu_name,
                "vram_mb": env.vram_mb,
                "ffmpeg_ready": env.ffmpeg_ready,
                "whisper_ready": env.whisper_ready,
                "qwen_ready": env.qwen_ready,
                "wan21_ready": env.wan21_ready,
                "detail": env.detail,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def run_once(self) -> bool:
        env = verify_free_compute_environment(self.cfg)
        self.send_heartbeat(env)
        if not env.is_ready:
            return False

        claim = self.client.post("/api/v1/workers/claim", json={"worker_id": self.worker_id})
        claim.raise_for_status()
        payload = claim.json()
        if not payload.get("claimed"):
            return False

        job_id = payload["job_id"]
        stop_event = threading.Event()

        def _keepalive_loop() -> None:
            interval = max(15, min(30, self.cfg.worker_heartbeat_ttl_sec // 3))
            while not stop_event.wait(interval):
                try:
                    self.send_heartbeat(env)
                except Exception:
                    pass

        heartbeat_thread = threading.Thread(target=_keepalive_loop, daemon=True)
        heartbeat_thread.start()
        try:
            self._execute_claimed_job(job_id, payload)
        finally:
            stop_event.set()
            heartbeat_thread.join(timeout=2.0)
        return True

    def _push_checkpoint(self, job_id: str, req: WorkerCheckpointRequest) -> None:
        resp = self.client.post(
            f"/api/v1/workers/jobs/{job_id}/checkpoint",
            json=req.model_dump(mode="json"),
        )
        resp.raise_for_status()

    def _render_scene_with_wan21(
        self,
        scene: SceneBreakdownDto,
        output_clip: Path,
    ) -> None:
        """
        Invoke official Wan2.1 T2V-1.3B CLI (`Wan-Video/Wan2.1/generate.py`) with
        low-VRAM offload flags suitable for free 15-16 GB T4 GPUs.
        """
        repo_dir = Path(self.cfg.wan_repo_dir).expanduser().resolve()
        ckpt_dir = Path(self.cfg.wan_ckpt_dir).expanduser().resolve()
        frame_num = 81  # Wan2.1 standard 81-frame clip (~5s at 16fps) before FFmpeg time-fit
        cmd = [
            sys.executable,
            str(repo_dir / "generate.py"),
            "--task",
            "t2v-1.3B",
            "--size",
            "832*480",
            "--ckpt_dir",
            str(ckpt_dir),
            "--offload_model",
            "True",
            "--t5_cpu",
            "--sample_shift",
            "8",
            "--sample_guide_scale",
            "6",
            "--frame_num",
            str(frame_num),
            "--prompt",
            scene.wan_video_prompt,
            "--save_file",
            str(output_clip),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not output_clip.is_file() or output_clip.stat().st_size == 0:
            raise RuntimeError(
                f"Wan2.1 T2V-1.3B rendering failed for {scene.scene_id}: {proc.stderr[-400:]}"
            )

    def _assemble_final_mp4(
        self,
        clip_paths: List[tuple[Path, int]],
        original_audio: Path,
        output_mp4: Path,
    ) -> None:
        """
        Normalize each Wan2.1 clip duration to match its Whisper-synchronized scene duration,
        concatenate clips seamlessly, and mux the original preserved narration audio via FFmpeg.
        """
        ffmpeg = shutil.which(self.cfg.ffmpeg_bin) or self.cfg.ffmpeg_bin
        timed_clips: List[Path] = []
        work_dir = output_mp4.parent

        for idx, (clip, target_ms) in enumerate(clip_paths):
            target_sec = max(1.0, target_ms / 1000.0)
            timed_path = work_dir / f"timed_{idx:03d}.mp4"
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(clip),
                    "-t",
                    f"{target_sec:.3f}",
                    "-vf",
                    "fps=16,scale=832:480:force_original_aspect_ratio=decrease,pad=832:480:(ow-iw)/2:(oh-ih)/2",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(timed_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not timed_path.is_file():
                raise RuntimeError(f"FFmpeg clip timing failed: {proc.stderr[-300:]}")
            timed_clips.append(timed_path)

        concat_list = work_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in timed_clips),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-i",
                str(original_audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(output_mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not output_mp4.is_file() or output_mp4.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg final MP4 assembly failed: {proc.stderr[-400:]}")

    def _execute_claimed_job(self, job_id: str, claim_payload: Dict[str, Any]) -> None:
        raw_stages = claim_payload.get("stages") or []
        stages = (
            [StageProgressDto(**s) for s in raw_stages]
            if raw_stages
            else [StageProgressDto(order=order, key=key, title=title) for order, key, title in STAGE_DEFINITIONS]
        )
        audio_processor = AudioProcessor(self.cfg)
        qwen_engine = QwenStoryEngine(self.cfg)

        with tempfile.TemporaryDirectory(prefix=f"s2v_{job_id}_") as tmp:
            work_dir = Path(tmp)
            audio_resp = self.client.get(f"/api/v1/workers/jobs/{job_id}/audio")
            audio_resp.raise_for_status()
            audio_file = work_dir / Path(claim_payload.get("audio_filename") or "narration.mp3").name
            audio_file.write_bytes(audio_resp.content)
            script_text = claim_payload.get("script_text") or ""

            try:
                existing_scenes = [SceneBreakdownDto(**s) for s in (claim_payload.get("scenes") or [])]
                existing_segments = [
                    TranscriptionSegmentDto(**seg)
                    for seg in (claim_payload.get("transcription_segments") or [])
                ]
                has_preproduction_checkpoint = bool(
                    existing_scenes
                    and all(s.status == StageExecutionStatus.COMPLETED for s in stages[:9])
                )

                if has_preproduction_checkpoint:
                    prepared_scenes = existing_scenes
                    duration_ms = claim_payload.get("audio_duration_ms") or audio_processor.probe_duration_ms(audio_file)
                else:
                    # 1. Audio Prep
                    duration_ms = audio_processor.probe_duration_ms(audio_file)
                    wav_path = audio_processor.prepare_wav_for_whisper(audio_file, work_dir / "prepared_16k.wav")
                    stages[0].status = StageExecutionStatus.COMPLETED
                    stages[0].progress_percent = 100
                    stages[0].detail = "Audio prepared on free-compute worker."

                    # 2. Whisper.cpp transcription
                    if existing_segments and stages[1].status == StageExecutionStatus.COMPLETED:
                        segments = existing_segments
                    else:
                        segments = audio_processor.transcribe_with_whisper_cpp(
                            wav_path, work_dir / "whisper", language=claim_payload.get("language", "auto")
                        )
                        stages[1].status = StageExecutionStatus.COMPLETED
                        stages[1].progress_percent = 100
                        stages[1].detail = f"Transcribed {len(segments)} segments."

                    # 3-7. Qwen2.5-1.5B-Instruct
                    qwen_res = qwen_engine.analyze_full_story(script_text, segments)
                    for idx in range(2, 7):
                        stages[idx].status = StageExecutionStatus.COMPLETED
                        stages[idx].progress_percent = 100
                        stages[idx].detail = "Completed by Qwen2.5-1.5B-Instruct."

                    # 8-9. Sync & Wan prompt prep
                    synced_scenes = synchronize_scenes_with_transcription(
                        qwen_res["scenes"], segments, total_audio_duration_ms=duration_ms
                    )
                    prepared_scenes = [
                        s.model_copy(update={"processing_status": "READY_FOR_WAN2_1"}) for s in synced_scenes
                    ]
                    stages[7].status = StageExecutionStatus.COMPLETED
                    stages[7].progress_percent = 100
                    stages[8].status = StageExecutionStatus.COMPLETED
                    stages[8].progress_percent = 100

                    self._push_checkpoint(
                        job_id,
                        WorkerCheckpointRequest(
                            worker_id=self.worker_id,
                            status=JobLifecycleStatus.RUNNING,
                            current_stage_index=10,
                            progress_percent=75,
                            status_message="Pre-production complete. Rendering animated scenes with Wan2.1 T2V-1.3B…",
                            audio_duration_ms=duration_ms,
                            last_completed_stage=PipelineStageKey.WAN_PROMPT_PREPARATION,
                            stages=stages,
                            transcription_segments=segments,
                            story_analysis=qwen_res["story_analysis"],
                            characters=qwen_res["characters"],
                            locations=qwen_res["locations"],
                            scenes=prepared_scenes,
                        ),
                    )

                # 10. Wan2.1 T2V-1.3B per-scene rendering
                rendered: List[tuple[Path, int]] = []
                for idx, scene in enumerate(prepared_scenes):
                    clip_path = work_dir / f"scene_{idx:03d}.mp4"
                    self._render_scene_with_wan21(scene, clip_path)
                    rendered.append((clip_path, scene.estimated_duration_ms))

                stages[9].status = StageExecutionStatus.COMPLETED
                stages[9].progress_percent = 100
                stages[9].detail = f"Rendered {len(rendered)} scenes via Wan2.1 T2V-1.3B."

                # 11. FFmpeg MP4 assembly
                final_mp4 = work_dir / "final_output.mp4"
                self._assemble_final_mp4(rendered, audio_file, final_mp4)
                stages[10].status = StageExecutionStatus.COMPLETED
                stages[10].progress_percent = 100
                stages[10].detail = "Assembled synchronized MP4 via FFmpeg."

                # 12. Upload final MP4 to cloud orchestrator
                with final_mp4.open("rb") as fh:
                    up = self.client.post(
                        f"/api/v1/workers/jobs/{job_id}/upload-mp4",
                        data={"worker_id": self.worker_id},
                        files={"video_file": ("final_output.mp4", fh, "video/mp4")},
                    )
                    up.raise_for_status()
            except Exception as exc:
                self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.FAILED,
                        current_stage_index=10,
                        progress_percent=0,
                        status_message=f"Worker error: {exc}",
                        error_message=str(exc),
                        stages=stages,
                    ),
                )


def main() -> None:
    cfg = BackendSettings()
    orchestrator_url = os.environ.get("S2V_ORCHESTRATOR_URL", "")
    worker_token = os.environ.get("S2V_WORKER_TOKEN", "")
    worker_id = os.environ.get("S2V_WORKER_ID", "free-gpu-worker-1")
    worker = CloudGpuWorker(
        orchestrator_url=orchestrator_url,
        worker_token=worker_token,
        worker_id=worker_id,
        cfg=cfg,
    )
    poll_interval = int(os.environ.get("S2V_WORKER_POLL_SEC", "15"))
    while True:
        try:
            did_work = worker.run_once()
            time.sleep(2 if did_work else poll_interval)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            print(f"[cloud_worker] error: {exc}", file=sys.stderr)
            time.sleep(poll_interval)


if __name__ == "__main__":
    main()
