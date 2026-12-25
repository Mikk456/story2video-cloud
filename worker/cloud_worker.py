from __future__ import annotations

import gc
import importlib.util
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from app.services.audio_sync import (  # noqa: E402
    build_grounded_wan_prompt,
    expand_long_scenes_into_shots,
    synchronize_scenes_with_transcription,
)
from app.services.qwen_engine import QwenStoryEngine  # noqa: E402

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

MAX_MP4_UPLOAD_BYTES = 512 * 1024 * 1024


class JobInterruptedByOrchestrator(RuntimeError):
    """Raised when the orchestrator reports PAUSED, CANCELLED, or worker reassignment."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Job interrupted by orchestrator: {reason}")


@dataclass
class VerifiedWorkerEnvironment:
    gpu_name: Optional[str]
    vram_mb: int
    ffmpeg_ready: bool
    whisper_ready: bool
    qwen_ready: bool
    wan21_ready: bool
    detail: str
    disk_free_mb: int = 0
    disk_total_mb: int = 0
    disk_ready: bool = True
    min_vram_mb: int = 10000
    min_disk_mb: int = 4096

    @property
    def is_ready(self) -> bool:
        return (
            bool(self.gpu_name)
            and self.vram_mb >= self.min_vram_mb
            and self.disk_ready
            and self.ffmpeg_ready
            and self.whisper_ready
            and self.qwen_ready
            and self.wan21_ready
        )


def is_kaggle_runtime() -> bool:
    return Path("/kaggle/working").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def _read_kaggle_secret(secret_name: str) -> str:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
    except Exception:
        return ""
    try:
        value = UserSecretsClient().get_secret(secret_name)
        return str(value).strip() if value is not None else ""
    except Exception:
        return ""


def resolve_worker_credentials(
    orchestrator_url: Optional[str] = None,
    worker_token: Optional[str] = None,
    worker_id: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Resolve ORCHESTRATOR_URL, WORKER_TOKEN, and WORKER_ID strictly in priority order:
    1. Explicit function arguments
    2. Kaggle Secrets (kaggle_secrets.UserSecretsClient)
    3. Environment variables (unprefixed OR S2V_* prefixed)
    """
    resolved_url = (
        (orchestrator_url or "").strip()
        or _read_kaggle_secret("ORCHESTRATOR_URL")
        or _read_kaggle_secret("S2V_ORCHESTRATOR_URL")
        or os.environ.get("ORCHESTRATOR_URL", "").strip()
        or os.environ.get("S2V_ORCHESTRATOR_URL", "").strip()
    )
    resolved_token = (
        (worker_token or "").strip()
        or _read_kaggle_secret("WORKER_TOKEN")
        or _read_kaggle_secret("S2V_WORKER_TOKEN")
        or os.environ.get("WORKER_TOKEN", "").strip()
        or os.environ.get("S2V_WORKER_TOKEN", "").strip()
    )
    default_id = "kaggle-gpu-worker-1" if is_kaggle_runtime() else "free-gpu-worker-1"
    resolved_id = (
        (worker_id or "").strip()
        or _read_kaggle_secret("WORKER_ID")
        or _read_kaggle_secret("S2V_WORKER_ID")
        or os.environ.get("WORKER_ID", "").strip()
        or os.environ.get("S2V_WORKER_ID", "").strip()
        or default_id
    )
    return resolved_url, resolved_token, resolved_id


def default_worker_work_dir() -> Path:
    configured = os.environ.get("S2V_WORKER_WORK_DIR", "").strip()
    if configured:
        target = Path(configured).expanduser().resolve()
    elif Path("/kaggle/working").is_dir():
        target = Path("/kaggle/working/s2v_worker_jobs")
    else:
        target = Path(tempfile.gettempdir()) / "s2v_worker_jobs"
    target.mkdir(parents=True, exist_ok=True)
    return target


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


def detect_gpu_count(min_vram_mb: int = 10000) -> int:
    """Count real CUDA GPUs that meet the minimum VRAM requirement for Wan2.1 T2V-1.3B."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            eligible = 0
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                vram_mb = int(props.total_memory // (1024 * 1024))
                if vram_mb >= min_vram_mb:
                    eligible += 1
            return eligible
    except Exception:
        pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                eligible = 0
                for line in proc.stdout.strip().splitlines():
                    if line.strip() and int(float(line.strip())) >= min_vram_mb:
                        eligible += 1
                return eligible
        except Exception:
            pass
    return 0


def _snap_wan_frame_num(raw_frames: int) -> int:
    """Snap frame_num to the nearest valid Wan2.1 4n+1 value within [17, 81]."""
    clamped = max(17, min(81, raw_frames))
    return ((clamped - 1) // 4) * 4 + 1


def _resolve_shot_frame_num(target_ms: int, max_frames: int = 81) -> int:
    """
    Pick native Wan2.1 T2V-1.3B frame count (4n+1 at 16 fps) sized to the shot's duration
    so clips match their narration beat natively without wasting compute or looping.
    """
    cap = _snap_wan_frame_num(max_frames)
    if target_ms <= 0:
        return cap
    needed_frames = int(round((target_ms / 1000.0) * 16.0)) + 1
    snapped = _snap_wan_frame_num(needed_frames)
    return max(min(33, cap), min(cap, snapped))


def _resolve_wan_speed_flags() -> tuple[bool, bool]:
    """Return (force_fp16_on_t4, use_persistent_batch_runner) from env vars."""
    fp16_env = os.environ.get("S2V_WAN_FORCE_FP16", "true").strip().lower()
    force_fp16 = fp16_env not in ("false", "0", "no", "off")
    persist_env = os.environ.get("S2V_WAN_PERSISTENT_WORKER", "true").strip().lower()
    use_persistent = persist_env not in ("false", "0", "no", "off")
    return force_fp16, use_persistent


def _resolve_whisper_language(raw_lang: str, script_text: str) -> str:
    """Resolve Whisper language code with Devanagari Hindi auto-detection and env override."""
    env_lang = os.environ.get("S2V_WHISPER_LANG", "").strip().lower()
    if env_lang:
        return env_lang
    cleaned = (raw_lang or "").strip().lower()
    if cleaned and cleaned != "auto":
        return cleaned
    if script_text and re.search(r"[\u0900-\u097f]", script_text):
        return "hi"
    return "auto"


def _resolve_wan_render_config() -> tuple[int, int, str, bool]:
    """
    Read Wan2.1 T2V-1.3B speed & memory knobs from environment variables.
    Presets via `S2V_SPEED_PRESET` (default: `fast` for free Kaggle T4 / T4 x2):
      - fast:     steps=18, max_frames=49 (~3.1s native; ~2.5-3x faster, smoothly stretched up to 1.45x)
      - balanced: steps=22, max_frames=65 (~4.1s native)
      - quality:  steps=28, max_frames=81 (~5.1s native)
    Individual env overrides always win:
      - S2V_WAN_SAMPLE_STEPS
      - S2V_WAN_FRAME_NUM
      - S2V_WAN_OFFLOAD_MODEL (default false: keeps 1.3B DiT pinned in 15 GB T4 VRAM)
      - S2V_WAN_T5_CPU (default true: keeps T5 encoder off GPU VRAM)
    """
    preset = os.environ.get("S2V_SPEED_PRESET", "fast").strip().lower()
    preset_defaults = {
        "fast": (18, 49),
        "balanced": (22, 65),
        "quality": (28, 81),
    }
    default_steps, default_frames = preset_defaults.get(preset, (18, 49))

    try:
        raw_steps = int(os.environ.get("S2V_WAN_SAMPLE_STEPS", str(default_steps)).strip())
    except ValueError:
        raw_steps = default_steps
    sample_steps = max(10, min(60, raw_steps))

    try:
        raw_frames = int(os.environ.get("S2V_WAN_FRAME_NUM", str(default_frames)).strip())
    except ValueError:
        raw_frames = default_frames
    frame_num = _snap_wan_frame_num(raw_frames)

    offload_env = os.environ.get("S2V_WAN_OFFLOAD_MODEL", "false").strip().lower()
    offload_model = "False" if offload_env in ("false", "0", "no", "off") else "True"

    t5_cpu_env = os.environ.get("S2V_WAN_T5_CPU", "true").strip().lower()
    t5_cpu = t5_cpu_env not in ("false", "0", "no", "off")

    return sample_steps, frame_num, offload_model, t5_cpu


def detect_disk_space_mb(target_path: Optional[Path] = None) -> tuple[int, int]:
    probe_dir = (target_path or default_worker_work_dir()).resolve()
    probe_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(probe_dir)
    return int(usage.free // (1024 * 1024)), int(usage.total // (1024 * 1024))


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
        any(ckpt_path.glob(pattern))
        for pattern in ("*.safetensors", "*.pth", "*.bin", "config.json")
    )
    if not has_weights:
        return False, f"No Wan2.1 T2V-1.3B weight files found inside {ckpt_path}"
    return True, f"Verified Wan2.1 T2V-1.3B at {ckpt_path}"


def _release_memory() -> None:
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def verify_free_compute_environment(
    cfg: BackendSettings,
    work_dir: Optional[Path] = None,
) -> VerifiedWorkerEnvironment:
    gpu_name, vram_mb = detect_gpu_vram()
    gpu_ready = bool(gpu_name) and vram_mb >= cfg.min_wan_vram_mb

    min_disk_mb = max(512, int(os.environ.get("S2V_MIN_WORKER_DISK_MB", "4096")))
    disk_free_mb, disk_total_mb = detect_disk_space_mb(work_dir)
    disk_ready = disk_free_mb >= min_disk_mb

    ffmpeg_ok = bool(shutil.which(cfg.ffmpeg_bin) and shutil.which(cfg.ffprobe_bin))

    whisper_bin = cfg.whisper_bin.strip()
    whisper_model = cfg.whisper_model_path.strip()
    whisper_bin_ok = bool(whisper_bin) and bool(
        shutil.which(whisper_bin) or Path(whisper_bin).expanduser().is_file()
    )
    whisper_model_path = Path(whisper_model).expanduser() if whisper_model else None
    whisper_model_ok = bool(
        whisper_model_path and whisper_model_path.is_file() and whisper_model_path.stat().st_size > 0
    )
    whisper_ok = whisper_bin_ok and whisper_model_ok

    qwen_model = cfg.qwen_model_path.strip()
    qwen_model_path = Path(qwen_model).expanduser() if qwen_model else None
    qwen_model_ok = bool(
        qwen_model_path and qwen_model_path.is_file() and qwen_model_path.stat().st_size > 0
    )
    llama_cpp_ok = importlib.util.find_spec("llama_cpp") is not None
    qwen_ok = qwen_model_ok and llama_cpp_ok

    wan_files_ok, wan_detail = verify_wan21_checkpoint(cfg.wan_repo_dir, cfg.wan_ckpt_dir)
    wan_ok = wan_files_ok and gpu_ready

    details = [
        f"GPU={gpu_name or 'None'} ({vram_mb} MB VRAM, min={cfg.min_wan_vram_mb} MB)",
        f"DiskFree={disk_free_mb}/{disk_total_mb} MB (min={min_disk_mb} MB)",
        f"FFmpeg={'OK' if ffmpeg_ok else 'Missing'}",
        f"Whisper.cpp={'OK' if whisper_ok else 'Missing'}",
        f"Qwen2.5-1.5B={'OK' if qwen_ok else ('Missing llama_cpp' if qwen_model_ok and not llama_cpp_ok else 'Missing model')}",
        f"Wan2.1-T2V-1.3B={'OK' if wan_ok else (wan_detail if not wan_files_ok else 'Requires CUDA GPU >= min VRAM')}",
    ]
    return VerifiedWorkerEnvironment(
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        ffmpeg_ready=ffmpeg_ok,
        whisper_ready=whisper_ok,
        qwen_ready=qwen_ok,
        wan21_ready=wan_ok,
        detail=" | ".join(details),
        disk_free_mb=disk_free_mb,
        disk_total_mb=disk_total_mb,
        disk_ready=disk_ready,
        min_vram_mb=cfg.min_wan_vram_mb,
        min_disk_mb=min_disk_mb,
    )


class CloudGpuWorker:
    """
    Remote free-compute worker client for Kaggle / Google Colab GPU sessions over HTTPS.
    Strictly uses ONLY the 5 Cloud Orchestrator Worker API endpoints:
      1. POST /api/v1/workers/heartbeat
      2. POST /api/v1/workers/claim
      3. GET  /api/v1/workers/jobs/{job_id}/audio
      4. POST /api/v1/workers/jobs/{job_id}/checkpoint
      5. POST /api/v1/workers/jobs/{job_id}/upload-mp4
    Executes Whisper.cpp -> Qwen2.5-1.5B-Instruct -> Wan2.1 T2V-1.3B -> FFmpeg sequentially,
    skips already-completed stages on resume, honors Pause/Cancel immediately, and keeps
    heartbeats running every 25-30 seconds.
    """

    def __init__(
        self,
        orchestrator_url: str,
        worker_token: str,
        worker_id: str,
        cfg: BackendSettings,
        provider_label: Optional[str] = None,
        work_root: Optional[Path] = None,
        heartbeat_interval_sec: int = 25,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        cleaned_url = orchestrator_url.strip().rstrip("/")
        if not cleaned_url.startswith("https://"):
            raise ValueError("ORCHESTRATOR_URL must use https:// for remote cloud security.")
        if not worker_token.strip():
            raise ValueError("WORKER_TOKEN must be configured (via Kaggle Secrets or environment).")
        cleaned_worker_id = worker_id.strip() or ("kaggle-gpu-worker-1" if is_kaggle_runtime() else "free-gpu-worker-1")
        if not (2 <= len(cleaned_worker_id) <= 64):
            raise ValueError("WORKER_ID must be between 2 and 64 characters.")

        self.orchestrator_url = cleaned_url
        self.worker_token = worker_token.strip()
        self.worker_id = cleaned_worker_id
        self.provider_label = (
            provider_label
            or os.environ.get("S2V_PROVIDER_LABEL", "").strip()
            or ("kaggle-free-gpu" if is_kaggle_runtime() else "free-gpu-worker")
        )
        self.cfg = cfg
        self.work_root = (work_root or default_worker_work_dir()).resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.heartbeat_interval_sec = self._compute_heartbeat_interval(heartbeat_interval_sec)

        headers = {"Authorization": f"Bearer {self.worker_token}"}
        self.client = httpx.Client(
            base_url=self.orchestrator_url,
            headers=headers,
            timeout=httpx.Timeout(connect=30.0, read=120.0, write=120.0, pool=30.0),
            transport=transport,
        )
        self._heartbeat_client = httpx.Client(
            base_url=self.orchestrator_url,
            headers=headers,
            timeout=httpx.Timeout(connect=15.0, read=30.0, write=30.0, pool=15.0),
            transport=transport,
        )
        self._active_process_lock = threading.Lock()
        self._active_process: Optional[subprocess.Popen[str]] = None
        self._active_processes: set[subprocess.Popen[str]] = set()

    def _compute_heartbeat_interval(self, requested_sec: int) -> int:
        # Target 25-30 seconds while respecting server TTL so lease never expires.
        ttl_safe_cap = max(10, self.cfg.worker_heartbeat_ttl_sec // 3)
        if ttl_safe_cap < 25:
            return ttl_safe_cap
        return max(25, min(30, requested_sec, ttl_safe_cap))

    def close(self) -> None:
        self.client.close()
        self._heartbeat_client.close()

    def __enter__(self) -> CloudGpuWorker:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self._terminate_active_process()
        self.close()

    @staticmethod
    def _request_with_retry(
        fn: Callable[[], httpx.Response],
        max_attempts: int = 3,
        backoff_base_sec: float = 2.0,
    ) -> httpx.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = fn()
                if resp.status_code in (502, 503, 504) and attempt < max_attempts:
                    time.sleep(backoff_base_sec * attempt)
                    continue
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError:
                raise
            except httpx.RequestError as exc:
                last_exc = exc
                if attempt < max_attempts:
                    time.sleep(backoff_base_sec * attempt)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def send_heartbeat(
        self,
        env: VerifiedWorkerEnvironment,
        use_keepalive_client: bool = False,
    ) -> Dict[str, Any]:
        http_client = self._heartbeat_client if use_keepalive_client else self.client
        payload = {
            "worker_id": self.worker_id,
            "provider_label": self.provider_label,
            "gpu_name": env.gpu_name,
            "vram_mb": env.vram_mb,
            "ffmpeg_ready": env.ffmpeg_ready,
            "whisper_ready": env.whisper_ready,
            "qwen_ready": env.qwen_ready,
            "wan21_ready": env.wan21_ready,
            "detail": env.detail,
        }
        resp = self._request_with_retry(
            lambda: http_client.post("/api/v1/workers/heartbeat", json=payload),
            max_attempts=2,
            backoff_base_sec=1.5,
        )
        return resp.json()

    def run_once(self) -> bool:
        env = verify_free_compute_environment(self.cfg, work_dir=self.work_root)
        hb_ack = self.send_heartbeat(env)
        if not env.is_ready or not hb_ack.get("verified_for_full_pipeline", False):
            return False

        claim = self._request_with_retry(
            lambda: self.client.post("/api/v1/workers/claim", json={"worker_id": self.worker_id}),
            max_attempts=3,
        )
        payload = claim.json()
        if not payload.get("claimed"):
            return False

        job_id = str(payload["job_id"])
        stop_event = threading.Event()

        def _keepalive_loop() -> None:
            while not stop_event.wait(self.heartbeat_interval_sec):
                try:
                    fresh_env = verify_free_compute_environment(self.cfg, work_dir=self.work_root)
                    self.send_heartbeat(fresh_env, use_keepalive_client=True)
                except Exception as exc:
                    print(f"[cloud_worker] keepalive heartbeat warning: {exc}", file=sys.stderr)

        heartbeat_thread = threading.Thread(target=_keepalive_loop, daemon=True)
        heartbeat_thread.start()
        try:
            self._execute_claimed_job(job_id, payload)
        finally:
            stop_event.set()
            self._terminate_active_process()
            heartbeat_thread.join(timeout=3.0)
        return True

    def run_forever(
        self,
        poll_interval_sec: int = 25,
        max_jobs: Optional[int] = None,
        max_idle_seconds: Optional[int] = None,
    ) -> int:
        """
        Poll orchestrator continuously, keeping worker heartbeats alive every 25-30 seconds.
        Returns total claimed jobs processed in this session.
        """
        effective_poll = max(15, min(30, poll_interval_sec, self.heartbeat_interval_sec))
        jobs_processed = 0
        idle_started_at = time.monotonic()

        while True:
            if max_jobs is not None and jobs_processed >= max_jobs:
                break
            try:
                did_work = self.run_once()
                if did_work:
                    jobs_processed += 1
                    idle_started_at = time.monotonic()
                    time.sleep(2)
                else:
                    if (
                        max_idle_seconds is not None
                        and (time.monotonic() - idle_started_at) >= max_idle_seconds
                    ):
                        break
                    time.sleep(effective_poll)
            except KeyboardInterrupt:
                break
            except Exception as exc:
                print(f"[cloud_worker] poll error: {exc}", file=sys.stderr)
                time.sleep(effective_poll)
        return jobs_processed

    def _terminate_active_process(self) -> None:
        with self._active_process_lock:
            targets = list(self._active_processes)
            if self._active_process is not None and self._active_process not in targets:
                targets.append(self._active_process)
            self._active_processes.clear()
            self._active_process = None
        for proc in targets:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def _push_checkpoint(self, job_id: str, req: WorkerCheckpointRequest) -> Dict[str, Any]:
        body = req.model_dump(mode="json")
        resp = self._request_with_retry(
            lambda: self.client.post(f"/api/v1/workers/jobs/{job_id}/checkpoint", json=body),
            max_attempts=3,
        )
        return resp.json()

    def _ensure_not_interrupted(self, status_payload: Dict[str, Any]) -> None:
        status_val = str(status_payload.get("status") or "").upper()
        if status_val in (JobLifecycleStatus.PAUSED.value, JobLifecycleStatus.CANCELLED.value):
            raise JobInterruptedByOrchestrator(status_val)
        assigned = status_payload.get("assigned_worker_id")
        if assigned and assigned != self.worker_id:
            raise JobInterruptedByOrchestrator(f"REASSIGNED:{assigned}")

    def _download_job_audio(self, job_id: str, target_path: Path) -> None:
        part_path = target_path.with_suffix(target_path.suffix + ".part")
        with self.client.stream(
            "GET",
            f"/api/v1/workers/jobs/{job_id}/audio",
            timeout=httpx.Timeout(connect=30.0, read=300.0, write=60.0, pool=30.0),
        ) as resp:
            resp.raise_for_status()
            with part_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
        if not part_path.is_file() or part_path.stat().st_size == 0:
            raise RuntimeError("Downloaded narration audio is empty.")
        os.replace(part_path, target_path)

    def _is_valid_video_clip(self, clip_path: Path) -> bool:
        if not clip_path.is_file() or clip_path.stat().st_size < 1024:
            return False
        ffprobe = shutil.which(self.cfg.ffprobe_bin) or self.cfg.ffprobe_bin
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,width,height",
                    "-of",
                    "csv=p=0",
                    str(clip_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return proc.returncode == 0 and bool(proc.stdout.strip())
        except Exception:
            return False

    def _probe_video_duration_sec(self, clip_path: Path) -> Optional[float]:
        ffprobe = shutil.which(self.cfg.ffprobe_bin) or self.cfg.ffprobe_bin
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(clip_path),
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                val = float(proc.stdout.strip())
                return val if val > 0.05 else None
        except Exception:
            pass
        return None

    def _render_scene_batch_with_wan21(
        self,
        items: List[tuple[int, SceneBreakdownDto, Path]],
        gpu_index: int = 0,
        check_interrupted: Optional[Callable[[], None]] = None,
        on_scene_done: Optional[Callable[[int], None]] = None,
        interrupt_poll_sec: float = 20.0,
        script_fallback: Optional[str] = None,
    ) -> set[int]:
        """
        Render multiple scenes on ONE GPU inside a single warm `wan_batch_runner.py` process:
        - Loads Wan2.1 T2V-1.3B weights ONLY ONCE per GPU (saves ~2.5 min per shot).
        - Uses native FP16 Tensor Cores on Tesla T4 (sm_75) when S2V_WAN_FORCE_FP16=true.
        Returns the set of scene indices whose output MP4 passed validation.
        """
        import json as _json

        runner_script = (Path(__file__).resolve().parent / "wan_batch_runner.py").resolve()
        if not items or not runner_script.is_file():
            return set()

        repo_dir = Path(self.cfg.wan_repo_dir).expanduser().resolve()
        ckpt_dir = Path(self.cfg.wan_ckpt_dir).expanduser().resolve()
        sample_steps, max_frame_num, offload_model, t5_cpu = _resolve_wan_render_config()
        force_fp16, _ = _resolve_wan_speed_flags()

        work_parent = items[0][2].parent
        manifest_path = work_parent / f"wan_batch_gpu{gpu_index}.json"
        id_to_idx: Dict[str, int] = {}
        manifest_entries: List[Dict[str, Any]] = []
        for scene_idx, scene, clip_path in items:
            grounded_prompt = build_grounded_wan_prompt(scene, script_fallback=script_fallback)
            frame_num = _resolve_shot_frame_num(scene.estimated_duration_ms, max_frame_num)
            id_to_idx[scene.scene_id] = scene_idx
            manifest_entries.append(
                {
                    "scene_id": scene.scene_id,
                    "prompt": grounded_prompt,
                    "negative_prompt": scene.negative_prompt or "",
                    "frame_num": frame_num,
                    "sample_steps": sample_steps,
                    "seed": 42 + scene_idx * 17,
                    "size": "832*480",
                    "output_path": str(clip_path),
                }
            )
        manifest_path.write_text(_json.dumps(manifest_entries, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            sys.executable,
            str(runner_script),
            "--repo_dir",
            str(repo_dir),
            "--ckpt_dir",
            str(ckpt_dir),
            "--manifest",
            str(manifest_path),
            "--offload_model",
            offload_model,
            "--force_fp16",
            "true" if force_fp16 else "false",
            "--sample_solver",
            os.environ.get("S2V_WAN_SOLVER", "unipc").strip() or "unipc",
            "--sample_shift",
            "8",
            "--guide_scale",
            "6",
        ]
        if t5_cpu:
            cmd.append("--t5_cpu")

        proc_env = os.environ.copy()
        proc_env["PYTHONUNBUFFERED"] = "1"
        proc_env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        gpu_label = f"GPU{gpu_index}"
        print(
            f"[Wan2.1 {gpu_label}] Warm batch start: {len(items)} shots | "
            f"steps={sample_steps} max_frames={max_frame_num} offload={offload_model} "
            f"t5_cpu={t5_cpu} fp16={force_fp16}",
            flush=True,
        )

        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_dir),
            env=proc_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        completed_indices: set[int] = set()
        last_log_at = [0.0]

        def _drain_batch(stream: Any) -> None:
            if stream is None:
                return
            try:
                for raw_line in iter(stream.readline, ""):
                    for piece in raw_line.replace("\r", "\n").splitlines():
                        cleaned = piece.strip()
                        if not cleaned:
                            continue
                        if cleaned.startswith("[WanBatch] SCENE_DONE "):
                            parts = cleaned.split()
                            if len(parts) >= 3 and parts[2] in id_to_idx:
                                done_idx = id_to_idx[parts[2]]
                                done_clip = next((p for i, _s, p in items if i == done_idx), None)
                                if done_clip is not None and self._is_valid_video_clip(done_clip):
                                    completed_indices.add(done_idx)
                                    if on_scene_done is not None:
                                        on_scene_done(done_idx)
                            print(f"[{gpu_label}] {cleaned}", flush=True)
                            continue
                        low = cleaned.lower()
                        is_progress = "%" in cleaned or "it/s" in low or "s/it" in low
                        if is_progress:
                            if (time.monotonic() - last_log_at[0]) >= 4.0:
                                last_log_at[0] = time.monotonic()
                                print(f"[{gpu_label}] {cleaned}", flush=True)
                        else:
                            print(f"[{gpu_label}] {cleaned}", flush=True)
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        t_out = threading.Thread(target=_drain_batch, args=(proc.stdout,), daemon=True)
        t_err = threading.Thread(target=_drain_batch, args=(proc.stderr,), daemon=True)
        t_out.start()
        t_err.start()

        with self._active_process_lock:
            self._active_processes.add(proc)
            self._active_process = proc

        last_poll_at = time.monotonic()
        try:
            while proc.poll() is None:
                time.sleep(2.0)
                if check_interrupted is not None and (time.monotonic() - last_poll_at) >= interrupt_poll_sec:
                    last_poll_at = time.monotonic()
                    try:
                        check_interrupted()
                    except JobInterruptedByOrchestrator:
                        try:
                            proc.terminate()
                            proc.wait(timeout=5)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                        raise
        finally:
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            with self._active_process_lock:
                self._active_processes.discard(proc)
                if self._active_process is proc:
                    self._active_process = next(iter(self._active_processes), None)
            manifest_path.unlink(missing_ok=True)

        # Verify any output clips that completed right before process exit
        for scene_idx, _scene, clip_path in items:
            if scene_idx not in completed_indices and self._is_valid_video_clip(clip_path):
                completed_indices.add(scene_idx)
                if on_scene_done is not None:
                    on_scene_done(scene_idx)
        return completed_indices

    def _render_scene_with_wan21(
        self,
        scene: SceneBreakdownDto,
        output_clip: Path,
        seed: Optional[int] = None,
        check_interrupted: Optional[Callable[[], None]] = None,
        interrupt_poll_sec: float = 20.0,
        gpu_index: Optional[int] = None,
        script_fallback: Optional[str] = None,
    ) -> None:
        """
        Invoke official Wan2.1 T2V-1.3B CLI (`Wan-Video/Wan2.1/generate.py`) with
        speed-tuned, low-VRAM flags suitable for free 15-16 GB Kaggle T4 / T4 x2 GPUs.
        Streams live progress lines without deadlocking and terminates immediately if
        the orchestrator reports PAUSED or CANCELLED.
        """
        repo_dir = Path(self.cfg.wan_repo_dir).expanduser().resolve()
        ckpt_dir = Path(self.cfg.wan_ckpt_dir).expanduser().resolve()
        sample_steps, max_frame_num, offload_model, t5_cpu = _resolve_wan_render_config()
        frame_num = _resolve_shot_frame_num(scene.estimated_duration_ms, max_frame_num)
        grounded_prompt = build_grounded_wan_prompt(scene, script_fallback=script_fallback)
        part_clip = output_clip.with_suffix(".part.mp4")
        part_clip.unlink(missing_ok=True)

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
            offload_model,
            "--sample_steps",
            str(sample_steps),
            "--sample_shift",
            "8",
            "--sample_guide_scale",
            "6",
            "--frame_num",
            str(frame_num),
            "--prompt",
            grounded_prompt,
            "--save_file",
            str(part_clip),
        ]
        if t5_cpu:
            cmd.append("--t5_cpu")
        if seed is not None:
            cmd.extend(["--base_seed", str(seed)])

        proc_env = os.environ.copy()
        proc_env["PYTHONUNBUFFERED"] = "1"
        gpu_label = f"GPU{gpu_index}" if gpu_index is not None else "GPU0"
        if gpu_index is not None:
            proc_env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)

        print(
            f"[Wan2.1 {gpu_label}] Start {scene.scene_id} | steps={sample_steps} frames={frame_num} "
            f"offload={offload_model} t5_cpu={t5_cpu}",
            flush=True,
        )
        print(f"[Wan2.1 {gpu_label} {scene.scene_id}] Prompt: {grounded_prompt}", flush=True)
        scene_started_at = time.monotonic()

        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_dir),
            env=proc_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        stderr_tail: List[str] = []
        last_log_at = [0.0]

        def _should_print(line_clean: str) -> bool:
            if not line_clean:
                return False
            keywords = ("generating", "saving", "creating", "loading", "error", "traceback", "out of memory", "oom", "killed")
            low = line_clean.lower()
            if any(k in low for k in keywords):
                return True
            if ("%" in line_clean or "it/s" in low or "s/it" in low) and (time.monotonic() - last_log_at[0]) >= 4.0:
                last_log_at[0] = time.monotonic()
                return True
            return False

        def _drain_stream(stream: Any, collect_tail: bool) -> None:
            if stream is None:
                return
            try:
                for raw_line in iter(stream.readline, ""):
                    if collect_tail:
                        stderr_tail.append(raw_line)
                        if len(stderr_tail) > 40:
                            del stderr_tail[0]
                    # Handle tqdm carriage-return updates cleanly
                    for piece in raw_line.replace("\r", "\n").splitlines():
                        cleaned = piece.strip()
                        if _should_print(cleaned):
                            print(f"[Wan2.1 {gpu_label} {scene.scene_id}] {cleaned}", flush=True)
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        stdout_thread = threading.Thread(target=_drain_stream, args=(proc.stdout, False), daemon=True)
        stderr_thread = threading.Thread(target=_drain_stream, args=(proc.stderr, True), daemon=True)
        stdout_thread.start()
        stderr_thread.start()

        with self._active_process_lock:
            self._active_processes.add(proc)
            self._active_process = proc

        last_poll_at = time.monotonic()
        try:
            while proc.poll() is None:
                time.sleep(2.0)
                if check_interrupted is not None and (time.monotonic() - last_poll_at) >= interrupt_poll_sec:
                    last_poll_at = time.monotonic()
                    try:
                        check_interrupted()
                    except JobInterruptedByOrchestrator:
                        try:
                            proc.terminate()
                            proc.wait(timeout=5)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                        part_clip.unlink(missing_ok=True)
                        raise
        finally:
            stdout_thread.join(timeout=2.0)
            stderr_thread.join(timeout=2.0)
            with self._active_process_lock:
                self._active_processes.discard(proc)
                if self._active_process is proc:
                    self._active_process = next(iter(self._active_processes), None)

        if proc.returncode != 0 or not part_clip.is_file() or part_clip.stat().st_size == 0:
            part_clip.unlink(missing_ok=True)
            tail_err = "".join(stderr_tail)[-600:]
            raise RuntimeError(f"Wan2.1 T2V-1.3B rendering failed for {scene.scene_id}: {tail_err}")

        os.replace(part_clip, output_clip)
        if not self._is_valid_video_clip(output_clip):
            output_clip.unlink(missing_ok=True)
            raise RuntimeError(f"Wan2.1 produced invalid video output for {scene.scene_id}.")
        elapsed_sec = time.monotonic() - scene_started_at
        print(f"[Wan2.1 {gpu_label}] Finished {scene.scene_id} in {elapsed_sec:.1f}s", flush=True)

    def _assemble_final_mp4(
        self,
        clip_paths: List[tuple[Path, int]],
        original_audio: Path,
        output_mp4: Path,
    ) -> None:
        """
        Time-match each unique Wan2.1 clip to its Whisper-synchronized shot duration
        WITHOUT looping back to frame 0, apply smooth crossfade transitions between
        consecutive shots, and mux the original preserved narration audio via FFmpeg.
        """
        if not clip_paths:
            raise RuntimeError("No Wan2.1 rendered clips available for FFmpeg assembly.")

        ffmpeg = shutil.which(self.cfg.ffmpeg_bin) or self.cfg.ffmpeg_bin
        timed_clips: List[tuple[Path, float]] = []
        work_dir = output_mp4.parent
        part_output = output_mp4.with_suffix(".part.mp4")
        part_output.unlink(missing_ok=True)

        fade_sec = 0.30 if len(clip_paths) > 1 else 0.0

        for idx, (clip, target_ms) in enumerate(clip_paths):
            base_target_sec = max(0.5, target_ms / 1000.0)
            # Reserve slight overlap for non-final shots so xfade keeps total video aligned with audio
            is_last = idx == len(clip_paths) - 1
            desired_sec = base_target_sec + (0.0 if is_last else fade_sec)
            clip_dur = self._probe_video_duration_sec(clip)

            filters: List[str] = []
            if clip_dur is not None and clip_dur + 0.02 < desired_sec:
                # Smooth gentle slow-motion (up to 1.45x) + final-frame hold for tiny remainder; NEVER loop!
                ratio = min(1.45, desired_sec / clip_dur)
                filters.append(f"setpts={ratio:.4f}*PTS")
                stretched_dur = clip_dur * ratio
                if stretched_dur + 0.02 < desired_sec:
                    pad_dur = desired_sec - stretched_dur + 0.10
                    filters.append(f"tpad=stop_mode=clone:stop_duration={pad_dur:.3f}")

            filters.extend(
                [
                    "fps=16",
                    "scale=832:480:force_original_aspect_ratio=decrease",
                    "pad=832:480:(ow-iw)/2:(oh-ih)/2",
                    "format=yuv420p",
                ]
            )
            vf_chain = ",".join(filters)
            timed_path = work_dir / f"timed_{idx:03d}.mp4"
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(clip),
                    "-t",
                    f"{desired_sec:.3f}",
                    "-vf",
                    vf_chain,
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "21",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    str(timed_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not timed_path.is_file() or timed_path.stat().st_size == 0:
                raise RuntimeError(f"FFmpeg clip timing failed for clip {idx}: {proc.stderr[-300:]}")
            actual_timed = self._probe_video_duration_sec(timed_path) or desired_sec
            timed_clips.append((timed_path, actual_timed))

        assembled_ok = False
        if len(timed_clips) > 1:
            # Build smooth crossfade chain between consecutive unique shots
            inputs: List[str] = []
            for p, _dur in timed_clips:
                inputs.extend(["-i", str(p)])
            inputs.extend(["-i", str(original_audio)])

            filter_parts: List[str] = []
            prev_label = "0:v"
            running_offset = timed_clips[0][1] - fade_sec
            for i in range(1, len(timed_clips)):
                next_label = f"{i}:v"
                out_label = f"v{i}"
                safe_offset = max(0.05, running_offset)
                filter_parts.append(
                    f"[{prev_label}][{next_label}]xfade=transition=fade:duration={fade_sec:.2f}:offset={safe_offset:.3f}[{out_label}]"
                )
                prev_label = out_label
                running_offset = safe_offset + timed_clips[i][1] - fade_sec

            audio_input_idx = len(timed_clips)
            xfade_proc = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    *inputs,
                    "-filter_complex",
                    ";".join(filter_parts),
                    "-map",
                    f"[{prev_label}]",
                    "-map",
                    f"{audio_input_idx}:a:0",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "22",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(part_output),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if xfade_proc.returncode == 0 and part_output.is_file() and part_output.stat().st_size >= 64:
                assembled_ok = True
            else:
                part_output.unlink(missing_ok=True)
                print(
                    f"[FFmpeg] xfade unavailable or failed, falling back to clean concat: {xfade_proc.stderr[-200:]}",
                    flush=True,
                )

        if not assembled_ok:
            concat_list = work_dir / "concat.txt"
            concat_list.write_text(
                "\n".join(f"file '{p.as_posix()}'" for p, _dur in timed_clips),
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
                    "-crf",
                    "22",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(part_output),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not part_output.is_file() or part_output.stat().st_size < 64:
                part_output.unlink(missing_ok=True)
                raise RuntimeError(f"FFmpeg final MP4 assembly failed: {proc.stderr[-400:]}")

        os.replace(part_output, output_mp4)
        file_size = output_mp4.stat().st_size
        if file_size > MAX_MP4_UPLOAD_BYTES:
            raise RuntimeError(
                f"Final MP4 ({file_size // (1024 * 1024)} MB) exceeds 512 MB orchestrator upload limit."
            )

    def _upload_final_mp4(self, job_id: str, final_mp4: Path) -> Dict[str, Any]:
        def _do_upload() -> httpx.Response:
            with final_mp4.open("rb") as fh:
                return self.client.post(
                    f"/api/v1/workers/jobs/{job_id}/upload-mp4",
                    data={"worker_id": self.worker_id},
                    files={"video_file": ("final_output.mp4", fh, "video/mp4")},
                    timeout=httpx.Timeout(connect=30.0, read=600.0, write=600.0, pool=30.0),
                )

        resp = self._request_with_retry(_do_upload, max_attempts=3, backoff_base_sec=3.0)
        return resp.json()

    def _execute_claimed_job(self, job_id: str, claim_payload: Dict[str, Any]) -> None:
        raw_stages = claim_payload.get("stages") or []
        stages = (
            [StageProgressDto(**s) for s in raw_stages]
            if len(raw_stages) == len(STAGE_DEFINITIONS)
            else [StageProgressDto(order=order, key=key, title=title) for order, key, title in STAGE_DEFINITIONS]
        )
        audio_processor = AudioProcessor(self.cfg)
        qwen_engine = QwenStoryEngine(self.cfg)

        job_dir = (self.work_root / job_id).resolve()
        job_dir.relative_to(self.work_root)
        job_dir.mkdir(parents=True, exist_ok=True)

        audio_name = Path(claim_payload.get("audio_filename") or "narration.mp3").name
        audio_file = job_dir / audio_name
        script_text = str(claim_payload.get("script_text") or "")

        def stage_done(order: int) -> bool:
            return stages[order - 1].status == StageExecutionStatus.COMPLETED

        def last_done_key() -> Optional[PipelineStageKey]:
            done = [s.key for s in stages if s.status == StageExecutionStatus.COMPLETED]
            return done[-1] if done else None

        def set_stage(order: int, status: StageExecutionStatus, progress: int, detail: str) -> None:
            stages[order - 1].status = status
            stages[order - 1].progress_percent = progress
            stages[order - 1].detail = detail

        current_stage_order = 1

        try:
            if not audio_file.is_file() or audio_file.stat().st_size == 0:
                self._download_job_audio(job_id, audio_file)

            duration_ms: Optional[int] = claim_payload.get("audio_duration_ms")
            segments: List[TranscriptionSegmentDto] = [
                TranscriptionSegmentDto(**seg)
                for seg in (claim_payload.get("transcription_segments") or [])
            ]
            story_analysis: Optional[StoryAnalysisDto] = (
                StoryAnalysisDto(**claim_payload["story_analysis"])
                if claim_payload.get("story_analysis")
                else None
            )
            characters: List[CharacterProfileDto] = [
                CharacterProfileDto(**c) for c in (claim_payload.get("characters") or [])
            ]
            locations: List[LocationProfileDto] = [
                LocationProfileDto(**loc) for loc in (claim_payload.get("locations") or [])
            ]
            scenes: List[SceneBreakdownDto] = [
                SceneBreakdownDto(**s) for s in (claim_payload.get("scenes") or [])
            ]

            wav_path = job_dir / "prepared_16k.wav"

            # Stage 1: AUDIO_PREPARATION
            if stage_done(1) and duration_ms:
                pass
            else:
                current_stage_order = 1
                set_stage(1, StageExecutionStatus.IN_PROGRESS, 20, "Preparing 16 kHz mono narration WAV on GPU worker…")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=1,
                        progress_percent=5,
                        status_message="Stage 1/12: Preparing narration audio…",
                        last_completed_stage=last_done_key(),
                        stages=stages,
                    ),
                )
                self._ensure_not_interrupted(ack)

                duration_ms = audio_processor.probe_duration_ms(audio_file)
                audio_processor.prepare_wav_for_whisper(audio_file, wav_path)
                set_stage(1, StageExecutionStatus.COMPLETED, 100, "Narration audio prepared while preserving original file.")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=2,
                        progress_percent=10,
                        status_message="Stage 1/12 complete. Ready for Whisper.cpp transcription…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=PipelineStageKey.AUDIO_PREPARATION,
                        stages=stages,
                    ),
                )
                self._ensure_not_interrupted(ack)

            # Stage 2: AUDIO_TRANSCRIPTION
            if stage_done(2) and segments:
                pass
            else:
                current_stage_order = 2
                if not wav_path.is_file() or wav_path.stat().st_size == 0:
                    audio_processor.prepare_wav_for_whisper(audio_file, wav_path)
                set_stage(2, StageExecutionStatus.IN_PROGRESS, 20, "Transcribing narration with Whisper.cpp…")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=2,
                        progress_percent=12,
                        status_message="Stage 2/12: Running Whisper.cpp transcription…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=last_done_key(),
                        stages=stages,
                    ),
                )
                self._ensure_not_interrupted(ack)

                whisper_lang = _resolve_whisper_language(
                    str(claim_payload.get("language") or "auto"),
                    script_text,
                )
                segments = audio_processor.transcribe_with_whisper_cpp(
                    wav_path,
                    job_dir / "whisper_output",
                    language=whisper_lang,
                )
                set_stage(2, StageExecutionStatus.COMPLETED, 100, f"Transcribed {len(segments)} timestamped segments.")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=3,
                        progress_percent=22,
                        status_message="Stage 2/12 complete. Ready for Qwen2.5-1.5B-Instruct story analysis…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=PipelineStageKey.AUDIO_TRANSCRIPTION,
                        stages=stages,
                        transcription_segments=segments,
                    ),
                )
                self._ensure_not_interrupted(ack)

            # Stages 3-7: Qwen2.5-1.5B-Instruct Story Understanding & Extraction
            if all(stage_done(o) for o in (3, 4, 5, 6, 7)) and story_analysis is not None and scenes:
                pass
            else:
                current_stage_order = 3
                set_stage(3, StageExecutionStatus.IN_PROGRESS, 20, "Analyzing complete script with Qwen2.5-1.5B-Instruct…")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=3,
                        progress_percent=28,
                        status_message="Stages 3-7/12: Running Qwen2.5-1.5B-Instruct story breakdown…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=last_done_key(),
                        stages=stages,
                    ),
                )
                self._ensure_not_interrupted(ack)

                qwen_res = qwen_engine.analyze_full_story(
                    script_text,
                    segments,
                    target_duration_ms=duration_ms,
                )
                _release_memory()

                story_analysis = qwen_res["story_analysis"]
                characters = qwen_res["characters"]
                locations = qwen_res["locations"]
                scenes = qwen_res["scenes"]
                print(
                    f"[Qwen] Extracted {len(characters)} chars, {len(locations)} locs, {len(scenes)} scenes.",
                    flush=True,
                )
                for _s in scenes:
                    print(f"[Qwen] {_s.scene_id} ({_s.scene_title}): {_s.wan_video_prompt[:220]}", flush=True)

                set_stage(3, StageExecutionStatus.COMPLETED, 100, "Script segmented and story structure analyzed.")
                set_stage(4, StageExecutionStatus.COMPLETED, 100, f"Extracted {len(characters)} persistent characters.")
                set_stage(5, StageExecutionStatus.COMPLETED, 100, f"Extracted {len(locations)} persistent locations.")
                set_stage(6, StageExecutionStatus.COMPLETED, 100, f"Generated {len(scenes)} structured 2D animation scenes.")
                set_stage(7, StageExecutionStatus.COMPLETED, 100, story_analysis.continuity_report)

                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=8,
                        progress_percent=58,
                        status_message="Stages 3-7/12 complete. Synchronizing scene timeline with narration…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=PipelineStageKey.CONTINUITY_VERIFICATION,
                        stages=stages,
                        transcription_segments=segments,
                        story_analysis=story_analysis,
                        characters=characters,
                        locations=locations,
                        scenes=scenes,
                    ),
                )
                self._ensure_not_interrupted(ack)

            # Stage 8: AUDIO_SYNCHRONIZATION
            if stage_done(8) and scenes:
                pass
            else:
                current_stage_order = 8
                scenes = synchronize_scenes_with_transcription(
                    scenes,
                    segments,
                    total_audio_duration_ms=duration_ms,
                )
                scenes = expand_long_scenes_into_shots(
                    scenes,
                    max_shot_ms=5200,
                    segments=segments,
                    script_text=script_text,
                )
                set_stage(
                    8,
                    StageExecutionStatus.COMPLETED,
                    100,
                    f"Synchronized {len(scenes)} distinct shots with Whisper timestamps.",
                )
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=9,
                        progress_percent=66,
                        status_message="Stage 8/12 complete. Preparing Wan2.1 T2V-1.3B prompts…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=PipelineStageKey.AUDIO_SYNCHRONIZATION,
                        stages=stages,
                        scenes=scenes,
                    ),
                )
                self._ensure_not_interrupted(ack)

            # Stage 9: WAN_PROMPT_PREPARATION
            if stage_done(9) and scenes:
                prepared_scenes = scenes
            else:
                current_stage_order = 9
                prepared_scenes = [
                    s.model_copy(
                        update={
                            "wan_video_prompt": build_grounded_wan_prompt(s, script_fallback=script_text),
                            "processing_status": "READY_FOR_WAN2_1",
                        }
                    )
                    for s in scenes
                ]
                set_stage(9, StageExecutionStatus.COMPLETED, 100, f"Prepared {len(prepared_scenes)} Wan2.1 T2V-1.3B prompts.")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=10,
                        progress_percent=72,
                        status_message="Pre-production complete. Starting Wan2.1 T2V-1.3B scene rendering…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=PipelineStageKey.WAN_PROMPT_PREPARATION,
                        stages=stages,
                        transcription_segments=segments,
                        story_analysis=story_analysis,
                        characters=characters,
                        locations=locations,
                        scenes=prepared_scenes,
                    ),
                )
                self._ensure_not_interrupted(ack)

            if not prepared_scenes:
                raise RuntimeError("No scenes available for Wan2.1 T2V-1.3B rendering.")

            # Guard older checkpoints where Stage 8/9 saved a single oversized scene (>5.5s)
            if len(prepared_scenes) == 1 and prepared_scenes[0].estimated_duration_ms > 5500:
                prepared_scenes = expand_long_scenes_into_shots(
                    prepared_scenes,
                    max_shot_ms=5200,
                    segments=segments,
                    script_text=script_text,
                )
                print(
                    f"[cloud_worker] Expanded single long scene into {len(prepared_scenes)} unique shots for Wan2.1 T2V-1.3B.",
                    flush=True,
                )

            # Stage 10: WAN_SCENE_RENDERING (Wan2.1 T2V-1.3B ONLY)
            current_stage_order = 10
            rendered: List[tuple[Path, int]] = []
            total_scenes = len(prepared_scenes)

            if stage_done(10) and all(
                self._is_valid_video_clip(job_dir / f"scene_{i:03d}.mp4")
                for i in range(total_scenes)
            ):
                rendered = [
                    (job_dir / f"scene_{i:03d}.mp4", prepared_scenes[i].estimated_duration_ms)
                    for i in range(total_scenes)
                ]
            else:
                pending_indices = [
                    idx
                    for idx in range(total_scenes)
                    if not self._is_valid_video_clip(job_dir / f"scene_{idx:03d}.mp4")
                ]
                detected_gpus = detect_gpu_count(self.cfg.min_wan_vram_mb)
                try:
                    configured_max_gpus = int(os.environ.get("S2V_MAX_PARALLEL_GPUS", str(max(1, detected_gpus))).strip())
                except ValueError:
                    configured_max_gpus = max(1, detected_gpus)
                parallel_workers = max(1, min(detected_gpus, configured_max_gpus, len(pending_indices), 2))

                _force_fp16, use_persistent_worker = _resolve_wan_speed_flags()
                runner_exists = (Path(__file__).resolve().parent / "wan_batch_runner.py").is_file()

                if parallel_workers <= 1:
                    if use_persistent_worker and runner_exists and len(pending_indices) >= 2:
                        ckpt_lock_s = threading.Lock()
                        done_count_s = total_scenes - len(pending_indices)
                        batch_items_s = [
                            (i, prepared_scenes[i], job_dir / f"scene_{i:03d}.mp4")
                            for i in pending_indices
                        ]

                        def _push_single_batch_progress(msg: str) -> None:
                            with ckpt_lock_s:
                                s_pct = int((done_count_s / total_scenes) * 100)
                                o_pct = 72 + int((done_count_s / total_scenes) * 20)
                                set_stage(10, StageExecutionStatus.IN_PROGRESS, s_pct, msg)
                                ack_b = self._push_checkpoint(
                                    job_id,
                                    WorkerCheckpointRequest(
                                        worker_id=self.worker_id,
                                        status=JobLifecycleStatus.RUNNING,
                                        current_stage_index=10,
                                        progress_percent=o_pct,
                                        status_message=msg,
                                        audio_duration_ms=duration_ms,
                                        last_completed_stage=PipelineStageKey.WAN_PROMPT_PREPARATION,
                                        stages=stages,
                                    ),
                                )
                                self._ensure_not_interrupted(ack_b)

                        def _on_done_s(_done_idx: int) -> None:
                            nonlocal done_count_s
                            with ckpt_lock_s:
                                done_count_s += 1
                            _push_single_batch_progress(
                                f"Stage 10/12: Completed {done_count_s}/{total_scenes} scenes via warm Wan2.1 T2V-1.3B…"
                            )

                        _push_single_batch_progress(
                            f"Stage 10/12: Loading warm Wan2.1 T2V-1.3B once for {len(pending_indices)} scenes…"
                        )
                        try:
                            self._render_scene_batch_with_wan21(
                                batch_items_s,
                                gpu_index=0,
                                check_interrupted=lambda: _push_single_batch_progress(
                                    f"Stage 10/12: Rendered {done_count_s}/{total_scenes} scenes (warm Wan2.1 T2V-1.3B)…"
                                ),
                                on_scene_done=_on_done_s,
                                script_fallback=script_text,
                            )
                        except JobInterruptedByOrchestrator:
                            raise
                        except Exception as batch_exc:
                            print(
                                f"[cloud_worker] Warm batch runner fallback triggered: {batch_exc}",
                                flush=True,
                            )
                        _release_memory()

                    for idx, scene in enumerate(prepared_scenes):
                        clip_path = job_dir / f"scene_{idx:03d}.mp4"
                        scene_pct = int((idx / total_scenes) * 100)
                        overall_pct = 72 + int((idx / total_scenes) * 20)

                        set_stage(
                            10,
                            StageExecutionStatus.IN_PROGRESS,
                            scene_pct,
                            f"Rendering scene {idx + 1}/{total_scenes} via Wan2.1 T2V-1.3B…",
                        )
                        ack = self._push_checkpoint(
                            job_id,
                            WorkerCheckpointRequest(
                                worker_id=self.worker_id,
                                status=JobLifecycleStatus.RUNNING,
                                current_stage_index=10,
                                progress_percent=overall_pct,
                                status_message=f"Stage 10/12: Rendering scene {idx + 1}/{total_scenes} ({scene.scene_title}) with Wan2.1 T2V-1.3B…",
                                audio_duration_ms=duration_ms,
                                last_completed_stage=PipelineStageKey.WAN_PROMPT_PREPARATION,
                                stages=stages,
                            ),
                        )
                        self._ensure_not_interrupted(ack)

                        if not self._is_valid_video_clip(clip_path):
                            def _check_scene_interrupted(
                                _idx: int = idx,
                                _overall_pct: int = overall_pct,
                                _title: str = scene.scene_title,
                            ) -> None:
                                ack_poll = self._push_checkpoint(
                                    job_id,
                                    WorkerCheckpointRequest(
                                        worker_id=self.worker_id,
                                        status=JobLifecycleStatus.RUNNING,
                                        current_stage_index=10,
                                        progress_percent=_overall_pct,
                                        status_message=f"Stage 10/12: Rendering scene {_idx + 1}/{total_scenes} ({_title}) with Wan2.1 T2V-1.3B…",
                                        audio_duration_ms=duration_ms,
                                        last_completed_stage=PipelineStageKey.WAN_PROMPT_PREPARATION,
                                        stages=stages,
                                    ),
                                )
                                self._ensure_not_interrupted(ack_poll)

                            self._render_scene_with_wan21(
                                scene,
                                clip_path,
                                seed=42 + idx * 17,
                                check_interrupted=_check_scene_interrupted,
                                script_fallback=script_text,
                            )
                            _release_memory()

                        rendered.append((clip_path, scene.estimated_duration_ms))
                else:
                    print(
                        f"[cloud_worker] Dual-GPU parallel mode enabled: {parallel_workers} GPUs rendering "
                        f"{len(pending_indices)} pending scenes (out of {total_scenes}).",
                        flush=True,
                    )
                    gpu_pool: queue.Queue[int] = queue.Queue()
                    for g in range(parallel_workers):
                        gpu_pool.put(g)

                    ckpt_lock = threading.Lock()
                    done_count = total_scenes - len(pending_indices)
                    interrupted_reason: List[str] = []
                    abort_event = threading.Event()

                    def _push_parallel_progress(msg: str) -> None:
                        with ckpt_lock:
                            scene_pct_p = int((done_count / total_scenes) * 100)
                            overall_pct_p = 72 + int((done_count / total_scenes) * 20)
                            set_stage(10, StageExecutionStatus.IN_PROGRESS, scene_pct_p, msg)
                            ack_p = self._push_checkpoint(
                                job_id,
                                WorkerCheckpointRequest(
                                    worker_id=self.worker_id,
                                    status=JobLifecycleStatus.RUNNING,
                                    current_stage_index=10,
                                    progress_percent=overall_pct_p,
                                    status_message=msg,
                                    audio_duration_ms=duration_ms,
                                    last_completed_stage=PipelineStageKey.WAN_PROMPT_PREPARATION,
                                    stages=stages,
                                ),
                            )
                            self._ensure_not_interrupted(ack_p)

                    _push_parallel_progress(
                        f"Stage 10/12: Rendering {len(pending_indices)}/{total_scenes} scenes on {parallel_workers} GPUs with Wan2.1 T2V-1.3B…"
                    )

                    def _run_gpu_shard(gpu_idx: int, shard_indices: List[int]) -> None:
                        nonlocal done_count
                        if not shard_indices or abort_event.is_set():
                            return
                        try:
                            remaining = list(shard_indices)
                            if use_persistent_worker and runner_exists:
                                shard_items = [
                                    (i, prepared_scenes[i], job_dir / f"scene_{i:03d}.mp4")
                                    for i in shard_indices
                                ]

                                def _poll_shard() -> None:
                                    if abort_event.is_set():
                                        raise JobInterruptedByOrchestrator(interrupted_reason[0] if interrupted_reason else "ABORTED")
                                    _push_parallel_progress(
                                        f"Stage 10/12: Rendered {done_count}/{total_scenes} scenes (warm {parallel_workers} GPUs, Wan2.1 T2V-1.3B)…"
                                    )

                                def _on_shard_done(_done_idx: int) -> None:
                                    nonlocal done_count
                                    with ckpt_lock:
                                        done_count += 1
                                    _push_parallel_progress(
                                        f"Stage 10/12: Completed {done_count}/{total_scenes} scenes via warm Wan2.1 T2V-1.3B ({parallel_workers} GPUs)…"
                                    )

                                try:
                                    done_set = self._render_scene_batch_with_wan21(
                                        shard_items,
                                        gpu_index=gpu_idx,
                                        check_interrupted=_poll_shard,
                                        on_scene_done=_on_shard_done,
                                        script_fallback=script_text,
                                    )
                                    remaining = [i for i in shard_indices if i not in done_set]
                                except JobInterruptedByOrchestrator:
                                    raise
                                except Exception as batch_exc:
                                    print(
                                        f"[cloud_worker] GPU{gpu_idx} warm batch fallback to generate.py: {batch_exc}",
                                        flush=True,
                                    )
                                    remaining = [
                                        i for i in shard_indices
                                        if not self._is_valid_video_clip(job_dir / f"scene_{i:03d}.mp4")
                                    ]

                            for scene_idx in remaining:
                                if abort_event.is_set():
                                    return
                                scene = prepared_scenes[scene_idx]
                                clip_path = job_dir / f"scene_{scene_idx:03d}.mp4"
                                if self._is_valid_video_clip(clip_path):
                                    continue

                                def _poll_parallel() -> None:
                                    if abort_event.is_set():
                                        raise JobInterruptedByOrchestrator(interrupted_reason[0] if interrupted_reason else "ABORTED")
                                    _push_parallel_progress(
                                        f"Stage 10/12: Rendered {done_count}/{total_scenes} scenes (active: {parallel_workers} GPUs, Wan2.1 T2V-1.3B)…"
                                    )

                                self._render_scene_with_wan21(
                                    scene,
                                    clip_path,
                                    seed=42 + scene_idx * 17,
                                    check_interrupted=_poll_parallel,
                                    gpu_index=gpu_idx,
                                    script_fallback=script_text,
                                )
                                with ckpt_lock:
                                    done_count += 1
                                _push_parallel_progress(
                                    f"Stage 10/12: Completed {done_count}/{total_scenes} scenes via Wan2.1 T2V-1.3B ({parallel_workers} GPUs)…"
                                )
                        except JobInterruptedByOrchestrator as intr:
                            with ckpt_lock:
                                if not interrupted_reason:
                                    interrupted_reason.append(intr.reason)
                            abort_event.set()
                            self._terminate_active_process()
                            raise
                        except Exception:
                            abort_event.set()
                            self._terminate_active_process()
                            raise

                    shards: List[List[int]] = [[] for _ in range(parallel_workers)]
                    for pos, s_idx in enumerate(pending_indices):
                        shards[pos % parallel_workers].append(s_idx)

                    first_error: Optional[BaseException] = None
                    with ThreadPoolExecutor(max_workers=parallel_workers) as pool:
                        futures = [
                            pool.submit(_run_gpu_shard, g_idx, shards[g_idx])
                            for g_idx in range(parallel_workers)
                        ]
                        for fut in as_completed(futures):
                            try:
                                fut.result()
                            except BaseException as exc:
                                if first_error is None:
                                    first_error = exc
                    _release_memory()
                    if interrupted_reason:
                        raise JobInterruptedByOrchestrator(interrupted_reason[0])
                    if first_error is not None:
                        raise first_error

                    rendered = [
                        (job_dir / f"scene_{i:03d}.mp4", prepared_scenes[i].estimated_duration_ms)
                        for i in range(total_scenes)
                    ]

                set_stage(10, StageExecutionStatus.COMPLETED, 100, f"Rendered {len(rendered)} scenes via Wan2.1 T2V-1.3B.")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=11,
                        progress_percent=93,
                        status_message="Stage 10/12 complete. Assembling synchronized MP4 via FFmpeg…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=PipelineStageKey.WAN_SCENE_RENDERING,
                        stages=stages,
                    ),
                )
                self._ensure_not_interrupted(ack)

            # Stage 11: FFMPEG_VIDEO_ASSEMBLY
            current_stage_order = 11
            final_mp4 = job_dir / "final_output.mp4"
            if stage_done(11) and self._is_valid_video_clip(final_mp4):
                pass
            else:
                set_stage(11, StageExecutionStatus.IN_PROGRESS, 30, "Synchronizing & assembling final MP4 via FFmpeg…")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=11,
                        progress_percent=95,
                        status_message="Stage 11/12: Assembling synchronized MP4 via FFmpeg…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=PipelineStageKey.WAN_SCENE_RENDERING,
                        stages=stages,
                    ),
                )
                self._ensure_not_interrupted(ack)

                self._assemble_final_mp4(rendered, audio_file, final_mp4)
                set_stage(11, StageExecutionStatus.COMPLETED, 100, "Assembled synchronized MP4 via FFmpeg.")
                ack = self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.RUNNING,
                        current_stage_index=12,
                        progress_percent=97,
                        status_message="Stage 11/12 complete. Uploading final MP4 to cloud orchestrator…",
                        audio_duration_ms=duration_ms,
                        last_completed_stage=PipelineStageKey.FFMPEG_VIDEO_ASSEMBLY,
                        stages=stages,
                    ),
                )
                self._ensure_not_interrupted(ack)

            # Stage 12: Upload final MP4 to orchestrator
            current_stage_order = 12
            self._upload_final_mp4(job_id, final_mp4)
            shutil.rmtree(job_dir, ignore_errors=True)

        except JobInterruptedByOrchestrator as interrupted:
            print(f"[cloud_worker] Job {job_id} stopped cleanly: {interrupted.reason}")
            if interrupted.reason == JobLifecycleStatus.CANCELLED.value:
                shutil.rmtree(job_dir, ignore_errors=True)
        except Exception as exc:
            set_stage(current_stage_order, StageExecutionStatus.FAILED, 0, str(exc))
            try:
                self._push_checkpoint(
                    job_id,
                    WorkerCheckpointRequest(
                        worker_id=self.worker_id,
                        status=JobLifecycleStatus.FAILED,
                        current_stage_index=current_stage_order,
                        progress_percent=0,
                        status_message=f"Worker error at stage {current_stage_order}: {exc}",
                        error_message=str(exc),
                        last_completed_stage=last_done_key(),
                        stages=stages,
                    ),
                )
            except Exception as push_exc:
                print(f"[cloud_worker] failed to report error checkpoint for {job_id}: {push_exc}", file=sys.stderr)


def main() -> None:
    cfg = BackendSettings()
    orchestrator_url, worker_token, worker_id = resolve_worker_credentials()
    worker = CloudGpuWorker(
        orchestrator_url=orchestrator_url,
        worker_token=worker_token,
        worker_id=worker_id,
        cfg=cfg,
    )
    poll_interval = int(os.environ.get("S2V_WORKER_POLL_SEC", "25"))
    try:
        worker.run_forever(poll_interval_sec=poll_interval)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
