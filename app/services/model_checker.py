from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
from pathlib import Path
from typing import Tuple

from app.config import BackendSettings
from app.models.schemas import (
    ModelAvailabilityReport,
    ModelComponentStatus,
    SystemResourceReport,
)


def _get_ram_mb() -> Tuple[int, int]:
    """Inspect real host memory without crashing on Windows or Linux."""
    try:
        import psutil  # type: ignore

        mem = psutil.virtual_memory()
        return int(mem.total // (1024 * 1024)), int(mem.available // (1024 * 1024))
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return int(stat.ullTotalPhys // (1024 * 1024)), int(stat.ullAvailPhys // (1024 * 1024))
        except Exception:
            return 0, 0

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        total_kb = 0
        avail_kb = 0
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        return total_kb // 1024, avail_kb // 1024
    return 0, 0


def _resolve_binary(binary_spec: str) -> str | None:
    if not binary_spec.strip():
        return None
    candidate = Path(binary_spec)
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(binary_spec)
    return found


def _check_file(path_spec: str) -> Tuple[bool, str | None, str]:
    if not path_spec.strip():
        return False, None, "Path not configured."
    candidate = Path(path_spec).expanduser()
    if not candidate.exists() or not candidate.is_file():
        return False, str(candidate), "Configured model file does not exist on disk."
    size_bytes = candidate.stat().st_size
    if size_bytes <= 0:
        return False, str(candidate), "Configured model file is empty (0 bytes)."
    size_mb = size_bytes / (1024 * 1024)
    return True, str(candidate.resolve()), f"Verified on disk ({size_mb:.1f} MB)."


def inspect_models_and_resources(
    cfg: BackendSettings,
    cloud_worker_available: bool = False,
    wan21_worker_ready: bool = False,
    worker_gpu_summary: str | None = None,
) -> ModelAvailabilityReport:
    ffmpeg_found = _resolve_binary(cfg.ffmpeg_bin)
    ffprobe_found = _resolve_binary(cfg.ffprobe_bin)
    ffmpeg_ok = bool(ffmpeg_found and ffprobe_found)
    ffmpeg_status = ModelComponentStatus(
        name="FFmpeg + FFprobe",
        installed=ffmpeg_ok,
        configured_path=ffmpeg_found or cfg.ffmpeg_bin,
        detail=(
            f"Found FFmpeg at {ffmpeg_found} and FFprobe at {ffprobe_found}."
            if ffmpeg_ok
            else "FFmpeg or FFprobe binary not found in worker environment."
        ),
        setup_instruction="Ensure ffmpeg and ffprobe are installed in the remote worker container (apt-get install -y ffmpeg).",
    )

    whisper_bin_found = _resolve_binary(cfg.whisper_bin)
    whisper_bin_status = ModelComponentStatus(
        name="Whisper.cpp CLI",
        installed=bool(whisper_bin_found),
        configured_path=whisper_bin_found or (cfg.whisper_bin or None),
        detail=(
            f"Verified Whisper.cpp binary at {whisper_bin_found}."
            if whisper_bin_found
            else "Whisper.cpp runs on the remote free-compute worker (not on the orchestrator or Windows laptop)."
        ),
        setup_instruction="Build whisper.cpp on the free-compute worker image and set S2V_WHISPER_BIN.",
    )

    w_model_ok, w_model_path, w_model_detail = _check_file(cfg.whisper_model_path)
    whisper_model_status = ModelComponentStatus(
        name="Whisper Quantized Model (GGML)",
        installed=w_model_ok,
        configured_path=w_model_path,
        detail=w_model_detail,
        setup_instruction="Fetch ggml-small-q5_1.bin from Hugging Face ggerganov/whisper.cpp inside the free-compute worker.",
    )

    llama_cpp_installed = importlib.util.find_spec("llama_cpp") is not None
    qwen_runtime_status = ModelComponentStatus(
        name="Qwen Runtime (llama-cpp-python)",
        installed=llama_cpp_installed,
        configured_path=None,
        detail=(
            "llama-cpp-python package is importable."
            if llama_cpp_installed
            else "Qwen2.5-1.5B-Instruct executes on the remote free-compute worker."
        ),
        setup_instruction="Install llama-cpp-python==0.3.6 in the remote free-compute worker environment.",
    )

    q_model_ok, q_model_path, q_model_detail = _check_file(cfg.qwen_model_path)
    qwen_model_status = ModelComponentStatus(
        name="Qwen2.5-1.5B-Instruct (Quantized GGUF)",
        installed=q_model_ok,
        configured_path=q_model_path,
        detail=q_model_detail,
        setup_instruction="Fetch qwen2.5-1.5b-instruct-q4_k_m.gguf from Qwen/Qwen2.5-1.5B-Instruct-GGUF inside the worker.",
    )

    total_ram_mb, avail_ram_mb = _get_ram_mb()
    warning = None
    if avail_ram_mb and avail_ram_mb < cfg.min_free_ram_mb:
        warning = (
            f"Orchestrator available RAM ({avail_ram_mb} MB) is low; keep heavy inference strictly on the free-compute GPU worker."
        )

    resources = SystemResourceReport(
        cpu_count=os.cpu_count() or 2,
        configured_threads=cfg.cpu_threads,
        total_ram_mb=total_ram_mb,
        available_ram_mb=avail_ram_mb,
        sequential_execution_required=True,
        resource_warning=warning,
    )

    ready = cloud_worker_available and wan21_worker_ready

    return ModelAvailabilityReport(
        ready_for_full_pipeline=ready,
        ffmpeg=ffmpeg_status,
        whisper_binary=whisper_bin_status,
        whisper_model=whisper_model_status,
        qwen_runtime=qwen_runtime_status,
        qwen_model=qwen_model_status,
        resources=resources,
        cloud_worker_available=cloud_worker_available,
        wan21_worker_ready=wan21_worker_ready,
        worker_gpu_summary=worker_gpu_summary,
    )
