from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from app.config import BackendSettings
from app.models.schemas import TranscriptionSegmentDto


class AudioProcessingError(RuntimeError):
    pass


class AudioProcessor:
    """FFmpeg audio preparation + Whisper.cpp sequential CPU transcription."""

    SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac"}

    def __init__(self, cfg: BackendSettings) -> None:
        self.cfg = cfg

    def validate_audio_extension(self, filename: str) -> None:
        ext = Path(filename).suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise AudioProcessingError(
                f"Unsupported audio format '{ext}'. Supported formats: MP3, WAV, M4A, AAC."
            )

    def probe_duration_ms(self, audio_path: Path) -> Optional[int]:
        ffprobe = shutil.which(self.cfg.ffprobe_bin) or self.cfg.ffprobe_bin
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
        except FileNotFoundError as exc:
            raise AudioProcessingError("FFprobe binary not found. Install FFmpeg to inspect audio.") from exc
        except subprocess.TimeoutExpired as exc:
            raise AudioProcessingError("FFprobe timed out while inspecting narration audio.") from exc

        if proc.returncode != 0:
            raise AudioProcessingError(f"FFprobe failed: {proc.stderr.strip() or 'Unknown error'}")

        raw = proc.stdout.strip()
        try:
            seconds = float(raw)
            if seconds <= 0:
                return None
            return int(round(seconds * 1000))
        except ValueError:
            return None

    def prepare_wav_for_whisper(self, original_audio_path: Path, output_wav_path: Path) -> Path:
        """Convert imported narration audio to 16 kHz mono PCM WAV without modifying the original file."""
        ffmpeg = shutil.which(self.cfg.ffmpeg_bin) or self.cfg.ffmpeg_bin
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(original_audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_wav_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
                check=False,
            )
        except FileNotFoundError as exc:
            raise AudioProcessingError("FFmpeg binary not found. Install FFmpeg first.") from exc
        except subprocess.TimeoutExpired as exc:
            raise AudioProcessingError("FFmpeg timed out while preparing narration audio.") from exc

        if proc.returncode != 0 or not output_wav_path.exists():
            raise AudioProcessingError(
                f"FFmpeg audio preparation failed: {proc.stderr.strip() or 'Unknown FFmpeg error'}"
            )
        return output_wav_path

    def transcribe_with_whisper_cpp(
        self,
        wav_path: Path,
        output_prefix: Path,
        language: str = "auto",
    ) -> List[TranscriptionSegmentDto]:
        whisper_bin = shutil.which(self.cfg.whisper_bin) or self.cfg.whisper_bin
        model_path = Path(self.cfg.whisper_model_path).expanduser()

        if not whisper_bin or not Path(whisper_bin).exists() and shutil.which(whisper_bin) is None:
            raise AudioProcessingError(
                "Whisper.cpp binary is missing. Configure S2V_WHISPER_BIN before running transcription."
            )
        if not model_path.is_file() or model_path.stat().st_size <= 0:
            raise AudioProcessingError(
                "Whisper GGML model file is missing. Configure S2V_WHISPER_MODEL_PATH (e.g., ggml-small-q5_1.bin)."
            )

        effective_lang = (language or "auto").strip().lower()
        threads = max(int(self.cfg.cpu_threads or 2), min(4, os.cpu_count() or 2))
        output_prefix.parent.mkdir(parents=True, exist_ok=True)

        # Output BOTH -oj (JSON) and -osrt (SRT fallback for Hindi/Devanagari UTF-8 safety).
        cmd = [
            str(whisper_bin),
            "-m",
            str(model_path),
            "-f",
            str(wav_path),
            "-t",
            str(threads),
            "-l",
            effective_lang,
            "-oj",
            "-osrt",
            "-of",
            str(output_prefix),
        ]
        print(f"[Whisper] Running lang={effective_lang} threads={threads} wav={wav_path.name}", flush=True)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3600,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioProcessingError("Whisper.cpp transcription timed out.") from exc
        except OSError as exc:
            raise AudioProcessingError(f"Failed to launch Whisper.cpp: {exc}") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-600:]
            print(f"[Whisper] Failed (exit {proc.returncode}): {detail}", flush=True)
            raise AudioProcessingError(f"Whisper.cpp failed (exit {proc.returncode}): {detail}")

        json_path = Path(f"{output_prefix}.json")
        srt_path = Path(f"{output_prefix}.srt")

        segments: List[TranscriptionSegmentDto] = []
        json_err: Optional[Exception] = None
        if json_path.is_file() and json_path.stat().st_size > 0:
            try:
                segments = self.parse_whisper_json(json_path)
            except Exception as exc:
                json_err = exc
                print(f"[Whisper] JSON parse warning (will try SRT fallback): {exc}", flush=True)

        if not segments and srt_path.is_file() and srt_path.stat().st_size > 0:
            segments = self.parse_whisper_srt(srt_path, default_language=effective_lang if effective_lang != "auto" else None)
            if segments:
                print(f"[Whisper] Recovered {len(segments)} segments from SRT fallback.", flush=True)

        if not segments and json_err is not None:
            raise AudioProcessingError(f"Invalid Whisper JSON output: {json_err}")
        if not json_path.is_file() and not srt_path.is_file():
            raise AudioProcessingError(
                "Whisper.cpp completed without producing expected JSON/SRT timestamp output."
            )

        print(f"[Whisper] Transcribed {len(segments)} segments (lang={effective_lang}).", flush=True)
        return segments

    @staticmethod
    def parse_whisper_json(json_path: Path) -> List[TranscriptionSegmentDto]:
        try:
            raw_text = json_path.read_text(encoding="utf-8", errors="replace")
            payload = json.loads(raw_text, strict=False)
        except Exception as exc:
            raise AudioProcessingError(f"Invalid Whisper JSON output: {exc}") from exc

        raw_segments = payload.get("transcription", [])
        detected_lang = payload.get("result", {}).get("language")
        segments: List[TranscriptionSegmentDto] = []

        for item in raw_segments:
            offsets = item.get("offsets", {})
            start_ms = int(offsets.get("from", 0))
            end_ms = int(offsets.get("to", start_ms))
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            if end_ms < start_ms:
                end_ms = start_ms
            segments.append(
                TranscriptionSegmentDto(
                    segment_index=len(segments),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    language=detected_lang,
                )
            )
        return segments

    @staticmethod
    def _parse_srt_time_ms(stamp: str) -> int:
        match = re.match(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})", stamp.strip())
        if not match:
            return 0
        h, m, s, ms = (int(g) for g in match.groups())
        return ((h * 3600 + m * 60 + s) * 1000) + ms

    @classmethod
    def parse_whisper_srt(
        cls,
        srt_path: Path,
        default_language: Optional[str] = None,
    ) -> List[TranscriptionSegmentDto]:
        raw_text = srt_path.read_text(encoding="utf-8", errors="replace")
        blocks = re.split(r"\r?\n\r?\n+", raw_text.strip())
        segments: List[TranscriptionSegmentDto] = []
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            time_line_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), -1)
            if time_line_idx == -1 or time_line_idx + 1 >= len(lines):
                continue
            start_str, end_str = lines[time_line_idx].split("-->", 1)
            start_ms = cls._parse_srt_time_ms(start_str)
            end_ms = max(start_ms, cls._parse_srt_time_ms(end_str))
            text = " ".join(lines[time_line_idx + 1 :]).strip()
            if not text:
                continue
            segments.append(
                TranscriptionSegmentDto(
                    segment_index=len(segments),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    language=default_language,
                )
            )
        return segments

