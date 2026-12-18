from __future__ import annotations

import json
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
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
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
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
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

        # -l auto enables Hindi, English, and mixed Hinglish detection as supported by the Whisper model.
        cmd = [
            str(whisper_bin),
            "-m",
            str(model_path),
            "-f",
            str(wav_path),
            "-t",
            str(self.cfg.cpu_threads),
            "-l",
            language,
            "-oj",
            "-of",
            str(output_prefix),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, check=False)
        except subprocess.TimeoutExpired as exc:
            raise AudioProcessingError("Whisper.cpp transcription timed out.") from exc
        except OSError as exc:
            raise AudioProcessingError(f"Failed to launch Whisper.cpp: {exc}") from exc

        if proc.returncode != 0:
            raise AudioProcessingError(
                f"Whisper.cpp failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )

        json_path = Path(f"{output_prefix}.json")
        if not json_path.is_file():
            raise AudioProcessingError(
                "Whisper.cpp completed without producing expected JSON timestamp output."
            )
        return self.parse_whisper_json(json_path)

    @staticmethod
    def parse_whisper_json(json_path: Path) -> List[TranscriptionSegmentDto]:
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AudioProcessingError(f"Invalid Whisper JSON output: {exc}") from exc

        raw_segments = payload.get("transcription", [])
        detected_lang = payload.get("result", {}).get("language")
        segments: List[TranscriptionSegmentDto] = []

        for idx, item in enumerate(raw_segments):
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
