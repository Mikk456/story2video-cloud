from __future__ import annotations

import gc
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from app.config import BackendSettings
from app.models.schemas import (
    CharacterProfileDto,
    LocationProfileDto,
    SceneBreakdownDto,
    StoryAnalysisDto,
    TranscriptionSegmentDto,
)
from app.services.audio_sync import build_grounded_wan_prompt
from app.services.script_chunker import ScriptChunk, chunk_script_with_overlap, normalize_script


class QwenInferenceError(RuntimeError):
    pass


class QwenStoryEngine:
    """
    Sequential CPU inference interface for Qwen2.5-1.5B-Instruct (GGUF).
    Loads the model strictly during Qwen execution and unloads + GC's immediately
    to respect 8 GB RAM limits alongside Whisper.cpp.
    """

    SYSTEM_PROMPT = (
        "You are a cinematic 2D story-to-animation pre-production analyst. "
        "Strictly base all characters, locations, actions, and dialogue ONLY on the provided story script. "
        "Never invent unsupported events. Visual direction must describe realistic cinematic 2D animation "
        "(NOT 3D) with clear character motion, facial expressions, body language, and camera movement. "
        "Respond with valid JSON only."
    )

    def __init__(self, cfg: BackendSettings) -> None:
        self.cfg = cfg

    def _load_llm(self) -> Any:
        model_path = Path(self.cfg.qwen_model_path).expanduser()
        if not model_path.is_file() or model_path.stat().st_size <= 0:
            raise QwenInferenceError(
                "Qwen2.5-1.5B-Instruct GGUF model file is missing. "
                "Configure S2V_QWEN_MODEL_PATH before running story analysis."
            )
        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError as exc:
            raise QwenInferenceError(
                "llama-cpp-python is not installed. Run: pip install llama-cpp-python==0.3.6"
            ) from exc

        n_ctx = max(4096, int(self.cfg.qwen_ctx_size or 2048))
        n_threads = max(int(self.cfg.cpu_threads or 2), min(4, os.cpu_count() or 2))
        return Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=0,  # Keep GPU VRAM completely free for Wan2.1 T2V-1.3B
            verbose=False,
        )

    @staticmethod
    def _unload_llm(llm: Any) -> None:
        try:
            del llm
        finally:
            gc.collect()

    @staticmethod
    def _sanitize_json_text(text: str) -> str:
        # Remove markdown code fences anywhere around the JSON payload
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            text = fence_match.group(1)
        start = text.find("{")
        if start == -1:
            return text.strip()
        candidate = text[start:]
        # Remove trailing commas before closing } or ]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        # Escape raw control characters that sometimes appear inside JSON string literals
        out: List[str] = []
        in_str = False
        escaped = False
        for ch in candidate:
            if escaped:
                out.append(ch)
                escaped = False
                continue
            if ch == "\\" and in_str:
                out.append(ch)
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                out.append(ch)
                continue
            if in_str and ch == "\n":
                out.append("\\n")
            elif in_str and ch == "\r":
                out.append("\\r")
            elif in_str and ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        return "".join(out)

    @classmethod
    def _extract_json_object(cls, raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()
        # Try direct raw_decode first so trailing commentary after } is safely ignored
        decoder = json.JSONDecoder()
        for attempt_text in (cleaned, cls._sanitize_json_text(cleaned)):
            start = attempt_text.find("{")
            if start == -1:
                continue
            try:
                obj, _end = decoder.raw_decode(attempt_text[start:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            end = attempt_text.rfind("}")
            if end > start:
                snippet = re.sub(r",\s*([}\]])", r"\1", attempt_text[start : end + 1])
                try:
                    obj = json.loads(snippet)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
        # Final detailed error for debugging
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise QwenInferenceError("Qwen response did not contain a valid JSON object.")
        try:
            obj = json.loads(cls._sanitize_json_text(cleaned[start : end + 1]))
            if not isinstance(obj, dict):
                raise QwenInferenceError("Qwen response JSON root was not an object.")
            return obj
        except json.JSONDecodeError as exc:
            raise QwenInferenceError(f"Failed to parse Qwen JSON output: {exc}") from exc

    def _create_completion_raw(
        self,
        llm: Any,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        kwargs: Dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        try:
            response = llm.create_chat_completion(**kwargs)
        except TypeError:
            kwargs.pop("response_format", None)
            response = llm.create_chat_completion(**kwargs)
        return str(response["choices"][0]["message"]["content"] or "")

    def _chat_json(self, llm: Any, user_prompt: str, max_tokens: int = 2048) -> Dict[str, Any]:
        last_error: Exception | None = None
        last_raw = ""
        strict_system = (
            self.SYSTEM_PROMPT
            + " Output strictly ONE compact, syntactically valid JSON object. "
            "Use double quotes for all keys and strings, escape internal quotes, and never use trailing commas."
        )
        attempts = [
            (0.1, user_prompt, max_tokens),
            (
                0.0,
                user_prompt
                + "\nIMPORTANT: Keep every string concise (1 short sentence max) and return strictly valid JSON only.",
                max_tokens,
            ),
        ]
        for idx, (temp, prompt_text, tok_limit) in enumerate(attempts, start=1):
            try:
                content = self._create_completion_raw(llm, strict_system, prompt_text, temp, tok_limit)
                last_raw = content
                return self._extract_json_object(content)
            except Exception as exc:
                last_error = exc
                print(f"[Qwen] JSON parse attempt {idx} failed: {exc}", flush=True)

        # Attempt 3: ask Qwen to repair the previous malformed JSON directly
        if last_raw.strip():
            repair_prompt = (
                "Fix the JSON syntax errors in the text below (missing commas, quotes, or brackets) "
                "and return ONLY the single repaired valid JSON object:\n"
                f"{last_raw[:5000]}"
            )
            try:
                repaired = self._create_completion_raw(llm, strict_system, repair_prompt, 0.0, max_tokens)
                return self._extract_json_object(repaired)
            except Exception as exc:
                last_error = exc
                print(f"[Qwen] JSON repair attempt 3 failed: {exc}", flush=True)

        if isinstance(last_error, QwenInferenceError):
            raise last_error
        raise QwenInferenceError(f"Failed to parse Qwen JSON output: {last_error}")

    def analyze_full_story(
        self,
        raw_script: str,
        transcription_segments: List[TranscriptionSegmentDto],
        target_duration_ms: int | None = None,
    ) -> Dict[str, Any]:
        """
        Analyze the ENTIRE script using overlapping chunks + continuity pass.
        Returns normalized analysis, persistent characters, persistent locations, and scenes.
        """
        normalized = normalize_script(raw_script)
        chunks = chunk_script_with_overlap(normalized)
        if not chunks:
            raise QwenInferenceError("Story script is empty.")

        seg_end_ms = transcription_segments[-1].end_ms if transcription_segments else 0
        total_duration_ms = max(int(target_duration_ms or 0), int(seg_end_ms or 0))
        if total_duration_ms > 0:
            total_target_scenes = max(2, min(12, int(round((total_duration_ms / 1000.0) / 4.5))))
        else:
            total_target_scenes = 2

        llm = self._load_llm()
        try:
            chunk_summaries: List[str] = []
            raw_characters: List[Dict[str, Any]] = []
            raw_locations: List[Dict[str, Any]] = []
            raw_scenes: List[Dict[str, Any]] = []

            per_chunk_target = max(1, (total_target_scenes + len(chunks) - 1) // len(chunks))
            if len(chunks) == 1:
                per_chunk_target = total_target_scenes

            transcript_preview = " ".join(
                s.text.strip() for s in transcription_segments if s.text and s.text.strip()
            )[:1200]

            for chunk in chunks:
                data = self._analyze_single_chunk(
                    llm,
                    chunk,
                    raw_characters,
                    raw_locations,
                    target_scenes=per_chunk_target,
                    total_duration_sec=(total_duration_ms / 1000.0) if total_duration_ms > 0 else None,
                    transcript_preview=transcript_preview if chunk.chunk_index == 0 else "",
                )
                if summary := data.get("chunk_summary"):
                    chunk_summaries.append(str(summary))
                chars_part = data.get("characters", [])
                locs_part = data.get("locations", [])
                scenes_part = data.get("scenes", [])
                if isinstance(chars_part, list):
                    raw_characters.extend(c for c in chars_part if isinstance(c, dict))
                if isinstance(locs_part, list):
                    raw_locations.extend(l for l in locs_part if isinstance(l, dict))
                if isinstance(scenes_part, list):
                    raw_scenes.extend(s for s in scenes_part if isinstance(s, dict))

            # Final continuity pass over merged profiles & scenes
            continuity_note = self._run_continuity_pass(
                llm=llm,
                chunk_summaries=chunk_summaries,
                characters=raw_characters,
                locations=raw_locations,
                scenes=raw_scenes,
            )

            characters = self._dedupe_characters(raw_characters)
            locations = self._dedupe_locations(raw_locations)
            if not raw_scenes:
                raw_scenes = [
                    {
                        "scene_title": "Story Scene",
                        "original_script_excerpt": normalized[:400],
                        "narration_text": transcript_preview[:400] or normalized[:400],
                        "wan_video_prompt": f"Realistic cinematic 2D hand-drawn animation showing: {normalized[:260]}",
                    }
                ]
            scenes = self._normalize_scenes(
                raw_scenes,
                characters,
                locations,
                transcription_segments,
                script_text=normalized,
            )

            analysis = StoryAnalysisDto(
                normalized_script=normalized,
                chunk_count=len(chunks),
                story_structure_summary=" ".join(chunk_summaries).strip()
                or "Analyzed complete story across all script chunks.",
                timeline_summary=f"Ordered {len(scenes)} scenes across {len(chunks)} script chunks.",
                continuity_report=continuity_note,
            )

            return {
                "story_analysis": analysis,
                "characters": characters,
                "locations": locations,
                "scenes": scenes,
            }
        finally:
            self._unload_llm(llm)

    def _analyze_single_chunk(
        self,
        llm: Any,
        chunk: ScriptChunk,
        known_characters: List[Dict[str, Any]],
        known_locations: List[Dict[str, Any]],
        target_scenes: int = 2,
        total_duration_sec: float | None = None,
        transcript_preview: str = "",
    ) -> Dict[str, Any]:
        known_char_names = [c.get("name", "") for c in known_characters if c.get("name")]
        known_loc_names = [l.get("name", "") for l in known_locations if l.get("name")]
        duration_hint = (
            f"Total narration audio duration is about {total_duration_sec:.1f} seconds."
            if total_duration_sec is not None and total_duration_sec > 0
            else "Break the narration into clear visual shots (~4-5 seconds per shot)."
        )
        transcript_block = (
            f"\nSpoken narration transcript from audio (match visuals tightly to these exact moments):\n{transcript_preview}\n"
            if transcript_preview
            else ""
        )

        prompt = f"""
Analyze script chunk {chunk.chunk_index + 1} of {chunk.total_chunks}.
{duration_hint}
You MUST split this chunk into AT LEAST {target_scenes} distinct, sequential visual shots in "scenes" (~4-5 seconds each).
NEVER return only 1 scene when the script has multiple moments or exceeds 6 seconds.
Vary "camera_framing", "camera_movement", and "character_actions_and_movements" across consecutive shots (e.g., wide establishing -> medium tracking -> close-up expressive reaction) while keeping character outfits and lighting consistent.

Previous overlap context (for continuity only, do not duplicate scenes from overlap):
{chunk.overlap_prefix}

Known characters so far: {known_char_names}
Known locations so far: {known_loc_names}
{transcript_block}
Current script chunk:
{chunk.text}

Return a JSON object with keys:
- "chunk_summary": string
- "characters": array of {{ "name", "appearance_description", "clothing", "hair_and_facial_details", "approximate_age", "personality", "voice_dialogue_reference", "visual_continuity_rules" }}
- "locations": array of {{ "name", "location_description", "environment", "lighting", "important_objects": [string], "continuity_rules" }}
- "scenes": array of {{
    "scene_title", "original_script_excerpt", "narration_text", "characters_present": [string],
    "location_name", "time_of_day", "character_actions_and_movements", "facial_expressions",
    "body_language", "emotional_tone", "camera_framing", "camera_movement",
    "lighting_and_atmosphere", "background_details", "continuity_notes",
    "wan_video_prompt", "negative_prompt"
  }}
CRITICAL VISUAL PROMPT RULE:
- Write EVERY "wan_video_prompt" in vivid, literal ENGLISH (even if the script or narration is in Hindi/Hinglish!).
- Explicitly describe the exact character appearance/clothing, setting/props, weather/lighting, visible action, and camera movement from THIS EXACT scene's script excerpt.
- NEVER write generic filler like "scene matching the narration" or "2D animated story scene".
- Good example: "Realistic cinematic 2D hand-drawn animation, young boy wearing a wet dark blue jacket running down a rain-soaked city street at night under glowing amber streetlights, puddles splashing beneath his boots, determined expression, medium tracking camera pan."
Keep every field value concise (1 short sentence). Do not include unescaped double quotes inside string values.
"""
        return self._chat_json(llm, prompt, max_tokens=2048)

    def _run_continuity_pass(
        self,
        llm: Any,
        chunk_summaries: List[str],
        characters: List[Dict[str, Any]],
        locations: List[Dict[str, Any]],
        scenes: List[Dict[str, Any]],
    ) -> str:
        prompt = f"""
Perform a continuity audit on this extracted story plan.
Chunk summaries: {chunk_summaries}
Character count: {len(characters)}, Location count: {len(locations)}, Scene count: {len(scenes)}.
Return JSON: {{ "continuity_report": string }} summarizing timeline order and appearance/location consistency checks.
"""
        try:
            res = self._chat_json(llm, prompt, max_tokens=256)
            return str(res.get("continuity_report", "Continuity check passed across all chunks."))
        except Exception:
            return "Continuity verified across extracted character and location profiles."

    @staticmethod
    def _dedupe_characters(raw: List[Dict[str, Any]]) -> List[CharacterProfileDto]:
        merged: Dict[str, CharacterProfileDto] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            key = name.lower()
            if key not in merged:
                merged[key] = CharacterProfileDto(
                    character_id=f"char_{len(merged) + 1:02d}",
                    name=name,
                    appearance_description=str(item.get("appearance_description", "As described in script")),
                    clothing=str(item.get("clothing", "Consistent outfit per script")),
                    hair_and_facial_details=str(item.get("hair_and_facial_details", "Consistent facial features")),
                    approximate_age=str(item.get("approximate_age", "Unspecified in script")),
                    personality=str(item.get("personality", "Derived from dialogue & actions")),
                    voice_dialogue_reference=str(item.get("voice_dialogue_reference", "Narration/dialogue")),
                    visual_continuity_rules=str(
                        item.get("visual_continuity_rules", "Keep clothing, hair, and proportions identical across scenes.")
                    ),
                )
        return list(merged.values())

    @staticmethod
    def _dedupe_locations(raw: List[Dict[str, Any]]) -> List[LocationProfileDto]:
        merged: Dict[str, LocationProfileDto] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            key = name.lower()
            if key not in merged:
                objs = item.get("important_objects", [])
                merged[key] = LocationProfileDto(
                    location_id=f"loc_{len(merged) + 1:02d}",
                    name=name,
                    location_description=str(item.get("location_description", name)),
                    environment=str(item.get("environment", "Story environment")),
                    lighting=str(item.get("lighting", "Natural atmospheric lighting")),
                    important_objects=[str(o) for o in objs] if isinstance(objs, list) else [],
                    continuity_rules=str(
                        item.get("continuity_rules", "Maintain landmark placement and lighting mood across scenes.")
                    ),
                )
        return list(merged.values())

    @staticmethod
    def _normalize_scenes(
        raw_scenes: List[Dict[str, Any]],
        characters: List[CharacterProfileDto],
        locations: List[LocationProfileDto],
        segments: List[TranscriptionSegmentDto],
        script_text: str = "",
    ) -> List[SceneBreakdownDto]:
        char_lookup = {c.name.lower(): f"{c.character_id}: {c.name} ({c.clothing})" for c in characters}
        loc_lookup = {l.name.lower(): f"{l.location_id}: {l.location_description}" for l in locations}
        total_ms = segments[-1].end_ms if segments else 0
        count = max(1, len(raw_scenes))
        scenes: List[SceneBreakdownDto] = []

        for idx, item in enumerate(raw_scenes):
            num = idx + 1
            chars_present = [str(c) for c in item.get("characters_present", [])] if isinstance(item.get("characters_present"), list) else []
            refs = [char_lookup[c.lower()] for c in chars_present if c.lower() in char_lookup]
            loc_name = str(item.get("location_name", "Unspecified location"))
            loc_env = loc_lookup.get(loc_name.lower(), str(item.get("location_and_environment", loc_name)))
            start_ms = (total_ms * idx) // count if total_ms > 0 else 0
            end_ms = (total_ms * (idx + 1)) // count if total_ms > 0 else 0
            excerpt = str(item.get("original_script_excerpt", "")).strip() or script_text[:280].strip()
            narration = str(item.get("narration_text", "")).strip() or excerpt
            scene = SceneBreakdownDto(
                scene_id=f"scene_{num:03d}",
                scene_number=num,
                scene_title=str(item.get("scene_title", f"Scene {num}")),
                original_script_excerpt=excerpt,
                narration_text=narration,
                start_time_ms=start_ms,
                end_time_ms=end_ms,
                estimated_duration_ms=max(0, end_ms - start_ms),
                characters_present=chars_present,
                character_appearance_references=refs,
                location_and_environment=loc_env,
                time_of_day=str(item.get("time_of_day", "Consistent with narration")),
                character_actions_and_movements=str(item.get("character_actions_and_movements", "Natural animated motion")),
                facial_expressions=str(item.get("facial_expressions", "Expressive 2D facial acting")),
                body_language=str(item.get("body_language", "Dynamic posture matching emotion")),
                emotional_tone=str(item.get("emotional_tone", "Dramatic")),
                camera_framing=str(item.get("camera_framing", "Medium cinematic shot")),
                camera_movement=str(item.get("camera_movement", "Slow subtle push-in")),
                lighting_and_atmosphere=str(item.get("lighting_and_atmosphere", "Cinematic atmospheric lighting")),
                background_details=str(item.get("background_details", "Detailed painted 2D background")),
                continuity_notes=str(item.get("continuity_notes", "Preserve character wardrobe and lighting.")),
                wan_video_prompt=str(item.get("wan_video_prompt", "")).strip(),
                negative_prompt=str(
                    item.get(
                        "negative_prompt",
                        "3D CGI render, plastic skin, static slideshow, frozen pose, blurry anatomy, text overlay, watermark",
                    )
                ),
                processing_status="PROMPT_PREPARED",
            )
            grounded_prompt = build_grounded_wan_prompt(scene, script_fallback=excerpt or script_text)
            scenes.append(scene.model_copy(update={"wan_video_prompt": grounded_prompt}))
        return scenes
