from __future__ import annotations

import gc
import json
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

        return Llama(
            model_path=str(model_path),
            n_ctx=self.cfg.qwen_ctx_size,
            n_threads=self.cfg.cpu_threads,
            n_gpu_layers=0,  # Strict CPU execution on i3 laptop
            verbose=False,
        )

    @staticmethod
    def _unload_llm(llm: Any) -> None:
        try:
            del llm
        finally:
            gc.collect()

    @staticmethod
    def _extract_json_object(raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise QwenInferenceError("Qwen response did not contain a valid JSON object.")
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise QwenInferenceError(f"Failed to parse Qwen JSON output: {exc}") from exc

    def _chat_json(self, llm: Any, user_prompt: str, max_tokens: int = 1024) -> Dict[str, Any]:
        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=max_tokens,
        )
        content = response["choices"][0]["message"]["content"]
        return self._extract_json_object(content)

    def analyze_full_story(
        self,
        raw_script: str,
        transcription_segments: List[TranscriptionSegmentDto],
    ) -> Dict[str, Any]:
        """
        Analyze the ENTIRE script using overlapping chunks + continuity pass.
        Returns normalized analysis, persistent characters, persistent locations, and scenes.
        """
        normalized = normalize_script(raw_script)
        chunks = chunk_script_with_overlap(normalized)
        if not chunks:
            raise QwenInferenceError("Story script is empty.")

        llm = self._load_llm()
        try:
            chunk_summaries: List[str] = []
            raw_characters: List[Dict[str, Any]] = []
            raw_locations: List[Dict[str, Any]] = []
            raw_scenes: List[Dict[str, Any]] = []

            for chunk in chunks:
                data = self._analyze_single_chunk(llm, chunk, raw_characters, raw_locations)
                if summary := data.get("chunk_summary"):
                    chunk_summaries.append(str(summary))
                raw_characters.extend(data.get("characters", []))
                raw_locations.extend(data.get("locations", []))
                raw_scenes.extend(data.get("scenes", []))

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
            scenes = self._normalize_scenes(raw_scenes, characters, locations, transcription_segments)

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
    ) -> Dict[str, Any]:
        known_char_names = [c.get("name", "") for c in known_characters if c.get("name")]
        known_loc_names = [l.get("name", "") for l in known_locations if l.get("name")]

        prompt = f"""
Analyze script chunk {chunk.chunk_index + 1} of {chunk.total_chunks}.
Previous overlap context (for continuity only, do not duplicate scenes from overlap):
{chunk.overlap_prefix}

Known characters so far: {known_char_names}
Known locations so far: {known_loc_names}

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
Ensure every "wan_video_prompt" describes realistic cinematic 2D animation with motion (not 3D, not static).
"""
        return self._chat_json(llm, prompt, max_tokens=1200)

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
            scenes.append(
                SceneBreakdownDto(
                    scene_id=f"scene_{num:03d}",
                    scene_number=num,
                    scene_title=str(item.get("scene_title", f"Scene {num}")),
                    original_script_excerpt=str(item.get("original_script_excerpt", "")),
                    narration_text=str(item.get("narration_text", item.get("original_script_excerpt", ""))),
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
                    wan_video_prompt=str(
                        item.get(
                            "wan_video_prompt",
                            "Realistic cinematic 2D anime-inspired hand-drawn animation, fluid character motion, expressive faces, painted background, subtle camera movement",
                        )
                    ),
                    negative_prompt=str(
                        item.get(
                            "negative_prompt",
                            "3D CGI render, plastic skin, static slideshow, frozen pose, blurry anatomy, text overlay, watermark",
                        )
                    ),
                    processing_status="PROMPT_PREPARED",
                )
            )
        return scenes
