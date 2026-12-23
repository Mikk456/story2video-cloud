from __future__ import annotations

import math
import re
from typing import List

from app.models.schemas import SceneBreakdownDto, TranscriptionSegmentDto


_SHOT_VARIATIONS: list[tuple[str, str, str]] = [
    (
        "Wide establishing cinematic shot",
        "Slow forward dolly push-in",
        "Opening establishing framing revealing the full environment and atmosphere as motion begins.",
    ),
    (
        "Medium tracking shot",
        "Smooth lateral tracking pan following the subject",
        "Dynamic mid-shot continuation advancing the action, body movement, and narrative energy.",
    ),
    (
        "Close-up expressive shot",
        "Subtle gentle push-in focusing on emotion and detail",
        "Intimate close-up highlighting facial expression, micro-movements, and emotional reaction.",
    ),
    (
        "Over-the-shoulder cinematic angle",
        "Soft parallax drift across foreground and background",
        "Changed camera perspective adding depth, environmental storytelling, and forward progression.",
    ),
    (
        "Low-angle dramatic composition",
        "Slow upward tilt accentuating scale and tension",
        "Dramatic alternate viewpoint emphasizing movement, lighting contrast, and momentum.",
    ),
    (
        "Atmospheric pullback wide shot",
        "Gentle slow zoom-out revealing the surrounding world",
        "Concluding visual beat expanding outward to show the aftermath and full painted scenery.",
    ),
]


def _tokenize_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[\w]+", text.lower()) if len(w) > 2}


def synchronize_scenes_with_transcription(
    scenes: List[SceneBreakdownDto],
    segments: List[TranscriptionSegmentDto],
    total_audio_duration_ms: int | None,
) -> List[SceneBreakdownDto]:
    """
    Align scene boundaries with real Whisper.cpp transcription timestamps.
    Guarantees:
    - Scene durations vary naturally based on matched narration/dialogue segments (never forced equal).
    - Scenes collectively cover [0, total_duration_ms] contiguously with zero gaps and zero overlaps.
    """
    if not scenes:
        return []

    max_segment_end = segments[-1].end_ms if segments else 0
    timeline_end = max(total_audio_duration_ms or 0, max_segment_end)
    if timeline_end <= 0:
        return scenes

    if not segments:
        # Without Whisper segments, distribute proportionally by narration word count
        weights = [max(1, len(_tokenize_words(s.narration_text or s.original_script_excerpt))) for s in scenes]
        total_weight = sum(weights)
        cursor = 0
        aligned: List[SceneBreakdownDto] = []
        for idx, scene in enumerate(scenes):
            if idx == len(scenes) - 1:
                end_ms = timeline_end
            else:
                dur = int(round((weights[idx] / total_weight) * timeline_end))
                end_ms = min(timeline_end, max(cursor + 1, cursor + dur))
            aligned.append(
                scene.model_copy(
                    update={
                        "start_time_ms": cursor,
                        "end_time_ms": end_ms,
                        "estimated_duration_ms": end_ms - cursor,
                    }
                )
            )
            cursor = end_ms
        return aligned

    # Monotonic segment matching using word overlap + forward cursor
    num_scenes = len(scenes)
    num_segments = len(segments)
    assigned_segment_indices: List[int] = []
    seg_cursor = 0

    for scene_idx, scene in enumerate(scenes):
        if scene_idx == 0:
            assigned_segment_indices.append(0)
            continue

        remaining_scenes = num_scenes - scene_idx
        max_start_seg = max(seg_cursor + 1, num_segments - remaining_scenes)
        scene_words = _tokenize_words(f"{scene.narration_text} {scene.original_script_excerpt}")

        best_seg = min(seg_cursor + 1, num_segments - 1)
        best_score = -1
        search_limit = min(max_start_seg + 1, num_segments)
        for cand in range(min(seg_cursor + 1, num_segments - 1), search_limit):
            seg_words = _tokenize_words(segments[cand].text)
            overlap = len(scene_words & seg_words)
            if overlap > best_score:
                best_score = overlap
                best_seg = cand

        assigned_segment_indices.append(best_seg)
        seg_cursor = best_seg

    aligned_scenes: List[SceneBreakdownDto] = []
    prev_end = 0
    for idx, scene in enumerate(scenes):
        start_ms = 0 if idx == 0 else prev_end
        if idx == num_scenes - 1:
            end_ms = timeline_end
        else:
            next_seg_idx = assigned_segment_indices[idx + 1]
            candidate_end = segments[next_seg_idx].start_ms
            end_ms = max(start_ms + 250, min(timeline_end, candidate_end))

        aligned_scenes.append(
            scene.model_copy(
                update={
                    "start_time_ms": start_ms,
                    "end_time_ms": end_ms,
                    "estimated_duration_ms": max(0, end_ms - start_ms),
                }
            )
        )
        prev_end = end_ms

    return aligned_scenes


_GENERIC_VALUES = {
    "",
    "as described in script",
    "consistent outfit per script",
    "consistent facial features",
    "consistent with narration",
    "unspecified location",
    "story environment",
    "natural atmospheric lighting",
    "cinematic atmospheric lighting",
    "detailed painted 2d background",
    "natural animated motion",
    "expressive 2d facial acting",
    "dynamic posture matching emotion",
    "dramatic",
    "medium cinematic shot",
    "slow subtle push-in",
    "excerpt",
    "2d animated scene",
}

_GENERIC_PROMPT_PHRASES = (
    "realistic cinematic 2d anime-inspired hand-drawn animation, fluid character motion, expressive faces, painted background, subtle camera movement",
    "realistic cinematic 2d animation of scene",
    "2d animated scene",
)


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    return cleaned


def _is_meaningful(value: str | None) -> bool:
    cleaned = _clean_text(value)
    if len(cleaned) < 3:
        return False
    return cleaned.lower().rstrip(".") not in _GENERIC_VALUES


def _is_generic_prompt(prompt: str | None) -> bool:
    cleaned = _clean_text(prompt).lower().rstrip(".")
    if len(cleaned) < 28:
        return True
    if cleaned in _GENERIC_PROMPT_PHRASES:
        return True
    return False


def _strip_char_id_prefix(ref: str) -> str:
    return re.sub(r"^(?:char|loc)_\d+\s*:\s*", "", _clean_text(ref), flags=re.IGNORECASE).strip()


def _split_script_sentences(script_text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", (script_text or "")).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", cleaned) if p.strip()]
    return parts if parts else [cleaned]


def _slice_excerpt_for_shot(
    shot_start_ms: int,
    shot_end_ms: int,
    shot_idx: int,
    shot_count: int,
    base_excerpt: str,
    segments: List[TranscriptionSegmentDto] | None = None,
    script_text: str | None = None,
) -> str:
    # 1. Prefer real Whisper segments overlapping [shot_start_ms, shot_end_ms]
    if segments:
        overlapping = [
            _clean_text(seg.text)
            for seg in segments
            if seg.end_ms > shot_start_ms and seg.start_ms < shot_end_ms and _clean_text(seg.text)
        ]
        if overlapping:
            return " ".join(overlapping)

    # 2. Otherwise slice sentences proportionally from base_excerpt or full script_text
    source_text = _clean_text(base_excerpt) or _clean_text(script_text)
    sentences = _split_script_sentences(source_text)
    if not sentences:
        return ""
    if len(sentences) >= shot_count:
        s_idx = (len(sentences) * shot_idx) // shot_count
        e_idx = max(s_idx + 1, (len(sentences) * (shot_idx + 1)) // shot_count)
        return " ".join(sentences[s_idx:e_idx])
    words = source_text.split()
    if len(words) >= shot_count * 3:
        w_start = (len(words) * shot_idx) // shot_count
        w_end = len(words) if shot_idx == shot_count - 1 else (len(words) * (shot_idx + 1)) // shot_count
        return " ".join(words[w_start:w_end])
    return source_text


def build_grounded_wan_prompt(
    scene: SceneBreakdownDto,
    script_fallback: str | None = None,
    max_chars: int = 600,
) -> str:
    """
    Build a concrete, script-grounded Wan2.1 T2V-1.3B prompt that always anchors the video
    to the story's real characters, clothing, setting, actions, expressions, lighting, and
    exact narration excerpt — never sending a vague generic prompt that yields unrelated visuals.
    """
    raw_prompt = _clean_text(scene.wan_video_prompt)
    excerpt = _clean_text(scene.narration_text) or _clean_text(scene.original_script_excerpt) or _clean_text(script_fallback)

    parts: List[str] = ["Realistic cinematic 2D hand-drawn animation"]

    # Always keep concrete character + outfit + setting anchors
    char_refs = [_strip_char_id_prefix(r) for r in (scene.character_appearance_references or []) if _is_meaningful(r)]
    if char_refs:
        parts.append(f"featuring {', '.join(char_refs[:3])}")
    elif scene.characters_present:
        names = [_clean_text(n) for n in scene.characters_present if _is_meaningful(n)]
        if names:
            parts.append(f"featuring {', '.join(names[:3])}")

    loc_text = _strip_char_id_prefix(scene.location_and_environment)
    time_text = _clean_text(scene.time_of_day)
    if _is_meaningful(loc_text):
        if _is_meaningful(time_text):
            parts.append(f"in {loc_text} ({time_text})")
        else:
            parts.append(f"in {loc_text}")
    elif _is_meaningful(time_text):
        parts.append(f"during {time_text}")

    # Always put this shot's exact story moment prominently so each shot visually differs
    if excerpt:
        short_excerpt = excerpt.rstrip(".")
        if len(short_excerpt) > 180:
            short_excerpt = short_excerpt[:177].rsplit(" ", 1)[0].rstrip(".,;:") + "..."
        low_so_far = " ".join(parts).lower()
        if short_excerpt.lower() not in low_so_far:
            parts.append(f"Story action: {short_excerpt}")

    # Include the model's visual prompt if it isn't generic/empty
    if not _is_generic_prompt(raw_prompt):
        cleaned_raw = raw_prompt.rstrip(".")
        if cleaned_raw.lower() not in " ".join(parts).lower():
            parts.append(cleaned_raw)

    # Add concise action/expression/lighting/camera details if missing
    low_joined = " ".join(parts).lower()
    for candidate in (
        scene.character_actions_and_movements,
        scene.facial_expressions,
        scene.lighting_and_atmosphere,
        scene.camera_framing,
        scene.camera_movement,
    ):
        cleaned_c = _clean_text(candidate).rstrip(".")
        if _is_meaningful(cleaned_c):
            key_words = [w for w in _tokenize_words(cleaned_c) if w not in ("with", "from", "into", "slow", "shot")]
            if not key_words or not all(w in low_joined for w in key_words[:2]):
                parts.append(cleaned_c)
                low_joined = " ".join(parts).lower()

    parts.append("fluid continuous motion, no static frame, no text")
    final_prompt = ". ".join(p.strip().rstrip(".") for p in parts if p and p.strip()) + "."
    if len(final_prompt) > max_chars:
        final_prompt = final_prompt[: max_chars - 3].rsplit(" ", 1)[0].rstrip(".,;:") + "..."
    return final_prompt


def expand_long_scenes_into_shots(
    scenes: List[SceneBreakdownDto],
    max_shot_ms: int = 5200,
    segments: List[TranscriptionSegmentDto] | None = None,
    script_text: str | None = None,
) -> List[SceneBreakdownDto]:
    """
    Split any scene longer than `max_shot_ms` (e.g., when Qwen emits only 1 scene for a 15s narration)
    into multiple contiguous, visually distinct, SCRIPT-GROUNDED shots (~4-5s each) matching
    Wan2.1 T2V-1.3B native clip duration so FFmpeg never repeats/loops a single short clip.
    """
    if not scenes or max_shot_ms < 2000:
        return scenes

    needs_split = any((s.estimated_duration_ms or max(0, s.end_time_ms - s.start_time_ms)) > max_shot_ms for s in scenes)
    if not needs_split:
        return scenes

    expanded: List[SceneBreakdownDto] = []
    global_num = 1

    for scene in scenes:
        dur_ms = scene.estimated_duration_ms or max(0, scene.end_time_ms - scene.start_time_ms)
        if dur_ms <= max_shot_ms:
            grounded = build_grounded_wan_prompt(scene, script_fallback=script_text)
            expanded.append(
                scene.model_copy(
                    update={
                        "scene_id": f"scene_{global_num:03d}",
                        "scene_number": global_num,
                        "wan_video_prompt": grounded,
                    }
                )
            )
            global_num += 1
            continue

        shot_count = max(2, math.ceil(dur_ms / float(max_shot_ms)))
        base_start = scene.start_time_ms
        base_end = scene.end_time_ms if scene.end_time_ms > base_start else base_start + dur_ms
        span = base_end - base_start
        base_excerpt = _clean_text(scene.narration_text) or _clean_text(scene.original_script_excerpt)
        base_title = (scene.scene_title or f"Scene {scene.scene_number}").strip()

        for shot_idx in range(shot_count):
            shot_start = base_start + (span * shot_idx) // shot_count
            shot_end = base_end if shot_idx == shot_count - 1 else base_start + (span * (shot_idx + 1)) // shot_count
            shot_dur = max(250, shot_end - shot_start)

            shot_excerpt = _slice_excerpt_for_shot(
                shot_start_ms=shot_start,
                shot_end_ms=shot_end,
                shot_idx=shot_idx,
                shot_count=shot_count,
                base_excerpt=base_excerpt,
                segments=segments,
                script_text=script_text,
            )

            framing, movement, beat_desc = _SHOT_VARIATIONS[shot_idx % len(_SHOT_VARIATIONS)]
            candidate_scene = scene.model_copy(
                update={
                    "scene_id": f"scene_{global_num:03d}",
                    "scene_number": global_num,
                    "scene_title": f"{base_title} (Shot {shot_idx + 1}/{shot_count})",
                    "narration_text": shot_excerpt or scene.narration_text,
                    "original_script_excerpt": shot_excerpt or scene.original_script_excerpt,
                    "start_time_ms": shot_start,
                    "end_time_ms": shot_end,
                    "estimated_duration_ms": shot_dur,
                    "camera_framing": framing,
                    "camera_movement": movement,
                    "continuity_notes": (
                        f"{scene.continuity_notes} Maintain consistent characters, outfit, and lighting "
                        f"from shot {shot_idx + 1}/{shot_count}."
                    ).strip(),
                    "wan_video_prompt": (
                        f"{_clean_text(scene.wan_video_prompt).rstrip('.')}. "
                        f"Shot {shot_idx + 1}/{shot_count}: {beat_desc}"
                        if not _is_generic_prompt(scene.wan_video_prompt)
                        else beat_desc
                    ),
                }
            )
            grounded_prompt = build_grounded_wan_prompt(candidate_scene, script_fallback=shot_excerpt or script_text)
            expanded.append(candidate_scene.model_copy(update={"wan_video_prompt": grounded_prompt}))
            global_num += 1

    return expanded


