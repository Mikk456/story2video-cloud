from __future__ import annotations

import re
from typing import List

from app.models.schemas import SceneBreakdownDto, TranscriptionSegmentDto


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
