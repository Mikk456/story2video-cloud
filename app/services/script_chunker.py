from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class ScriptChunk:
    chunk_index: int
    total_chunks: int
    text: str
    overlap_prefix: str
    start_char: int
    end_char: int


def normalize_script(raw_script: str) -> str:
    """Normalize line endings and whitespace while preserving paragraph boundaries and original wording."""
    cleaned = raw_script.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def split_paragraphs_and_sentences(normalized_script: str) -> List[str]:
    """Split script into paragraphs and preserve sentence units so no section is silently dropped."""
    if not normalized_script.strip():
        return []
    paragraphs = [p.strip() for p in normalized_script.split("\n\n") if p.strip()]
    units: List[str] = []
    for para in paragraphs:
        if len(para) <= 600:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?।])\s+", para)
            units.extend(s.strip() for s in sentences if s.strip())
    return units


def chunk_script_with_overlap(
    raw_script: str,
    max_chunk_chars: int = 1800,
    overlap_chars: int = 250,
) -> List[ScriptChunk]:
    """
    Partition the full script into overlapping chunks for 2048-ctx CPU Qwen2.5-1.5B-Instruct.
    Every character of the script is covered without silently omitting any section.
    """
    normalized = normalize_script(raw_script)
    if not normalized:
        return []

    units = split_paragraphs_and_sentences(normalized)
    raw_chunks: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    for unit in units:
        separator = 2 if current_parts else 0
        if current_parts and current_len + separator + len(unit) > max_chunk_chars:
            raw_chunks.append("\n\n".join(current_parts))
            current_parts = [unit]
            current_len = len(unit)
        else:
            current_parts.append(unit)
            current_len += separator + len(unit)

    if current_parts:
        raw_chunks.append("\n\n".join(current_parts))

    total = len(raw_chunks)
    result: List[ScriptChunk] = []
    cursor = 0

    for idx, chunk_text in enumerate(raw_chunks):
        overlap_prefix = ""
        if idx > 0 and overlap_chars > 0:
            prev = raw_chunks[idx - 1]
            overlap_prefix = prev[-overlap_chars:].strip()
        start_char = normalized.find(chunk_text[:40], cursor)
        if start_char == -1:
            start_char = cursor
        end_char = start_char + len(chunk_text)
        cursor = end_char
        result.append(
            ScriptChunk(
                chunk_index=idx,
                total_chunks=total,
                text=chunk_text,
                overlap_prefix=overlap_prefix,
                start_char=start_char,
                end_char=end_char,
            )
        )

    return result
