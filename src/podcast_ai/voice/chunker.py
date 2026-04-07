"""Script text chunking — splits script sections into synthesizable chunks.

Handles production markers ([PAUSE], [MUSIC], etc.) and splits at sentence boundaries.
"""

import re
from dataclasses import dataclass


@dataclass
class TextChunk:
    """A chunk of text ready for synthesis, with optional pre/post markers."""

    text: str
    pause_before_seconds: float = 0.0
    pause_after_seconds: float = 0.0


def chunk_script_text(
    text: str,
    max_chars: int = 2000,
) -> list[TextChunk]:
    """Split script text into chunks suitable for TTS synthesis.

    - Strips production markers and converts them to pause/silence instructions
    - Splits at sentence boundaries (. ! ?)
    - Respects paragraph breaks
    - Each chunk is at most max_chars long

    Args:
        text: The raw script section text with production markers.
        max_chars: Maximum characters per chunk (TTS models have limits).

    Returns:
        List of TextChunk objects ready for synthesis.
    """
    # Extract and process markers, replacing them with placeholders
    processed_text, pauses = _extract_markers(text)

    # Split into paragraphs first
    paragraphs = [p.strip() for p in processed_text.split("\n\n") if p.strip()]

    chunks: list[TextChunk] = []
    for paragraph in paragraphs:
        # Split paragraph into sentences if it's too long
        if len(paragraph) <= max_chars:
            chunks.append(TextChunk(text=paragraph))
        else:
            sentences = _split_sentences(paragraph)
            current = ""
            for sentence in sentences:
                if len(current) + len(sentence) + 1 > max_chars and current:
                    chunks.append(TextChunk(text=current.strip()))
                    current = sentence
                else:
                    current = f"{current} {sentence}" if current else sentence
            if current.strip():
                chunks.append(TextChunk(text=current.strip()))

    # Apply pauses from markers
    _apply_pauses(chunks, pauses)

    return chunks


def _extract_markers(text: str) -> tuple[str, list[dict]]:
    """Extract production markers and return cleaned text + pause info."""
    pauses: list[dict] = []

    # Match [PAUSE: Ns] or [PAUSE]
    pause_pattern = re.compile(r"\[PAUSE(?::\s*(\d+(?:\.\d+)?)\s*s?)?\]", re.IGNORECASE)
    # Match [MUSIC: ...] — these become pauses (music is added in post-production)
    music_pattern = re.compile(r"\[MUSIC(?::\s*[^\]]+)?\]", re.IGNORECASE)
    # Match [SFX: ...] — stripped, handled in post-production
    sfx_pattern = re.compile(r"\[SFX(?::\s*[^\]]+)?\]", re.IGNORECASE)
    # Match [EMPHASIS: ...] or [WHISPER: ...] — strip markers, keep text natural
    emphasis_pattern = re.compile(r"\[(?:EMPHASIS|WHISPER)(?::\s*[^\]]+)?\]", re.IGNORECASE)

    cleaned = text

    # Collect pause positions before cleaning
    for match in pause_pattern.finditer(text):
        duration = float(match.group(1)) if match.group(1) else 1.5
        pauses.append({"position": match.start(), "duration": duration})

    for match in music_pattern.finditer(text):
        pauses.append({"position": match.start(), "duration": 2.0})

    # Clean all markers from text
    cleaned = pause_pattern.sub("", cleaned)
    cleaned = music_pattern.sub("", cleaned)
    cleaned = sfx_pattern.sub("", cleaned)
    cleaned = emphasis_pattern.sub("", cleaned)

    # Clean up extra whitespace
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"  +", " ", cleaned)

    return cleaned.strip(), pauses


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences at . ! ? boundaries."""
    # Split on sentence endings followed by space or end of string
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _apply_pauses(chunks: list[TextChunk], pauses: list[dict]) -> None:
    """Apply pause durations to chunks based on marker positions.

    Simple heuristic: pauses between paragraphs become pause_after on the previous chunk
    and pause_before on the next chunk.
    """
    if not pauses or not chunks:
        return

    # For now, distribute pauses evenly across chunk boundaries
    total_pause = sum(p["duration"] for p in pauses)
    if len(chunks) > 1:
        pause_per_boundary = total_pause / (len(chunks) - 1)
        for i in range(len(chunks) - 1):
            chunks[i].pause_after_seconds = pause_per_boundary / 2
            chunks[i + 1].pause_before_seconds = pause_per_boundary / 2
    elif chunks:
        chunks[0].pause_before_seconds = total_pause / 2
        chunks[0].pause_after_seconds = total_pause / 2
