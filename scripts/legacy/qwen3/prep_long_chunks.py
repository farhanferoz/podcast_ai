"""Create longer training chunks (30-60s) from existing transcripts.

Reuses the existing raw segments and Whisper transcripts from prep_dan_carlin_data.py.
Longer chunks capture style TRANSITIONS (calm → dramatic → pause → intense)
which short 5-15s chunks cannot.

Run: cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/prep_long_chunks.py
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TRAINING_DIR = Path("podcast_ai/data/dan_carlin_training")
SEGMENTS_DIR = TRAINING_DIR / "raw_segments"
CHUNKS_DIR = TRAINING_DIR / "chunks_long"
REF_AUDIO = Path("podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav")

MIN_DURATION = 25.0
MAX_DURATION = 60.0


def load_transcripts() -> dict[str, list[dict]]:
    """Load cached Whisper transcripts from raw_segments/*.json."""
    transcripts = {}
    for json_path in sorted(SEGMENTS_DIR.glob("*.json")):
        with open(json_path) as f:
            transcripts[json_path.stem + ".wav"] = json.load(f)
    logger.info("Loaded transcripts for %d segments", len(transcripts))
    return transcripts


def create_long_chunks(
    transcripts: dict[str, list[dict]],
) -> list[dict]:
    """Group Whisper segments into 30-60s training chunks."""
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    training_items = []
    chunk_idx = 0

    for seg_name, segs in sorted(transcripts.items()):
        seg_path = SEGMENTS_DIR / seg_name
        if not seg_path.exists():
            logger.warning("Segment not found: %s", seg_path)
            continue

        current_text = []
        current_start = None
        current_end = 0

        for seg in segs:
            if current_start is None:
                current_start = seg["start"]

            current_text.append(seg["text"])
            current_end = seg["end"]
            duration = current_end - current_start

            if duration >= MIN_DURATION:
                if duration <= MAX_DURATION:
                    chunk_path = CHUNKS_DIR / f"long_chunk_{chunk_idx:04d}.wav"

                    if not chunk_path.exists():
                        subprocess.run([
                            "ffmpeg", "-y",
                            "-i", str(seg_path),
                            "-ss", str(current_start),
                            "-t", str(duration),
                            "-ac", "1", "-ar", "24000",
                            str(chunk_path),
                        ], capture_output=True, check=True)

                    training_items.append({
                        "audio": str(chunk_path),
                        "text": " ".join(current_text),
                        "duration": round(duration, 2),
                        "source": seg_name,
                    })
                    chunk_idx += 1

                # Reset (even if too long — skip and start fresh)
                current_text = []
                current_start = None
                current_end = 0

    logger.info("Created %d long chunks (%.0f min total)",
                len(training_items),
                sum(c["duration"] for c in training_items) / 60)
    return training_items


def write_jsonl(items: list[dict], output_path: Path) -> None:
    with open(output_path, "w") as f:
        for item in items:
            entry = {
                "audio": item["audio"],
                "text": item["text"],
                "ref_audio": str(REF_AUDIO),
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info("Wrote %d entries to %s", len(items), output_path)


def main() -> None:
    transcripts = load_transcripts()
    chunks = create_long_chunks(transcripts)

    if not chunks:
        logger.error("No chunks created!")
        return

    # Write raw JSONL (needs tokenization next)
    jsonl_path = TRAINING_DIR / "train_long_raw.jsonl"
    write_jsonl(chunks, jsonl_path)

    # Stats
    durations = [c["duration"] for c in chunks]
    logger.info("Chunk stats: min=%.1fs, max=%.1fs, avg=%.1fs, total=%.0f min",
                min(durations), max(durations),
                sum(durations) / len(durations),
                sum(durations) / 60)

    logger.info("Next: tokenize with Qwen3-TTS codec")


if __name__ == "__main__":
    main()
