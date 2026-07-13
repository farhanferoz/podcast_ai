"""Prepare Dan Carlin training data for Qwen3-TTS fine-tuning.

Pipeline:
1. Select episodes and extract segments (ffmpeg)
2. Transcribe with Whisper (CPU — faster than XPU for autoregressive)
3. Segment into 5-15s chunks with sentence boundaries
4. Create a 3-10s reference clip
5. Write train_raw.jsonl
6. Extract audio codes with Qwen3-TTS tokenizer

Dan Carlin source: /mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS/

Run: cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/prep_dan_carlin_data.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SOURCE_DIR = Path("/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS")
OUTPUT_DIR = Path("podcast_ai/data/dan_carlin_training")
REF_DIR = Path("podcast_ai/data/dan_carlin_ref")

# 30 episodes spread across career for stylistic diversity + volume
# ~15 min per episode = ~450 min total training data → ~2500 chunks
# Skip intro (first 3 min = different narrator)
EPISODES = [
    # Early career (shorter episodes, rawer style)
    "01-alexander-versus-hitler.opus",
    "04-romancing-the-tribes.opus",
    "06-shield-of-the-west.opus",
    "09-darkness-buries-the-bronze-age.opus",
    "13-bubonic-nukes.opus",
    "16-history-under-the-influence.opus",
    "19-the-american-peril.opus",
    # Mid career (developing signature style)
    "22-globalization-unto-death.opus",
    "27-ghosts-of-the-ostfront-i.opus",
    "28-ghosts-of-the-ostfront-ii.opus",
    "34-death-throes-of-the-republic-i.opus",
    "35-death-throes-of-the-republic-ii.opus",
    "36-death-throes-of-the-republic-iii.opus",
    "40-munster-madness-i.opus",
    "43-wrath-of-the-khans-i.opus",
    "44-wrath-of-the-khans-ii.opus",
    "45-wrath-of-the-khans-iii.opus",
    "48-prophets-of-doom.opus",
    # WWI series (intense, dramatic narration)
    "50-blueprint-for-armageddon-i.opus",
    "52-blueprint-for-armageddon-iii.opus",
    "54-blueprint-for-armageddon-v.opus",
    # Late career (polished, signature Dan Carlin)
    "56-kings-of-kings.opus",
    "57-kings-of-kings-ii.opus",
    "58-kings-of-kings-iii.opus",
    "59-(blitz)-the-destroyer-of-worlds.opus",
    "60-the-celtic-holocaust.opus",
    "61-(blitz)-painfotainment.opus",
    "62-supernova-in-the-east-i.opus",
    "63-supernova-in-the-east-ii.opus",
    "64-supernova-in-the-east-iii.opus",
]

# Extract from middle of each episode (avoid intro/outro music)
EXTRACT_OFFSET_S = 180  # Skip first 3 minutes (intro music + different narrator)
EXTRACT_DURATION_S = 900  # 15 minutes per episode = ~450 min total


def extract_segments() -> list[Path]:
    """Extract WAV segments from podcast episodes."""
    segments_dir = OUTPUT_DIR / "raw_segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    segments = []
    for ep_file in EPISODES:
        src = SOURCE_DIR / ep_file
        if not src.exists():
            logger.warning("Episode not found: %s", src)
            continue

        out = segments_dir / f"{src.stem}.wav"
        if out.exists():
            logger.info("Segment exists: %s", out.name)
            segments.append(out)
            continue

        logger.info("Extracting: %s", ep_file)
        subprocess.run([
            "ffmpeg", "-y",
            "-i", str(src),
            "-ss", str(EXTRACT_OFFSET_S),
            "-t", str(EXTRACT_DURATION_S),
            "-ac", "1", "-ar", "24000",
            str(out),
        ], capture_output=True, check=True)
        segments.append(out)

    logger.info("Extracted %d segments", len(segments))
    return segments


def separate_vocals(segments: list[Path]) -> list[Path]:
    """Separate vocals from background music/SFX using Demucs.

    Returns paths to clean vocal WAV files (24kHz mono).
    """
    from audio_commons.separation import DemucsSeparator

    vocals_dir = OUTPUT_DIR / "vocals"
    vocals_dir.mkdir(parents=True, exist_ok=True)
    stems_dir = OUTPUT_DIR / "demucs_stems"

    separator = DemucsSeparator(output_dir=stems_dir)
    vocal_paths = []

    for seg in segments:
        vocal_out = vocals_dir / f"{seg.stem}_vocals.wav"
        if vocal_out.exists():
            logger.info("Vocals exist: %s", vocal_out.name)
            vocal_paths.append(vocal_out)
            continue

        logger.info("Separating vocals: %s", seg.name)
        try:
            result = separator.separate(seg)
            # Resample to 24kHz mono (Demucs outputs 44.1kHz)
            subprocess.run([
                "ffmpeg", "-y",
                "-i", str(result.vocals),
                "-ac", "1", "-ar", "24000",
                str(vocal_out),
            ], capture_output=True, check=True)
            vocal_paths.append(vocal_out)
        except Exception as e:
            logger.error("Demucs failed for %s: %s — using raw segment", seg.name, e)
            vocal_paths.append(seg)  # Fallback to raw

    logger.info("Separated %d vocal tracks", len(vocal_paths))
    return vocal_paths


def transcribe_segments(segments: list[Path]) -> dict[str, list[dict]]:
    """Transcribe segments with Whisper, returning word-level timestamps."""
    logger.info("Transcribing %d segments with Whisper...", len(segments))

    # Whisper runs on CPU (faster than XPU for autoregressive — HARDWARE_GOTCHAS.md)
    import whisper

    model = whisper.load_model("base.en")  # Small model for speed, English-only

    transcripts = {}
    for seg_path in segments:
        cache_path = seg_path.with_suffix(".json")
        if cache_path.exists():
            logger.info("Transcript cached: %s", seg_path.name)
            with open(cache_path) as f:
                transcripts[seg_path.name] = json.load(f)
            continue

        logger.info("Transcribing: %s", seg_path.name)
        start = time.time()
        result = model.transcribe(
            str(seg_path),
            language="en",
            word_timestamps=True,
        )
        elapsed = time.time() - start
        logger.info("Transcribed in %.1fs", elapsed)

        # Extract segments with timestamps
        segs = []
        for segment in result["segments"]:
            segs.append({
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"].strip(),
            })

        with open(cache_path, "w") as f:
            json.dump(segs, f, indent=2)
        transcripts[seg_path.name] = segs

    return transcripts


def create_training_chunks(
    audio_paths: list[Path],
    transcripts: dict[str, list[dict]],
    min_duration: float = 5.0,
    max_duration: float = 15.0,
) -> tuple[list[dict], list[dict]]:
    """Split transcribed segments into 5-15s training chunks.

    audio_paths can be vocal-separated files (named differently from raw segments).
    Transcripts are keyed by raw segment name. We match by stripping '_vocals' suffix.

    Returns (training_items, episode_boundaries).
    """
    chunks_dir = OUTPUT_DIR / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    training_items = []
    episode_boundaries = []
    chunk_idx = 0

    for seg_path in audio_paths:
        # Match transcript: vocals file "56-kings_vocals.wav" → raw "56-kings.wav"
        raw_name = seg_path.name.replace("_vocals", "")
        segs = transcripts.get(raw_name, [])
        if not segs:
            continue

        episode_name = seg_path.stem.replace("_vocals", "")
        first_chunk = chunk_idx

        # Group consecutive segments into 5-15s chunks
        current_text = []
        current_start = None
        current_end = 0

        for seg in segs:
            if current_start is None:
                current_start = seg["start"]

            current_text.append(seg["text"])
            current_end = seg["end"]
            duration = current_end - current_start

            if duration >= min_duration:
                # We have enough — create a chunk
                if duration <= max_duration:
                    chunk_path = chunks_dir / f"chunk_{chunk_idx:04d}.wav"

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
                        "source": seg_path.name,
                    })
                    chunk_idx += 1

                # Reset
                current_text = []
                current_start = None
                current_end = 0

        if chunk_idx > first_chunk:
            episode_boundaries.append({
                "episode": episode_name,
                "first_chunk": first_chunk,
                "last_chunk": chunk_idx - 1,
                "num_chunks": chunk_idx - first_chunk,
            })

    logger.info("Created %d training chunks from %d episodes",
                len(training_items), len(episode_boundaries))
    return training_items, episode_boundaries


def create_reference_clip() -> Path:
    """Use the verified Dan Carlin reference clip (15s from episode 56 at 3:20)."""
    ref_clip = REF_DIR / "clip_56_200s_15s.wav"
    if ref_clip.exists():
        logger.info("Using verified reference: %s", ref_clip)
        return ref_clip

    # Create from episode 56 at 3:20 (verified Dan Carlin narration)
    REF_DIR.mkdir(parents=True, exist_ok=True)
    src = SOURCE_DIR / "56-kings-of-kings.opus"
    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(src),
        "-ss", "200", "-t", "15",
        "-ac", "1", "-ar", "24000",
        str(ref_clip),
    ], capture_output=True, check=True)
    return ref_clip


def write_jsonl(items: list[dict], ref_audio: Path, output_path: Path) -> None:
    """Write train_raw.jsonl for Qwen3-TTS fine-tuning."""
    with open(output_path, "w") as f:
        for item in items:
            entry = {
                "audio": item["audio"],
                "text": item["text"],
                "ref_audio": str(ref_audio),
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info("Wrote %d entries to %s", len(items), output_path)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    state_file = OUTPUT_DIR / "state.json"

    # Step 1: Extract segments
    logger.info("=== Step 1: Extract segments ===")
    segments = extract_segments()
    if not segments:
        logger.error("No segments extracted!")
        return

    # Step 2: Skip Demucs (mid-episode Dan Carlin has minimal background music,
    # Demucs barely changed RMS values — see CLAUDE.md lesson #4)

    # Step 3: Transcribe with Whisper
    logger.info("=== Step 3: Transcribe with Whisper ===")
    transcripts = transcribe_segments(segments)

    # Step 4: Create training chunks (use raw segments directly)
    logger.info("=== Step 4: Create training chunks ===")
    chunks, episode_boundaries = create_training_chunks(segments, transcripts)
    if not chunks:
        logger.error("No training chunks created!")
        return

    # Write episode boundaries
    boundaries_path = OUTPUT_DIR / "episode_boundaries.json"
    with open(boundaries_path, "w") as f:
        json.dump(episode_boundaries, f, indent=2)
    logger.info("Wrote %d episode boundaries to %s", len(episode_boundaries), boundaries_path)

    # Step 5: Reference clip
    logger.info("=== Step 5: Reference clip ===")
    ref_clip = create_reference_clip()

    # Step 6: Write JSONL
    logger.info("=== Step 6: Write JSONL ===")
    jsonl_path = OUTPUT_DIR / "train_raw.jsonl"
    write_jsonl(chunks, ref_clip, jsonl_path)

    # Save state
    state = {
        "num_episodes": len(segments),
        "num_chunks": len(chunks),
        "total_duration_s": sum(c["duration"] for c in chunks),
        "ref_audio": str(ref_clip),
        "jsonl_path": str(jsonl_path),
        "status": "ready_for_tokenization",
    }
    with open(state_file, "w") as f:
        json.dump(state, f, indent=2)

    logger.info("=== Data prep complete ===")
    logger.info("Chunks: %d, Total: %.0f min", len(chunks),
                sum(c["duration"] for c in chunks) / 60)
    logger.info("Next: run audio code extraction with Qwen3-TTS tokenizer")


if __name__ == "__main__":
    main()
