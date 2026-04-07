"""Fail-fast pipeline test: 1 episode, 1 minute, 1 epoch.

Validates the entire pipeline works before committing to the full ~7-hour run:
1. Demucs vocal separation (1 segment)
2. Whisper transcription
3. Chunk creation
4. Qwen3-TTS tokenization
5. 1-epoch fine-tune (verify loss ~8.3, not 14.1)

Run: cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/fail_fast_test.py
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SOURCE_DIR = Path("/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS")
TEST_DIR = Path("podcast_ai/data/fail_fast_test")
REF_DIR = Path("podcast_ai/data/dan_carlin_ref")

# Use 1 episode, 1 minute — absolute minimum for pipeline validation
TEST_EPISODE = "56-kings-of-kings.opus"
EXTRACT_OFFSET_S = 180  # Skip intro
EXTRACT_DURATION_S = 60  # 1 minute only


def step_extract() -> Path:
    """Extract 1-minute WAV from episode."""
    seg_dir = TEST_DIR / "raw_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    out = seg_dir / "56-kings-of-kings.wav"

    if out.exists():
        logger.info("SKIP extract (cached): %s", out.name)
        return out

    src = SOURCE_DIR / TEST_EPISODE
    if not src.exists():
        logger.error("Source not found: %s", src)
        sys.exit(1)

    logger.info("Extracting 1-min segment from %s", TEST_EPISODE)
    subprocess.run([
        "ffmpeg", "-y", "-i", str(src),
        "-ss", str(EXTRACT_OFFSET_S), "-t", str(EXTRACT_DURATION_S),
        "-ac", "1", "-ar", "24000", str(out),
    ], capture_output=True, check=True)
    return out


def step_demucs(segment: Path) -> Path:
    """Separate vocals with Demucs."""
    vocals_dir = TEST_DIR / "vocals"
    vocals_dir.mkdir(parents=True, exist_ok=True)
    vocal_out = vocals_dir / f"{segment.stem}_vocals.wav"

    if vocal_out.exists():
        logger.info("SKIP demucs (cached): %s", vocal_out.name)
        return vocal_out

    logger.info("Running Demucs vocal separation...")
    start = time.time()

    from audio_commons.separation import DemucsSeparator
    stems_dir = TEST_DIR / "demucs_stems"
    separator = DemucsSeparator(output_dir=stems_dir)
    result = separator.separate(segment)

    subprocess.run([
        "ffmpeg", "-y", "-i", str(result.vocals),
        "-ac", "1", "-ar", "24000", str(vocal_out),
    ], capture_output=True, check=True)

    logger.info("Demucs done in %.1fs", time.time() - start)
    return vocal_out


def step_transcribe(segment: Path) -> list[dict]:
    """Transcribe with Whisper."""
    cache = segment.with_suffix(".json")
    if cache.exists():
        logger.info("SKIP transcribe (cached)")
        with open(cache) as f:
            return json.load(f)

    logger.info("Transcribing with Whisper (CPU)...")
    start = time.time()
    import whisper
    model = whisper.load_model("base.en")
    result = model.transcribe(str(segment), language="en", word_timestamps=True)
    segs = [{"start": s["start"], "end": s["end"], "text": s["text"].strip()}
            for s in result["segments"]]
    with open(cache, "w") as f:
        json.dump(segs, f, indent=2)
    logger.info("Transcribed in %.1fs: %d segments", time.time() - start, len(segs))
    return segs


def step_chunk(vocal_path: Path, transcript: list[dict]) -> list[dict]:
    """Create training chunks (5-15s)."""
    chunks_dir = TEST_DIR / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    items = []
    chunk_idx = 0
    text_buf = []
    start = None
    end = 0

    for seg in transcript:
        if start is None:
            start = seg["start"]
        text_buf.append(seg["text"])
        end = seg["end"]
        dur = end - start

        if dur >= 5.0:
            if dur <= 15.0:
                chunk_path = chunks_dir / f"chunk_{chunk_idx:04d}.wav"
                if not chunk_path.exists():
                    subprocess.run([
                        "ffmpeg", "-y", "-i", str(vocal_path),
                        "-ss", str(start), "-t", str(dur),
                        "-ac", "1", "-ar", "24000", str(chunk_path),
                    ], capture_output=True, check=True)
                items.append({
                    "audio": str(chunk_path),
                    "text": " ".join(text_buf),
                    "duration": round(dur, 2),
                })
                chunk_idx += 1
            text_buf = []
            start = None
            end = 0

    logger.info("Created %d chunks (%.1fs total)", len(items),
                sum(c["duration"] for c in items))
    return items


def step_write_jsonl(items: list[dict], ref_audio: Path) -> Path:
    """Write JSONL for tokenizer."""
    jsonl_path = TEST_DIR / "train_raw.jsonl"
    with open(jsonl_path, "w") as f:
        for item in items:
            f.write(json.dumps({
                "audio": item["audio"],
                "text": item["text"],
                "ref_audio": str(ref_audio),
            }, ensure_ascii=False) + "\n")
    logger.info("Wrote %d entries to %s", len(items), jsonl_path)
    return jsonl_path


def step_tokenize(jsonl_path: Path) -> Path:
    """Run Qwen3-TTS tokenizer to extract audio codes."""
    output_jsonl = TEST_DIR / "train_with_codes.jsonl"
    if output_jsonl.exists():
        logger.info("SKIP tokenize (cached)")
        return output_jsonl

    logger.info("Tokenizing with Qwen3-TTS (XPU)...")
    start = time.time()

    tokenizer_script = Path("podcast_ai/vendor/Qwen3-TTS/finetuning/prepare_data.py")
    result = subprocess.run([
        sys.executable, str(tokenizer_script),
        "--device", "xpu:0",
        "--tokenizer_model_path", "Qwen/Qwen3-TTS-Tokenizer-12Hz",
        "--input_jsonl", str(jsonl_path),
        "--output_jsonl", str(output_jsonl),
    ], capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        logger.error("Tokenizer FAILED:\nstdout: %s\nstderr: %s",
                      result.stdout[-2000:], result.stderr[-2000:])
        sys.exit(1)

    logger.info("Tokenized in %.1fs", time.time() - start)

    # Verify output
    with open(output_jsonl) as f:
        lines = f.readlines()
    if not lines:
        logger.error("Tokenizer produced empty output!")
        sys.exit(1)

    sample = json.loads(lines[0])
    if "audio_codes" not in sample and "codec" not in sample:
        logger.warning("Unexpected tokenizer output format: %s", list(sample.keys()))

    logger.info("Tokenized %d samples", len(lines))
    return output_jsonl


def step_train_1epoch(tokenized_jsonl: Path) -> dict:
    """Run 1 epoch of fine-tuning to validate loss is correct (~8.3 not 14.1)."""
    logger.info("Running 1-epoch training validation...")
    start = time.time()

    output_dir = TEST_DIR / "finetune_test"
    if output_dir.exists():
        shutil.rmtree(output_dir)

    result = subprocess.run([
        sys.executable, "podcast_ai/scripts/finetune_dan_carlin.py",
        "--train_jsonl", str(tokenized_jsonl),
        "--output_model_path", str(output_dir),
        "--num_epochs", "1",
        "--batch_size", "1",
        "--lr", "2e-6",
        "--grad_accum", "1",
        "--device", "xpu:0",
    ], capture_output=True, text=True, timeout=1800)

    elapsed = time.time() - start
    logger.info("Training output (last 3000 chars):\n%s", result.stdout[-3000:])
    if result.stderr:
        logger.info("Training stderr (last 1000 chars):\n%s", result.stderr[-1000:])

    if result.returncode != 0:
        logger.error("Training FAILED (exit code %d)", result.returncode)
        logger.error("stderr: %s", result.stderr[-3000:])
        sys.exit(1)

    # Parse loss from output
    import re
    losses = re.findall(r"Loss:\s*([\d.]+)", result.stdout)
    losses = [float(l) for l in losses]

    report = {
        "elapsed_s": round(elapsed, 1),
        "losses": losses,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "checkpoint_exists": (output_dir / "checkpoint-epoch-0").exists(),
    }

    logger.info("=== FAIL-FAST RESULTS ===")
    logger.info("Elapsed: %.1fs", elapsed)
    logger.info("First loss: %s (expect ~8.3, BAD if ~14.1)", report["first_loss"])
    logger.info("Last loss: %s", report["last_loss"])
    logger.info("Checkpoint saved: %s", report["checkpoint_exists"])

    # Validate
    if report["first_loss"] and report["first_loss"] > 12.0:
        logger.error("CRITICAL: Loss too high (%.1f) — training bugs may still be present!",
                      report["first_loss"])
        sys.exit(1)

    if not report["checkpoint_exists"]:
        logger.error("CRITICAL: No checkpoint saved!")
        sys.exit(1)

    logger.info("=== PASS: Pipeline validated ===")
    return report


def ensure_ref_clip() -> Path:
    """Get or create reference audio clip."""
    ref_clip = REF_DIR / "clip_01_60s_5s.wav"
    if ref_clip.exists():
        return ref_clip

    REF_DIR.mkdir(parents=True, exist_ok=True)
    src = SOURCE_DIR / TEST_EPISODE
    subprocess.run([
        "ffmpeg", "-y", "-i", str(src),
        "-ss", "60", "-t", "5",
        "-ac", "1", "-ar", "24000", str(ref_clip),
    ], capture_output=True, check=True)
    return ref_clip


def main():
    logger.info("=" * 60)
    logger.info("FAIL-FAST PIPELINE TEST")
    logger.info("1 episode, 1 minute, 1 epoch — validating everything works")
    logger.info("=" * 60)

    TEST_DIR.mkdir(parents=True, exist_ok=True)
    total_start = time.time()

    # Step 1: Extract
    logger.info("\n=== STEP 1/6: Extract segment ===")
    segment = step_extract()

    # Step 2: Demucs
    logger.info("\n=== STEP 2/6: Demucs vocal separation ===")
    vocals = step_demucs(segment)

    # Step 3: Transcribe (use raw segment for accuracy)
    logger.info("\n=== STEP 3/6: Whisper transcription ===")
    transcript = step_transcribe(segment)

    # Step 4: Chunk (use vocals for audio)
    logger.info("\n=== STEP 4/6: Create training chunks ===")
    ref_clip = ensure_ref_clip()
    chunks = step_chunk(vocals, transcript)
    if not chunks:
        logger.error("No chunks created! Check transcript alignment.")
        sys.exit(1)
    jsonl = step_write_jsonl(chunks, ref_clip)

    # Step 5: Tokenize
    logger.info("\n=== STEP 5/6: Qwen3-TTS tokenization ===")
    tokenized = step_tokenize(jsonl)

    # Step 6: 1-epoch training
    logger.info("\n=== STEP 6/6: 1-epoch training validation ===")
    report = step_train_1epoch(tokenized)

    total_elapsed = time.time() - total_start
    logger.info("\n" + "=" * 60)
    logger.info("FAIL-FAST TEST COMPLETE in %.1f minutes", total_elapsed / 60)
    logger.info("All checks passed — safe to proceed with full run")
    logger.info("=" * 60)

    # Save report
    report["total_elapsed_s"] = round(total_elapsed, 1)
    report["num_chunks"] = len(chunks)
    with open(TEST_DIR / "report.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
