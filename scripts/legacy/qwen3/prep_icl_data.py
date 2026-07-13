"""Prepare ICL (In-Context Learning) training data for context-conditioned fine-tuning.

Pairs each training chunk with its preceding chunk from the same episode,
so the model learns to generate audio conditioned on preceding context
(the VALL-E training paradigm applied to Qwen3-TTS fine-tuning).

Input: train_with_codes_v4.jsonl (1944 chunks with aligned audio_codes)
Output: train_icl.jsonl with additional ref_text + ref_audio_codes per sample

For the first chunk of each episode (no predecessor), uses the Dan Carlin
reference clip as context.

Run: cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/prep_icl_data.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("podcast_ai/data/dan_carlin_training")
REF_DIR = Path("podcast_ai/data/dan_carlin_ref")

# Transcript of the 15s reference clip (clip_56_200s_15s.wav = style_ref_calm.wav)
REF_CLIP_TRANSCRIPT = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. "
    "These are human touches that flesh out these historical figures. "
    "When you begin to get this sort of"
)


def load_episode_boundaries(path: Path) -> list[dict]:
    """Load episode boundary mapping (first_chunk/last_chunk per episode)."""
    with open(path) as f:
        return json.load(f)


def build_chunk_to_episode(boundaries: list[dict]) -> dict[int, str]:
    """Map chunk index → episode name."""
    mapping = {}
    for eb in boundaries:
        for i in range(eb["first_chunk"], eb["last_chunk"] + 1):
            mapping[i] = eb["episode"]
    return mapping


def build_episode_first_chunks(boundaries: list[dict]) -> set[int]:
    """Get the set of chunk indices that are first in their episode."""
    return {eb["first_chunk"] for eb in boundaries}


def extract_ref_clip_codes(device: str) -> list[list[int]]:
    """Extract audio codes from the Dan Carlin reference clip using Qwen3-TTS tokenizer."""
    ref_clip = str(REF_DIR / "clip_56_200s_15s.wav")
    logger.info("Tokenizing ref clip: %s", ref_clip)

    from qwen_tts import Qwen3TTSTokenizer

    tokenizer = Qwen3TTSTokenizer.from_pretrained(
        "Qwen/Qwen3-TTS-Tokenizer-12Hz",
        device_map=device,
    )
    enc = tokenizer.encode([ref_clip])
    codes = enc.audio_codes[0].cpu().tolist()  # (T, 16)
    logger.info("Ref clip codes: %d frames x %d groups", len(codes), len(codes[0]))
    return codes


def main():
    parser = argparse.ArgumentParser(description="Prepare ICL training data")
    parser.add_argument(
        "--input_jsonl", type=str,
        default=str(DATA_DIR / "train_with_codes_v4.jsonl"),
    )
    parser.add_argument(
        "--output_jsonl", type=str,
        default=str(DATA_DIR / "train_icl.jsonl"),
    )
    parser.add_argument(
        "--boundaries", type=str,
        default=str(DATA_DIR / "episode_boundaries.json"),
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device for tokenizer (only needed if ref clip codes not cached)",
    )
    parser.add_argument(
        "--ref_codes_cache", type=str,
        default=str(REF_DIR / "clip_56_200s_15s_codes.json"),
        help="Cache file for ref clip audio codes",
    )
    parser.add_argument(
        "--max_ref_frames", type=int, default=180,
        help="Max ref audio frames (~15s at 12Hz = 180 frames). Truncate longer contexts.",
    )
    args = parser.parse_args()

    # Load episode boundaries
    boundaries = load_episode_boundaries(Path(args.boundaries))
    first_chunks = build_episode_first_chunks(boundaries)
    chunk_to_episode = build_chunk_to_episode(boundaries)
    logger.info("Loaded %d episode boundaries, %d first-chunks", len(boundaries), len(first_chunks))

    # Load or extract ref clip codes
    cache_path = Path(args.ref_codes_cache)
    if cache_path.exists():
        with open(cache_path) as f:
            ref_clip_codes = json.load(f)
        logger.info("Loaded cached ref clip codes: %d frames", len(ref_clip_codes))
    else:
        ref_clip_codes = extract_ref_clip_codes(args.device)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(ref_clip_codes, f)
        logger.info("Cached ref clip codes to %s", cache_path)

    # Load training data
    with open(args.input_jsonl) as f:
        data = [json.loads(line) for line in f]
    logger.info("Loaded %d training samples", len(data))

    # Build ICL pairs
    output = []
    stats = {"first_chunk": 0, "paired": 0, "skipped": 0}

    for idx, item in enumerate(data):
        # Extract chunk number from path
        chunk_num = int(Path(item["audio"]).stem.split("_")[1])

        if chunk_num not in chunk_to_episode:
            logger.warning("Chunk %d not in episode mapping — skipping", chunk_num)
            stats["skipped"] += 1
            continue

        if chunk_num in first_chunks:
            # First chunk of episode — use ref clip as context
            ref_text = REF_CLIP_TRANSCRIPT
            ref_audio_codes = ref_clip_codes
            stats["first_chunk"] += 1
        else:
            # Use preceding chunk as context
            prev_idx = idx - 1
            prev_item = data[prev_idx]
            prev_chunk_num = int(Path(prev_item["audio"]).stem.split("_")[1])

            # Verify predecessor is from same episode
            if chunk_to_episode.get(prev_chunk_num) != chunk_to_episode[chunk_num]:
                logger.warning(
                    "Chunk %d predecessor %d is from different episode — using ref clip",
                    chunk_num, prev_chunk_num,
                )
                ref_text = REF_CLIP_TRANSCRIPT
                ref_audio_codes = ref_clip_codes
                stats["first_chunk"] += 1
            else:
                ref_text = prev_item["text"]
                ref_audio_codes = prev_item["audio_codes"]
                stats["paired"] += 1

        # Truncate ref codes if too long
        if len(ref_audio_codes) > args.max_ref_frames:
            ref_audio_codes = ref_audio_codes[-args.max_ref_frames:]

        output.append({
            "audio": item["audio"],
            "text": item["text"],
            "ref_audio": item["ref_audio"],
            "audio_codes": item["audio_codes"],
            "ref_text": ref_text,
            "ref_audio_codes": ref_audio_codes,
        })

    # Write output
    with open(args.output_jsonl, "w") as f:
        for entry in output:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info("Wrote %d ICL samples to %s", len(output), args.output_jsonl)
    logger.info(
        "Stats: %d first-chunk (ref clip), %d paired (predecessor), %d skipped",
        stats["first_chunk"], stats["paired"], stats["skipped"],
    )

    # Sanity check
    sample = output[0]
    logger.info("Sample 0: text=%d chars, audio_codes=%dx%d, ref_text=%d chars, ref_codes=%dx%d",
                len(sample["text"]), len(sample["audio_codes"]), len(sample["audio_codes"][0]),
                len(sample["ref_text"]), len(sample["ref_audio_codes"]), len(sample["ref_audio_codes"][0]))


if __name__ == "__main__":
    main()
