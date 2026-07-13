"""A/B Comparison: generate audio from real training data, compare with original.

Uses chunks 105-125 from Episode 04 "Romancing the Tribes" — 21 chunks with
style transitions (NARRATIVE → DRAMATIC → INTENSE → NARRATIVE).

Generates each chunk with chained auto-conditioning (previous chunk output as
ICL context), extracts original audio from the source episode, then produces
both for direct A/B listening.

Usage:
    uv run python scripts/generate_ab_comparison.py
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).parent.parent
CHECKPOINT = REPO_ROOT / "output/dan_carlin_fullsft_icl/checkpoint-epoch-2"
REF_AUDIO = REPO_ROOT / "data/dan_carlin_ref/clip_56_200s_15s.wav"
TRAIN_JSONL = REPO_ROOT / "data/dan_carlin_training/train_icl.jsonl"
STYLE_LABELS = REPO_ROOT / "data/dan_carlin_training/style_labels.json"
OUTPUT_DIR = REPO_ROOT / "output/ab_comparison"

# Source episode for original audio extraction
EPISODE_PATH = Path("/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS/04-romancing-the-tribes.opus")

# Transcript of the 15s reference clip
REF_TEXT = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)

# Chunk range to generate (inclusive)
CHUNK_START = 105
CHUNK_END = 125
CROSSFADE_MS = 200

# Episode segment containing chunks 105-125 (found via Whisper alignment).
# Chunk 104 ends / chunk 105 starts at ~249s, chunk 125 ends at ~445s.
# We extract 240-450s with buffer for Whisper alignment.
EPISODE_EXTRACT_START = 240
EPISODE_EXTRACT_DURATION = 220


def load_chunk_data() -> list[dict]:
    """Load text and metadata for chunks 105-125 from training JSONL."""
    with open(TRAIN_JSONL) as f:
        all_lines = [json.loads(line) for line in f]

    with open(STYLE_LABELS) as f:
        styles = json.load(f)["labels"]

    chunks = []
    for idx in range(CHUNK_START, CHUNK_END + 1):
        item = all_lines[idx]
        audio_key = f"podcast_ai/data/dan_carlin_training/chunks/chunk_{idx:04d}.wav"
        style = styles.get(audio_key, {}).get("style", "UNKNOWN")
        chunks.append({
            "idx": idx,
            "text": item["text"],
            "ref_text": item.get("ref_text", ""),
            "style": style,
        })
    return chunks


def extract_originals_from_episode(chunks: list[dict]) -> tuple[list[np.ndarray], int]:
    """Extract per-chunk original audio from the source episode using Whisper alignment.

    The chunk wav files on disk and JSONL audio_codes are mismatched with the text
    (data pipeline issue). We go back to the source episode and use Whisper word
    timestamps to find the exact segment for each chunk's text.
    """
    import whisper

    # Step 1: Extract the relevant segment from the episode
    segment_path = OUTPUT_DIR / "episode_segment.wav"
    if not segment_path.exists():
        print(f"Extracting episode segment ({EPISODE_EXTRACT_START}s-{EPISODE_EXTRACT_START + EPISODE_EXTRACT_DURATION}s)...")
        subprocess.run([
            "ffmpeg", "-y",
            "-ss", str(EPISODE_EXTRACT_START),
            "-t", str(EPISODE_EXTRACT_DURATION),
            "-i", str(EPISODE_PATH),
            "-ar", "24000", "-ac", "1",
            str(segment_path),
        ], capture_output=True, check=True)

    # Step 2: Transcribe with word-level timestamps
    print("Transcribing segment with word timestamps...")
    wh = whisper.load_model("base", device="cpu")
    result = wh.transcribe(str(segment_path), language="en", word_timestamps=True)
    del wh

    # Build flat word list with absolute timestamps
    words = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            words.append({
                "word": w["word"].strip().lower(),
                "start": w["start"],  # relative to segment_path
                "end": w["end"],
            })

    # Step 3: For each chunk, find matching word span in the transcript
    print("Aligning chunk boundaries...")
    segment_data, sr = sf.read(str(segment_path))
    original_wavs = []

    for c in chunks:
        chunk_words = c["text"].lower().split()
        # Find the first word of this chunk in the word list
        first_word = chunk_words[0]
        last_word = chunk_words[-1].rstrip(".,!?;:")

        best_start_idx = None
        best_score = -1

        for wi in range(len(words)):
            if first_word not in words[wi]["word"]:
                continue
            # Try matching from this position
            score = 0
            for ci, cw in enumerate(chunk_words):
                if wi + ci >= len(words):
                    break
                cw_clean = cw.rstrip(".,!?;:'\"")
                ww_clean = words[wi + ci]["word"].rstrip(".,!?;:'\"")
                if cw_clean == ww_clean:
                    score += 1
                elif cw_clean in ww_clean or ww_clean in cw_clean:
                    score += 0.5
            if score > best_score:
                best_score = score
                best_start_idx = wi

        if best_start_idx is None:
            print(f"  WARNING: Could not align chunk_{c['idx']:04d}: {c['text'][:60]}...")
            # Use 0-length placeholder
            original_wavs.append(np.zeros(1, dtype=np.float32))
            continue

        # Find the end word
        n_words = len(chunk_words)
        end_idx = min(best_start_idx + n_words - 1, len(words) - 1)

        start_s = words[best_start_idx]["start"]
        end_s = words[end_idx]["end"]

        # Add small padding
        start_s = max(0, start_s - 0.05)
        end_s = min(len(segment_data) / sr, end_s + 0.05)

        start_sample = int(start_s * sr)
        end_sample = int(end_s * sr)
        chunk_audio = segment_data[start_sample:end_sample]
        original_wavs.append(chunk_audio)

        dur = len(chunk_audio) / sr
        match_pct = best_score / len(chunk_words) * 100
        print(f"  chunk_{c['idx']:04d} [{c['style']:>9s}]: {dur:.1f}s @{EPISODE_EXTRACT_START + start_s:.1f}s (match={match_pct:.0f}%) — {c['text'][:60]}...")

    return original_wavs, sr


def crossfade_concat(wavs: list[np.ndarray], sr: int, crossfade_ms: int) -> np.ndarray:
    """Concatenate audio arrays with crossfade overlap."""
    if not wavs:
        return np.array([])
    if crossfade_ms <= 0:
        return np.concatenate(wavs)

    crossfade_samples = int(crossfade_ms / 1000 * sr)
    result = wavs[0].copy()
    for i in range(1, len(wavs)):
        overlap = min(crossfade_samples, len(result), len(wavs[i]))
        fade_out = np.linspace(1.0, 0.0, overlap)
        fade_in = np.linspace(0.0, 1.0, overlap)
        result[-overlap:] = result[-overlap:] * fade_out + wavs[i][:overlap] * fade_in
        result = np.concatenate([result, wavs[i][overlap:]])
    return result


def generate_ab():
    """Generate A/B comparison audio."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunk_data()

    print(f"A/B Comparison: chunks {CHUNK_START}-{CHUNK_END} ({len(chunks)} chunks)")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Styles: {' → '.join(c['style'] for c in chunks)}")
    print()

    # --- Part 1: Extract originals from source episode ---
    print("=== Extracting original audio from source episode ===")
    original_wavs, sr = extract_originals_from_episode(chunks)

    # Save individual original chunks
    for c, wav in zip(chunks, original_wavs):
        orig_path = OUTPUT_DIR / f"orig_chunk_{c['idx']:04d}.wav"
        sf.write(str(orig_path), wav, sr)

    original_concat = crossfade_concat(original_wavs, sr, CROSSFADE_MS)
    original_path = OUTPUT_DIR / "original.wav"
    sf.write(str(original_path), original_concat, sr)
    orig_dur = len(original_concat) / sr
    print(f"\nOriginal total: {orig_dur:.1f}s → {original_path}")

    # --- Part 2: Generate with trained model ---
    print(f"\n=== Generating with trained model ===")
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        str(CHECKPOINT), device_map="xpu:0", dtype=torch.bfloat16
    )
    print("Model loaded\n")

    # First chunk uses the Dan Carlin reference clip as ICL context
    # (matching production pipeline — no dependency on mismatched chunk wavs)
    current_ref_audio = str(REF_AUDIO)
    current_ref_text = REF_TEXT

    generated_wavs = []
    gen_meta = []
    total_gen_time = 0

    for i, c in enumerate(chunks):
        chunk_path = OUTPUT_DIR / f"gen_chunk_{c['idx']:04d}.wav"
        print(f"  [{i+1}/{len(chunks)}] chunk_{c['idx']:04d} [{c['style']:>9s}]", end="", flush=True)

        if not chunk_path.exists():
            start = time.time()
            wavs, gen_sr = model.generate_voice_clone(
                text=c["text"],
                language="English",
                ref_audio=current_ref_audio,
                ref_text=current_ref_text,
                x_vector_only_mode=False,
                max_new_tokens=min(int(len(c["text"]) * 2.5), 200),
                temperature=1.0,
                subtalker_temperature=1.2,
            )
            elapsed = time.time() - start
            total_gen_time += elapsed
            sf.write(str(chunk_path), wavs[0], gen_sr)
            dur = len(wavs[0]) / gen_sr
            print(f" — {dur:.1f}s in {elapsed:.1f}s (RTF={elapsed/dur:.2f})")
        else:
            data, gen_sr = sf.read(str(chunk_path))
            dur = len(data) / gen_sr
            print(f" — {dur:.1f}s (cached)")

        data, gen_sr = sf.read(str(chunk_path))
        generated_wavs.append(data)
        gen_meta.append({
            "idx": c["idx"],
            "style": c["style"],
            "text": c["text"],
            "duration": round(len(data) / gen_sr, 2),
        })

        # Chain: use this chunk's output as next chunk's ICL context
        current_ref_audio = str(chunk_path)
        current_ref_text = c["text"]

    del model
    torch.xpu.empty_cache()

    # Concatenate generated
    generated_concat = crossfade_concat(generated_wavs, gen_sr, CROSSFADE_MS)
    generated_path = OUTPUT_DIR / "generated.wav"
    sf.write(str(generated_path), generated_concat, gen_sr)
    gen_dur = len(generated_concat) / gen_sr
    print(f"\nGenerated total: {gen_dur:.1f}s → {generated_path}")
    print(f"Generation time: {total_gen_time:.0f}s ({total_gen_time/60:.1f} min)")

    # --- Part 3: Evaluation ---
    print(f"\n=== Evaluation ===")
    from audio_commons.evaluation.wavlm_similarity import compute_wavlm_similarity

    print("\nPer-chunk WavLM similarity (gen vs original):")
    wavlm_scores = []
    for i, c in enumerate(chunks):
        gen_path = OUTPUT_DIR / f"gen_chunk_{c['idx']:04d}.wav"
        orig_path = OUTPUT_DIR / f"orig_chunk_{c['idx']:04d}.wav"
        sim = compute_wavlm_similarity(orig_path, gen_path, device="cpu")
        wavlm_scores.append(sim)
        print(f"  chunk_{c['idx']:04d} [{c['style']:>9s}]: WavLM={sim:.3f}")

    avg_wavlm = sum(wavlm_scores) / len(wavlm_scores)
    print(f"\n  Average WavLM (gen vs original): {avg_wavlm:.3f}")

    ref_sim = compute_wavlm_similarity(REF_AUDIO, generated_path, device="cpu")
    print(f"  WavLM (generated vs ref clip):   {ref_sim:.3f}")

    # Transition smoothness
    print("\nTransition analysis (generated):")
    boundary_times = []
    cumulative = 0.0
    for i, data in enumerate(generated_wavs):
        if i > 0:
            boundary_times.append(cumulative)
        cumulative += len(data) / gen_sr

    try:
        from audio_commons.evaluation.transition_smoothness import measure_boundary_smoothness
        metrics = measure_boundary_smoothness(generated_path, boundary_times)
        print(f"  MCD ratio: {metrics.mcd_ratio} (1.0=seamless, >1.5=jarring)")
        print(f"  Avg F0 jump: {metrics.avg_f0_jump} Hz")
        print(f"  Avg energy jump: {metrics.avg_energy_jump} dB")
    except Exception as e:
        print(f"  Transition analysis failed: {e}")

    # Save metadata
    meta = {
        "checkpoint": str(CHECKPOINT),
        "chunk_range": [CHUNK_START, CHUNK_END],
        "n_chunks": len(chunks),
        "original_duration": round(orig_dur, 2),
        "generated_duration": round(gen_dur, 2),
        "generation_time_s": round(total_gen_time, 1),
        "crossfade_ms": CROSSFADE_MS,
        "avg_wavlm_vs_original": round(avg_wavlm, 3),
        "wavlm_vs_ref": round(ref_sim, 3),
        "chunks": gen_meta,
    }
    meta_path = OUTPUT_DIR / "ab_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'='*60}")
    print(f"A/B COMPARISON READY")
    print(f"{'='*60}")
    print(f"  Original:  {original_path} ({orig_dur:.1f}s)")
    print(f"  Generated: {generated_path} ({gen_dur:.1f}s)")
    print(f"  Metadata:  {meta_path}")
    print(f"  Individual: {OUTPUT_DIR}/gen_chunk_*.wav & orig_chunk_*.wav")
    print(f"\nListen to both and compare!")
    print(f"{'='*60}")


if __name__ == "__main__":
    generate_ab()
