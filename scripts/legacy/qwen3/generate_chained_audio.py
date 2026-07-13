"""Generate multi-chunk chained audio with auto-conditioning.

The production pipeline: split script into chunks, generate each with ICL
using the previous chunk's audio as ref_audio context. This tests:
1. Transition smoothness between chunks
2. Style variation within a single long clip
3. Voice consistency across chunks
4. Auto-conditioning chain quality

Usage:
    uv run python scripts/generate_chained_audio.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).parent.parent
CHECKPOINT = REPO_ROOT / "output/dan_carlin_fullsft_icl/checkpoint-epoch-0"
REF_AUDIO = REPO_ROOT / "data/dan_carlin_ref/clip_56_200s_15s.wav"
OUTPUT_DIR = REPO_ROOT / "output/chained_test"

# Transcript of the 15s reference clip
REF_TEXT = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)

# Multi-chunk script with deliberate tonal shifts.
# Each chunk is ~15-25 words to match training data (mean=21, max=61 words,
# targeting 8-15s audio per chunk at 150wpm).
SCRIPT_CHUNKS = [
    # --- Calm exposition ---
    {"name": "01_calm_a", "style": "calm",
     "text": "Let me set the scene for you. It's the summer of 1683, and the Ottoman Empire is at the peak of its power."},
    {"name": "02_calm_b", "style": "calm",
     "text": "Sultan Mehmed the Fourth has assembled the largest army Europe has seen in centuries. Two hundred thousand men, marching west."},
    {"name": "03_calm_c", "style": "calm",
     "text": "They have one target in mind. Vienna. The gateway to Western Europe. And nothing is going to stop them."},
    # --- Building tension ---
    {"name": "04_build_a", "style": "building",
     "text": "Now think about what that means for the people inside those walls. The Habsburg Emperor has already fled the city."},
    {"name": "05_build_b", "style": "building",
     "text": "The garrison is outnumbered ten to one. And every day, the Ottoman sappers are digging closer. Tunneling under the fortifications."},
    {"name": "06_build_c", "style": "building",
     "text": "The defenders can hear them digging beneath their feet. Can you imagine that? Lying awake at night, listening to the sound of your own doom."},
    # --- Intense climax ---
    {"name": "07_intense_a", "style": "intense",
     "text": "And then, on September 12th, it happens. The relief army arrives. Twenty thousand Polish cavalry charging down from the heights."},
    {"name": "08_intense_b", "style": "intense",
     "text": "The ground is shaking. The Ottoman lines are breaking. Everything Kara Mustafa built, everything he planned for, gone. Just like that."},
    # --- Reflective ---
    {"name": "09_reflect_a", "style": "reflective",
     "text": "And here's the part that gets me every time. This single battle outside the walls of Vienna changes everything."},
    {"name": "10_reflect_b", "style": "reflective",
     "text": "The Ottoman Empire never recovers. The balance of power shifts permanently. And most of the people involved had no idea what they'd just done."},
    # --- Direct question ---
    {"name": "11_question", "style": "question",
     "text": "So I have to ask you. If you were standing on those walls, starving, exhausted, would you have held on? Would you have believed help was coming?"},
]


def generate_chained(use_crossfade: bool = True, crossfade_ms: int = 200):
    """Generate audio chunks with auto-conditioning chain."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {CHECKPOINT}")
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        str(CHECKPOINT), device_map="xpu:0", dtype=torch.bfloat16
    )
    print("Model loaded")

    # Start with the Dan Carlin reference as first context
    current_ref_audio = str(REF_AUDIO)
    current_ref_text = REF_TEXT

    chunk_wavs = []
    chunk_meta = []
    boundary_times = []
    cumulative_duration = 0.0

    for i, chunk in enumerate(SCRIPT_CHUNKS):
        print(f"\n--- Chunk {i+1}/{len(SCRIPT_CHUNKS)}: {chunk['name']} ({chunk['style']}) ---")
        print(f"  Ref audio: {'reference clip' if i == 0 else f'chunk {i} output'}")
        print(f"  Text: {chunk['text'][:80]}...")

        chunk_path = OUTPUT_DIR / f"{chunk['name']}.wav"

        if not chunk_path.exists():
            start = time.time()
            wavs, sr = model.generate_voice_clone(
                text=chunk["text"],
                language="English",
                ref_audio=current_ref_audio,
                ref_text=current_ref_text,
                x_vector_only_mode=False,
                max_new_tokens=min(int(len(chunk["text"]) * 2.5), 200),  # ~15s max at 12Hz
            )
            elapsed = time.time() - start
            sf.write(str(chunk_path), wavs[0], sr)
            dur = len(wavs[0]) / sr
            print(f"  Generated: {dur:.1f}s in {elapsed:.1f}s (RTF={elapsed/dur:.2f})")
        else:
            data, sr = sf.read(str(chunk_path))
            dur = len(data) / sr
            print(f"  Already exists: {dur:.1f}s")

        # Load the chunk for concatenation
        data, sr = sf.read(str(chunk_path))
        chunk_wavs.append(data)

        chunk_meta.append({
            "name": chunk["name"],
            "style": chunk["style"],
            "duration": round(dur, 2),
            "text_len": len(chunk["text"]),
        })

        # Track boundary times for transition analysis
        if i > 0:
            boundary_times.append(cumulative_duration)
        cumulative_duration += dur

        # Update ref for next chunk: use THIS chunk's audio + text as context
        current_ref_audio = str(chunk_path)
        # Use last ~50 words as ref_text for next chunk
        words = chunk["text"].split()
        current_ref_text = " ".join(words[-50:]) if len(words) > 50 else chunk["text"]

    del model
    torch.xpu.empty_cache()

    # Concatenate chunks
    print(f"\n--- Concatenating {len(chunk_wavs)} chunks ---")

    if use_crossfade and crossfade_ms > 0:
        # Overlap crossfade
        crossfade_samples = int(crossfade_ms / 1000 * sr)
        full_audio = chunk_wavs[0].copy()
        for i in range(1, len(chunk_wavs)):
            overlap = min(crossfade_samples, len(full_audio), len(chunk_wavs[i]))
            # Fade out end of previous
            fade_out = np.linspace(1.0, 0.0, overlap)
            # Fade in start of next
            fade_in = np.linspace(0.0, 1.0, overlap)
            # Crossfade
            full_audio[-overlap:] = (
                full_audio[-overlap:] * fade_out + chunk_wavs[i][:overlap] * fade_in
            )
            full_audio = np.concatenate([full_audio, chunk_wavs[i][overlap:]])
        concat_path = OUTPUT_DIR / "full_chained_crossfade.wav"
    else:
        full_audio = np.concatenate(chunk_wavs)
        concat_path = OUTPUT_DIR / "full_chained_hard.wav"

    sf.write(str(concat_path), full_audio, sr)
    total_dur = len(full_audio) / sr
    print(f"  Output: {concat_path} ({total_dur:.1f}s)")

    # Also save hard concatenation for comparison
    if use_crossfade:
        hard_audio = np.concatenate(chunk_wavs)
        hard_path = OUTPUT_DIR / "full_chained_hard.wav"
        sf.write(str(hard_path), hard_audio, sr)
        print(f"  Hard concat: {hard_path} ({len(hard_audio)/sr:.1f}s)")

    # Run transition smoothness analysis
    print(f"\n--- Transition Analysis ---")
    print(f"  Boundary times: {boundary_times}")

    from audio_commons.evaluation.transition_smoothness import measure_boundary_smoothness

    for label, path in [("crossfade", concat_path), ("hard", hard_path if use_crossfade else concat_path)]:
        metrics = measure_boundary_smoothness(path, boundary_times)
        print(f"\n  [{label}]")
        print(f"  Avg MCD at boundaries: {metrics.avg_mcd_boundary}")
        print(f"  Avg MCD mid-chunk:     {metrics.avg_mcd_midchunk}")
        print(f"  MCD ratio:             {metrics.mcd_ratio} (1.0=seamless, >1.5=jarring)")
        print(f"  Avg F0 jump:           {metrics.avg_f0_jump} Hz")
        print(f"  Avg energy jump:       {metrics.avg_energy_jump} dB")

        for b in metrics.boundaries:
            print(f"    @{b.time_s:.1f}s: MCD={b.mcd:.3f}, F0={b.f0_jump_hz:.1f}Hz, E={b.energy_jump_db:.2f}dB")

    # Run expressiveness analysis per chunk
    print(f"\n--- Per-Chunk Expressiveness ---")
    from audio_commons.evaluation.wavlm_similarity import compute_wavlm_similarity

    for i, chunk in enumerate(SCRIPT_CHUNKS):
        chunk_path = OUTPUT_DIR / f"{chunk['name']}.wav"
        wavlm = compute_wavlm_similarity(REF_AUDIO, chunk_path, device="cpu")
        print(f"  {chunk['name']}: WavLM={wavlm:.3f}")

    # Save metadata
    meta_path = OUTPUT_DIR / "generation_meta.json"
    with open(meta_path, "w") as f:
        json.dump({
            "checkpoint": str(CHECKPOINT),
            "chunks": chunk_meta,
            "boundary_times": boundary_times,
            "total_duration": round(total_dur, 2),
            "crossfade_ms": crossfade_ms,
        }, f, indent=2)

    print(f"\n{'='*60}")
    print(f"DONE — Listen to these files:")
    print(f"  Full (crossfade): {concat_path}")
    if use_crossfade:
        print(f"  Full (hard):      {hard_path}")
    print(f"  Individual chunks: {OUTPUT_DIR}/01_*.wav through 05_*.wav")
    print(f"  Total duration:    {total_dur:.1f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    generate_chained()
