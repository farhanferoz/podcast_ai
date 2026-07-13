"""Phase 4.5A — S2-Pro GRPO tag probe for style variation.

Tests whether the BASE S2-Pro model (GRPO-aligned, NO SFT) can produce
audible style variation via inline tags on Dan Carlin voice clone.

This is the critical experiment: all 16 prior style experiments used SFT/LoRA,
which collapses to the mean. S2-Pro's GRPO alignment may preserve the
expressive tails that SFT destroyed.

MEMORY: Unified 30 GB system. This script needs ~22.8 GB peak during loading,
~16.5 GB steady state. Close browsers and non-essential apps before running.

Run:
    cd /home/ff235/dev/fish-speech && .venv/bin/python \
        /home/ff235/dev/podcast_ai/scripts/local/phase45a_s2pro_tag_probe.py
"""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# ── Paths (absolute, per project convention) ──────────────────────────
FISH_DIR   = Path("/home/ff235/dev/fish-speech")
CHECKPOINT = FISH_DIR / "checkpoints" / "s2-pro-int8"
CODEC_PATH = CHECKPOINT / "codec.pth"
REF_AUDIO  = Path("/home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav")
OUT_DIR    = Path("/home/ff235/dev/podcast_ai/output/phase45a")

REF_TEXT = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)

# ── Bronze Age passages (same as Phase 4A/4B for direct comparison) ───
PASSAGES = {
    "p01_calm": (
        "You know, there's a quality to the Late Bronze Age that I find almost "
        "hypnotic to think about. Around 1250 BCE — roughly three thousand years "
        "ago — the eastern Mediterranean wasn't a collection of isolated tribes "
        "scratching in the dirt. It was something far more sophisticated than that. "
        "We're talking about a network of interconnected palace economies, each "
        "dependent on the others, trading copper from Cyprus, tin from distant "
        "Anatolia, grain from Egypt, dyed cloth from Canaan."
    ),
    "p02_dramatic": (
        "And then — suddenly — Ugarit burns. One of the wealthiest port cities "
        "in the ancient world. A place where merchants from Egypt, Cyprus, the "
        "Hittite Empire, and the Aegean all jostled each other in the harbor "
        "markets. A city that had been thriving for centuries. And in a single "
        "night, or perhaps several nights, it is destroyed so completely that it "
        "will not be inhabited again for three thousand years."
    ),
    "p03_transition": (
        "Now here's something that's easy to miss when you read the standard "
        "accounts. The Late Bronze Age collapse didn't happen in a single season. "
        "There's evidence — in pollen cores, in grain storage records from Linear "
        "B tablets, in tree rings — that the eastern Mediterranean had been under "
        "climatic stress for decades before the final catastrophe. Droughts. "
        "Failed harvests. The kind of grinding, multi-year food insecurity that "
        "doesn't make dramatic headlines but quietly hollows out the foundations "
        "of everything built on top of it."
    ),
}

# ── Tag configurations to test ────────────────────────────────────────
TAG_CONFIGS = {
    "notag": {
        "p01_calm":       "",
        "p02_dramatic":   "",
        "p03_transition": "",
    },
    "matched": {
        "p01_calm":       "[calm, measured, analytical narration, steady pacing] ",
        "p02_dramatic":   "[intense, dramatic, gravelly, urgent delivery, rising tension] ",
        "p03_transition": "[reflective, thoughtful opening, building slowly to concern] ",
    },
    "swapped": {
        # Dramatic tag on calm text, calm tag on dramatic text — tests if tags actually control output
        "p01_calm":       "[intense, dramatic, gravelly, urgent delivery, rising tension] ",
        "p02_dramatic":   "[calm, measured, analytical narration, steady pacing] ",
        "p03_transition": "[reflective, thoughtful opening, building slowly to concern] ",
    },
}


def log(msg: str = "") -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def die(msg: str) -> None:
    log(f"FATAL: {msg}")
    sys.exit(1)


def check_memory() -> None:
    """Fail-early if not enough memory for S2-Pro int8."""
    try:
        with open("/proc/meminfo") as f:
            meminfo = {}
            for line in f:
                parts = line.split()
                meminfo[parts[0].rstrip(":")] = int(parts[1])  # kB
        available_gb = meminfo["MemAvailable"] / 1024 / 1024
        total_gb = meminfo["MemTotal"] / 1024 / 1024
        used_gb = total_gb - available_gb
    except Exception:
        log("WARNING: Could not read /proc/meminfo, skipping memory check")
        return

    log(f"Memory: {available_gb:.1f} GB available / {total_gb:.1f} GB total "
        f"({used_gb:.1f} GB used)")

    # S2-Pro int8 steady state: ~16.5 GB total system. Peak loading is higher
    # but temporary (state dicts freed by GC). Linux reclaims buff/cache under
    # pressure, so MemAvailable >= 16 GB is sufficient.
    MIN_AVAILABLE_GB = 16.0
    if available_gb < MIN_AVAILABLE_GB:
        die(
            f"Not enough memory: {available_gb:.1f} GB available, need {MIN_AVAILABLE_GB} GB.\n"
            f"  Currently {used_gb:.1f} GB used.\n"
            f"  Close browsers (Chrome/Brave) and non-essential apps, then retry.\n"
            f"  Tip: check with 'free -h' — buff/cache is reclaimable."
        )
    log("Memory check PASSED")


def main() -> None:
    log("=== Phase 4.5A: S2-Pro GRPO tag probe ===")
    log("Testing BASE model inline tags for Carlin style variation")
    log("")

    # ── Preflight ─────────────────────────────────────────────────────
    if not CHECKPOINT.is_dir():
        die(f"Checkpoint not found: {CHECKPOINT}")
    if not REF_AUDIO.is_file():
        die(f"Reference audio not found: {REF_AUDIO}")

    check_memory()

    os.environ.setdefault("UR_L0_USE_RELAXED_ALLOCATION_LIMITS", "1")

    import torch
    if not torch.xpu.is_available():
        die("torch.xpu not available")

    device = "xpu"
    log(f"XPU: {torch.xpu.get_device_name(0)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────
    log("Loading S2-Pro int8 (this takes ~60s and peaks at ~22 GB)...")
    sys.path.insert(0, str(FISH_DIR))

    from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
    from fish_speech.models.dac.inference import load_model as load_decoder_model
    from fish_speech.inference_engine import TTSInferenceEngine
    from fish_speech.utils.schema import ServeTTSRequest, ServeReferenceAudio

    precision = torch.bfloat16

    t0 = time.time()
    llama_queue = launch_thread_safe_queue(
        checkpoint_path=str(CHECKPOINT),
        device=device,
        precision=precision,
        compile=False,
    )
    log(f"  LLM loaded in {time.time() - t0:.1f}s")

    # Force GC to free temporary loading state dicts
    gc.collect()
    torch.xpu.empty_cache()

    t0 = time.time()
    decoder_model = load_decoder_model(
        config_name="modded_dac_vq",
        checkpoint_path=str(CODEC_PATH),
        device=device,
    )
    log(f"  DAC loaded in {time.time() - t0:.1f}s")

    gc.collect()
    torch.xpu.empty_cache()

    vram_used = torch.xpu.memory_allocated() / 1024**3
    log(f"  VRAM allocated: {vram_used:.1f} GB")

    engine = TTSInferenceEngine(
        llama_queue=llama_queue,
        decoder_model=decoder_model,
        precision=precision,
        compile=False,
    )

    ref_audio_bytes = REF_AUDIO.read_bytes()

    # ── Generate sweep ────────────────────────────────────────────────
    n_total = len(TAG_CONFIGS) * len(PASSAGES)
    log(f"\nGenerating {n_total} audio files into {OUT_DIR}/")
    done = 0
    errors = []
    results = []

    for config_name, tags in TAG_CONFIGS.items():
        log(f"\n  Config: {config_name}")
        for passage_name, passage_text in PASSAGES.items():
            tag_prefix = tags[passage_name]
            tagged_text = tag_prefix + passage_text
            out_name = f"{config_name}_{passage_name}.wav"
            out_path = OUT_DIR / out_name

            log(f"    {out_name} ({len(passage_text.split())} words"
                f"{', tag: ' + tag_prefix.strip() if tag_prefix else ', no tag'})")

            t0 = time.time()
            try:
                request = ServeTTSRequest(
                    text=tagged_text,
                    references=[ServeReferenceAudio(
                        audio=ref_audio_bytes, text=REF_TEXT
                    )],
                    max_new_tokens=2048,
                    chunk_length=200,
                    top_p=0.8,
                    repetition_penalty=1.1,
                    temperature=0.8,
                )

                audio_data = None
                sample_rate = None
                for result in engine.inference(request):
                    if result.code == "final" and result.audio is not None:
                        sample_rate, audio_data = result.audio
                    elif result.code == "error":
                        raise RuntimeError(result.error)

                if audio_data is None:
                    raise RuntimeError("No audio returned")

                dur = len(audio_data) / sample_rate
                sf.write(str(out_path), audio_data, sample_rate)
                done += 1
                elapsed = time.time() - t0
                log(f"      -> {dur:.1f}s audio in {elapsed:.1f}s")
                results.append({
                    "config": config_name, "passage": passage_name,
                    "duration": dur, "gen_time": elapsed,
                    "path": str(out_path),
                })

                # Free audio memory between generations
                del audio_data
                gc.collect()
                torch.xpu.empty_cache()

            except Exception as e:
                errors.append(f"{out_name}: {e}")
                log(f"      ERROR: {e}")

    # ── Summary ───────────────────────────────────────────────────────
    log(f"\n=== Done: {done}/{n_total} generated, {len(errors)} errors ===")
    log(f"Output: {OUT_DIR}/")

    log("\n--- Duration comparison (style signal = duration variance) ---")
    for passage_name in PASSAGES:
        log(f"  {passage_name}:")
        for config_name in TAG_CONFIGS:
            match = [r for r in results
                     if r["config"] == config_name and r["passage"] == passage_name]
            if match:
                log(f"    {config_name:8s}: {match[0]['duration']:.1f}s")

    log("\n--- Human A/B listening guide ---")
    log("Key comparisons for Gate G4.5A:")
    log("")
    log("1. STYLE TEST: Do matched tags produce audibly different deliveries?")
    log(f"   CALM:     {OUT_DIR}/matched_p01_calm.wav")
    log(f"   DRAMATIC: {OUT_DIR}/matched_p02_dramatic.wav")
    log(f"   Listen: do these sound different in pacing, intensity, energy?")
    log("")
    log("2. TAG CONTROL TEST: Do tags actually change output, or is it just noise?")
    log(f"   Calm text + calm tag:     {OUT_DIR}/matched_p01_calm.wav")
    log(f"   Calm text + dramatic tag: {OUT_DIR}/swapped_p01_calm.wav")
    log(f"   If these sound the same → tags have no effect")
    log("")
    log("3. VOICE QUALITY: Compare against CosyVoice2 LoRA Phase 3 outputs")
    log(f"   S2-Pro:     {OUT_DIR}/notag_p02_dramatic.wav")
    log(f"   CosyVoice2: output/phase3_eval_v2/ (if still on disk)")
    log("")
    log("Gate G4.5A: tags produce audible style variation AND voice_sim >= 0.65")


if __name__ == "__main__":
    main()
