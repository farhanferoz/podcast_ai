"""Voice clone test with real Dan Carlin reference audio on local XPU.

Tests the Base model's ability to clone Dan Carlin's voice from short clips.
Generates the benchmark passage in Dan Carlin's cloned voice.

Run: /home/ff235/dev/suroor_ai/.venv/bin/python scripts/test_dan_carlin_clone.py
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/dan_carlin_clone")
STATE_FILE = OUTPUT_DIR / "state.json"
REF_DIR = Path("data/dan_carlin_ref")

# We don't have the transcript for the reference clips, so use x_vector_only_mode
# which uses only the speaker embedding (timbre) without needing ref_text.
# Quality may be slightly reduced but it works without transcription.

BENCHMARK_TEXT = (
    "Now imagine you're a Roman legionary, standing on the banks of the Thames "
    "in 43 AD. You've marched from the coast, you've fought your way through "
    "hostile territory, and now you're looking at this river crossing and "
    "thinking — this is it. This is where we build. And you have absolutely "
    "no idea what this place will become. "
    "But here's the thing that I find so fascinating — and again, I'm not a "
    "historian, I'm just a fan of history — the Romans didn't pick this spot "
    "by accident. The historian Cassius Dio writes, and I'm paraphrasing here, "
    "that the river was tidal, and there was a point where it narrowed enough "
    "to bridge. That bridge would become London Bridge. That decision, made by "
    "a military engineer two thousand years ago, would determine the fate of "
    "one of the greatest cities in human history. "
    "What would YOU have done? If you were that engineer, standing in the mud, "
    "with hostile Britons on the other side, would you have seen it?"
)

SHORT_TEXT = (
    "Now imagine you're standing on the banks of the Thames in 43 AD. "
    "You've marched from the coast, and this is where we build."
)


def save_state(state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"tests_completed": [], "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def main() -> None:
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    state = load_state()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Device
    if torch.xpu.is_available():
        device = "xpu:0"
        logger.info("XPU: %s", torch.xpu.get_device_properties(0).name)
    else:
        device = "cpu"
    state["device"] = device

    # Find reference clips
    ref_clips = sorted(REF_DIR.glob("*.wav"))
    if not ref_clips:
        logger.error("No reference clips in %s", REF_DIR)
        return
    logger.info("Reference clips: %s", [c.name for c in ref_clips])

    # Load Base model
    logger.info("Loading Qwen3-TTS Base model...")
    start = time.time()
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device_map=device,
        dtype=torch.bfloat16 if device != "cpu" else torch.float32,
    )
    logger.info("Loaded in %.1fs", time.time() - start)

    # Test each reference clip
    tests = []
    for ref_clip in ref_clips:
        # Phase 1: Short text (fail-fast)
        test_key = f"short_{ref_clip.stem}"
        tests.append((test_key, SHORT_TEXT, ref_clip, f"short_{ref_clip.stem}.wav"))

        # Phase 2: Full benchmark (only if short succeeds)
        test_key_full = f"benchmark_{ref_clip.stem}"
        tests.append((test_key_full, BENCHMARK_TEXT, ref_clip, f"benchmark_{ref_clip.stem}.wav"))

    for test_key, text, ref_clip, filename in tests:
        if test_key in state["tests_completed"]:
            logger.info("Skipping %s (done)", test_key)
            continue

        # Skip benchmark if short failed for same clip
        if test_key.startswith("benchmark_"):
            short_key = "short_" + test_key[len("benchmark_"):]
            if short_key in state and "error" in state.get(short_key, {}):
                logger.info("Skipping %s (short test failed)", test_key)
                continue

        output_path = OUTPUT_DIR / filename
        logger.info("=== %s (ref: %s, %d chars) ===", test_key, ref_clip.name, len(text))

        start = time.time()
        try:
            wavs, sr = model.generate_voice_clone(
                text=text,
                language="English",
                ref_audio=str(ref_clip),
                ref_text=None,
                x_vector_only_mode=True,
            )
            elapsed = time.time() - start
            audio = wavs[0]
            sf.write(str(output_path), audio, sr)

            duration = len(audio) / sr
            mem_gb = (
                torch.xpu.max_memory_allocated() / 1e9
                if device.startswith("xpu") else 0
            )

            result = {
                "audio_path": str(output_path),
                "ref_clip": ref_clip.name,
                "audio_duration_s": round(duration, 2),
                "generation_time_s": round(elapsed, 2),
                "chars_per_sec": round(len(text) / elapsed, 1),
                "memory_peak_gb": round(mem_gb, 2),
            }
            state[test_key] = result
            state["tests_completed"].append(test_key)
            save_state(state)
            logger.info(
                "  %.1fs audio in %.1fs (%.1f cps), mem: %.1f GB",
                duration, elapsed, result["chars_per_sec"], mem_gb,
            )

        except Exception as e:
            logger.error("  FAILED: %s", e)
            import traceback
            traceback.print_exc()
            state[test_key] = {"error": str(e), "ref_clip": ref_clip.name}
            state["tests_completed"].append(test_key)
            save_state(state)

    state["status"] = "completed"
    save_state(state)
    logger.info("=== Done. Results: %s ===", STATE_FILE)
    logger.info("Audio files: %s", list(OUTPUT_DIR.glob("*.wav")))


if __name__ == "__main__":
    main()
