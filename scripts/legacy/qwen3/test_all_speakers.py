"""Test all Qwen3-TTS CustomVoice speakers to find the best narrator voice.

Phase 1: Single sentence with all 9 speakers (fail-fast, ~1 min each)
Phase 2: Full benchmark passage with top speakers

Run: /home/ff235/dev/suroor_ai/.venv/bin/python scripts/test_all_speakers.py
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/speaker_comparison")
STATE_FILE = OUTPUT_DIR / "state.json"

SHORT_TEXT = (
    "Now imagine you're a Roman legionary, standing on the banks of the Thames "
    "in 43 AD. You've marched from the coast, and you're looking at this river "
    "crossing and thinking — this is it. This is where we build."
)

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
        props = torch.xpu.get_device_properties(0)
        logger.info("XPU: %s, %.1f GB", props.name, props.total_memory / 1e9)
    else:
        device = "cpu"
    state["device"] = device

    # Load model
    logger.info("Loading CustomVoice model...")
    start = time.time()
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device_map=device,
        dtype=torch.bfloat16 if device != "cpu" else torch.float32,
    )
    logger.info("Loaded in %.1fs", time.time() - start)

    speakers = model.get_supported_speakers()
    logger.info("Speakers: %s", speakers)
    state["speakers"] = speakers
    save_state(state)

    # Phase 1: Short text with all speakers
    logger.info("=== Phase 1: All speakers, short text ===")
    phase1_results = {}

    for speaker in speakers:
        test_key = f"phase1_{speaker}"
        if test_key in state["tests_completed"]:
            logger.info("Skipping %s (done)", speaker)
            if test_key in state:
                phase1_results[speaker] = state[test_key]
            continue

        output_path = OUTPUT_DIR / f"short_{speaker}.wav"
        logger.info("Generating: %s", speaker)

        start = time.time()
        try:
            wavs, sr = model.generate_custom_voice(
                text=SHORT_TEXT,
                language="English",
                speaker=speaker,
            )
            elapsed = time.time() - start
            audio = wavs[0]
            sf.write(str(output_path), audio, sr)

            duration = len(audio) / sr
            result = {
                "audio_path": str(output_path),
                "audio_duration_s": round(duration, 2),
                "generation_time_s": round(elapsed, 2),
                "chars_per_sec": round(len(SHORT_TEXT) / elapsed, 1),
            }
            phase1_results[speaker] = result
            state[test_key] = result
            state["tests_completed"].append(test_key)
            save_state(state)
            logger.info("  %s: %.1fs audio in %.1fs", speaker, duration, elapsed)

        except Exception as e:
            logger.error("  %s FAILED: %s", speaker, e)
            state[test_key] = {"error": str(e)}
            state["tests_completed"].append(test_key)
            save_state(state)

    # Phase 2: Full benchmark with all successfully generated speakers
    logger.info("=== Phase 2: Full benchmark passage ===")
    successful_speakers = [
        s for s in speakers
        if f"phase1_{s}" in state and "error" not in state.get(f"phase1_{s}", {})
    ]
    logger.info("Running benchmark for %d speakers: %s", len(successful_speakers),
                successful_speakers)

    for speaker in successful_speakers:
        test_key = f"phase2_{speaker}"
        if test_key in state["tests_completed"]:
            logger.info("Skipping %s benchmark (done)", speaker)
            continue

        output_path = OUTPUT_DIR / f"benchmark_{speaker}.wav"
        logger.info("Benchmark: %s (%d chars)", speaker, len(BENCHMARK_TEXT))

        start = time.time()
        try:
            wavs, sr = model.generate_custom_voice(
                text=BENCHMARK_TEXT,
                language="English",
                speaker=speaker,
            )
            elapsed = time.time() - start
            audio = wavs[0]
            sf.write(str(output_path), audio, sr)

            duration = len(audio) / sr
            result = {
                "audio_path": str(output_path),
                "audio_duration_s": round(duration, 2),
                "generation_time_s": round(elapsed, 2),
                "chars_per_sec": round(len(BENCHMARK_TEXT) / elapsed, 1),
            }
            state[test_key] = result
            state["tests_completed"].append(test_key)
            save_state(state)
            logger.info(
                "  %s: %.1fs audio in %.1fs (%.1f cps)",
                speaker, duration, elapsed, result["chars_per_sec"],
            )

        except Exception as e:
            logger.error("  %s benchmark FAILED: %s", speaker, e)
            state[test_key] = {"error": str(e)}
            state["tests_completed"].append(test_key)
            save_state(state)

    # Summary
    state["status"] = "completed"
    save_state(state)
    logger.info("=== Done. Results in %s ===", STATE_FILE)
    logger.info("Audio files in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
