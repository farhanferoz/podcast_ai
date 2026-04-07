"""Quick Qwen3-TTS test on local XPU — fail-fast, single sentence first.

Uses CustomVoice model (built-in speakers, no reference audio needed).
For voice cloning test, we'd need the Base model + reference audio.

Run with suroor_ai's XPU torch:
  /home/ff235/dev/suroor_ai/.venv/bin/python scripts/test_qwen3_xpu.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/xpu_test")
STATE_FILE = OUTPUT_DIR / "state.json"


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
    import torch

    state = load_state()
    # Reset if previous run errored
    if state.get("tests_completed") and "single_sentence" not in state["tests_completed"]:
        state = {"tests_completed": [], "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # Step 0: Check device
    logger.info("=== Step 0: Device Check ===")
    if torch.xpu.is_available():
        props = torch.xpu.get_device_properties(0)
        logger.info("XPU: %s, %.1f GB", props.name, props.total_memory / 1e9)
        device = "xpu:0"
    elif torch.cuda.is_available():
        logger.info("CUDA: %s", torch.cuda.get_device_properties(0).name)
        device = "cuda:0"
    else:
        logger.warning("No GPU — using CPU (will be slow)")
        device = "cpu"
    state["device"] = device
    save_state(state)

    # Step 1: Load CustomVoice model (has built-in speakers, no ref audio needed)
    logger.info("=== Step 1: Loading Qwen3-TTS CustomVoice ===")
    start = time.time()
    try:
        from qwen_tts import Qwen3TTSModel

        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            device_map=device,
            dtype=dtype,
        )
        load_time = time.time() - start
        logger.info("Model loaded in %.1fs on %s", load_time, device)

        speakers = model.get_supported_speakers()
        languages = model.get_supported_languages()
        logger.info("Speakers: %s", speakers)
        logger.info("Languages: %s", languages)

        state["model_load_time_s"] = round(load_time, 1)
        state["speakers"] = speakers
        state["languages"] = languages
        save_state(state)
    except Exception as e:
        logger.error("Model load failed: %s", e)
        import traceback
        traceback.print_exc()
        state["error"] = str(e)
        save_state(state)
        sys.exit(1)

    # Step 2: Test sentences (fail-fast: short first, then longer)
    tests = [
        ("single_sentence", "Testing, one two three. This is a voice synthesis test."),
        ("short_paragraph", (
            "Now imagine you're standing on the banks of the Thames in 43 AD. "
            "You've marched from the coast, and you're looking at this river "
            "crossing and thinking — this is it. This is where we build."
        )),
        ("benchmark_passage", (
            "Now imagine you're a Roman legionary, standing on the banks of the Thames "
            "in 43 AD. You've marched from the coast, you've fought your way through "
            "hostile territory, and now you're looking at this river crossing and "
            "thinking — this is it. This is where we build. And you have absolutely "
            "no idea what this place will become. "
            "But here's the thing that I find so fascinating — and again, I'm not a "
            "historian, I'm just a fan of history — the Romans didn't pick this spot "
            "by accident. The historian Cassius Dio writes, and I'm paraphrasing here, "
            "that the river was tidal, and there was a point where it narrowed enough "
            "to bridge. That bridge would become London Bridge."
        )),
    ]

    # Pick a male English speaker
    speaker = "Ethan" if "Ethan" in (state.get("speakers") or []) else speakers[0]
    logger.info("Using speaker: %s", speaker)

    for test_name, text in tests:
        if test_name in state["tests_completed"]:
            logger.info("Test '%s': Skipped (done)", test_name)
            continue

        logger.info("=== Generating: %s (%d chars) ===", test_name, len(text))
        output_path = OUTPUT_DIR / f"{test_name}.wav"

        start = time.time()
        try:
            import soundfile as sf

            wavs, sr = model.generate_custom_voice(
                text=text,
                language="English",
                speaker=speaker,
            )

            elapsed = time.time() - start
            audio = wavs[0]
            sf.write(str(output_path), audio, sr)

            duration = len(audio) / sr
            cps = len(text) / elapsed if elapsed > 0 else 0

            logger.info(
                "Audio: %.1fs, Generated in: %.1fs, Speed: %.0f cps", duration, elapsed, cps
            )

            result = {
                "audio_path": str(output_path),
                "audio_duration_s": round(duration, 2),
                "generation_time_s": round(elapsed, 2),
                "chars_per_sec": round(cps, 1),
                "sample_rate": sr,
                "speaker": speaker,
            }

            if device.startswith("xpu"):
                mem_gb = torch.xpu.max_memory_allocated() / 1e9
                logger.info("XPU memory peak: %.1f GB", mem_gb)
                result["xpu_memory_peak_gb"] = round(mem_gb, 2)

            state[test_name] = result
            state["tests_completed"].append(test_name)
            save_state(state)

        except Exception as e:
            logger.error("FAILED: %s", e)
            import traceback
            traceback.print_exc()
            state[test_name] = {"error": str(e)}
            save_state(state)
            if test_name == "single_sentence":
                logger.error("Single sentence failed — aborting.")
                sys.exit(1)

    logger.info("=== Done. Results: %s ===", STATE_FILE)
    with open(STATE_FILE) as f:
        print(json.dumps(json.load(f), indent=2))


if __name__ == "__main__":
    main()
