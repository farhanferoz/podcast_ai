"""Test Qwen3-TTS voice cloning on local XPU using a public reference audio.

This tests the Base model's voice clone capability — the key feature for
matching Dan Carlin's voice. Uses Qwen's public reference clip as stand-in.

Run: /home/ff235/dev/suroor_ai/.venv/bin/python scripts/test_qwen3_voice_clone.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/xpu_voice_clone")
STATE_FILE = OUTPUT_DIR / "state.json"

# Use existing generated audio as stand-in reference
# (replace with Dan Carlin clip when available)
REF_AUDIO = (
    Path(__file__).parent.parent
    / "notebooks" / "kaggle" / "output" / "xpu_test" / "single_sentence.wav"
)
REF_TEXT = "Testing, one two three. This is a voice synthesis test."

TEST_TEXT = (
    "Now imagine you're a Roman legionary, standing on the banks of the Thames "
    "in 43 AD. You've marched from the coast, and you're looking at this river "
    "crossing and thinking — this is it. This is where we build."
)


def save_state(state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def main() -> None:
    import torch

    state = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "tests_completed": []}

    # Device check
    if torch.xpu.is_available():
        device = "xpu:0"
        props = torch.xpu.get_device_properties(0)
        logger.info("XPU: %s, %.1f GB", props.name, props.total_memory / 1e9)
    elif torch.cuda.is_available():
        device = "cuda:0"
    else:
        device = "cpu"
    state["device"] = device
    save_state(state)

    # Load Base model (voice clone capable)
    logger.info("Loading Qwen3-TTS Base model...")
    start = time.time()
    from qwen_tts import Qwen3TTSModel

    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device_map=device,
        dtype=dtype,
    )
    load_time = time.time() - start
    logger.info("Model loaded in %.1fs", load_time)
    state["model_load_time_s"] = round(load_time, 1)
    save_state(state)

    # Test 1: Voice clone with public reference
    logger.info("Generating voice clone (public ref)...")
    output_path = OUTPUT_DIR / "voice_clone_public_ref.wav"
    start = time.time()

    try:
        import soundfile as sf

        if not REF_AUDIO.exists():
            logger.error("Reference audio not found: %s", REF_AUDIO)
            sys.exit(1)

        wavs, sr = model.generate_voice_clone(
            text=TEST_TEXT,
            language="English",
            ref_audio=str(REF_AUDIO),
            ref_text=REF_TEXT,
        )
        elapsed = time.time() - start
        audio = wavs[0]
        sf.write(str(output_path), audio, sr)

        duration = len(audio) / sr
        cps = len(TEST_TEXT) / elapsed if elapsed > 0 else 0
        mem_gb = torch.xpu.max_memory_allocated() / 1e9 if device.startswith("xpu") else 0

        logger.info("Audio: %.1fs, Gen: %.1fs, Speed: %.1f cps, Mem: %.1f GB",
                     duration, elapsed, cps, mem_gb)

        state["voice_clone_public_ref"] = {
            "audio_path": str(output_path),
            "audio_duration_s": round(duration, 2),
            "generation_time_s": round(elapsed, 2),
            "chars_per_sec": round(cps, 1),
            "sample_rate": sr,
            "memory_peak_gb": round(mem_gb, 2),
        }
        state["tests_completed"].append("voice_clone_public_ref")
        save_state(state)
    except Exception as e:
        logger.error("Voice clone failed: %s", e)
        import traceback
        traceback.print_exc()
        state["voice_clone_public_ref"] = {"error": str(e)}
        save_state(state)
        sys.exit(1)

    logger.info("Done. Listen to: %s", output_path)
    logger.info("Full results: %s", STATE_FILE)


if __name__ == "__main__":
    main()
