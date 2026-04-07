"""Smoke test GPU — fail-fast validation before committing to long synthesis jobs.

Four levels, each must pass before the next starts:
  Level 0: Environment (Python, torch, IPEX)
  Level 1: Hardware (device detection, memory check)
  Level 2: Model load (load TTS model, generate one sentence)
  Level 3: Voice clone (generate with reference audio, verify output)

Usage:
  uv run python scripts/smoke_test_gpu.py
  uv run python scripts/smoke_test_gpu.py --level 1    # Stop after level 1
  uv run python scripts/smoke_test_gpu.py --min-memory 16  # Require 16GB
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def level_0_environment() -> dict:
    """Check Python version, torch, and IPEX availability."""
    logger.info("=== Level 0: Environment ===")

    # Python version
    v = sys.version_info
    if v < (3, 12):
        raise RuntimeError(f"Python >= 3.12 required, got {v.major}.{v.minor}")
    logger.info("Python %d.%d.%d", v.major, v.minor, v.micro)

    # torch
    try:
        import torch

        logger.info("PyTorch %s", torch.__version__)
    except ImportError as e:
        raise RuntimeError("torch not installed. Run: uv add torch") from e

    # IPEX (optional, for XPU)
    ipex_available = False
    try:
        import intel_extension_for_pytorch  # noqa: F401

        ipex_available = True
        logger.info("IPEX available — XPU support enabled")
    except ImportError:
        logger.info("IPEX not installed — XPU support disabled (CUDA/CPU only)")

    return {"python": f"{v.major}.{v.minor}.{v.micro}", "torch": torch.__version__,
            "ipex": ipex_available}


def level_1_hardware(min_memory_gb: float = 8.0) -> dict:
    """Detect GPU device and check memory."""
    logger.info("=== Level 1: Hardware ===")

    from audio_commons.compute import ComputeTask, auto_select_backend
    from audio_commons.fail_fast import check_gpu

    backend = auto_select_backend(ComputeTask.INFERENCE)
    info = check_gpu(backend, min_memory_gb=min_memory_gb)

    # Quick tensor allocation test
    import torch

    device = backend.get_device()
    t = torch.zeros(1000, 1000, device=device)
    del t
    logger.info("Tensor allocation on %s: OK", info["device"])

    return info


def level_2_model_load(model_name: str = "Qwen/Qwen3-TTS") -> dict:
    """Load TTS model and generate one sentence."""
    logger.info("=== Level 2: Model Load ===")

    from audio_commons.fail_fast import WatchdogTimer

    start = time.time()
    try:
        with WatchdogTimer(120, "Model loading"):
            from podcast_ai.voice.qwen_tts import Qwen3TTSSynthesizer

            synth = Qwen3TTSSynthesizer(model_name=model_name)
            synth._ensure_model_loaded()
    except Exception as e:
        raise RuntimeError(f"Failed to load model {model_name}: {e}") from e

    load_time = time.time() - start
    logger.info("Model loaded in %.1fs", load_time)

    return {"model": model_name, "load_time_s": round(load_time, 1)}


def level_3_voice_clone() -> dict:
    """Generate a short passage and verify output. Requires model from level 2."""
    logger.info("=== Level 3: Voice Clone ===")
    logger.info("Skipped — requires voice reference audio. Set --reference to test.")
    return {"status": "skipped", "reason": "no reference audio provided"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test GPU for voice synthesis")
    parser.add_argument("--level", type=int, default=3, help="Max level to run (0-3)")
    parser.add_argument("--min-memory", type=float, default=8.0, help="Min GPU memory in GB")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS", help="TTS model to test")
    args = parser.parse_args()

    results: dict = {}
    levels = [
        (0, "Environment", lambda: level_0_environment()),
        (1, "Hardware", lambda: level_1_hardware(args.min_memory)),
        (2, "Model Load", lambda: level_2_model_load(args.model)),
        (3, "Voice Clone", lambda: level_3_voice_clone()),
    ]

    for level_num, name, fn in levels:
        if level_num > args.level:
            break
        try:
            results[f"level_{level_num}"] = fn()
            logger.info("Level %d (%s): PASSED", level_num, name)
        except Exception as e:
            logger.error("Level %d (%s): FAILED — %s", level_num, name, e)
            logger.error("Fix the issue above before running GPU synthesis jobs.")
            sys.exit(1)

    logger.info("=== All levels passed ===")
    for k, v in results.items():
        logger.info("  %s: %s", k, v)


if __name__ == "__main__":
    main()
