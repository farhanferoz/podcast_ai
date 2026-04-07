"""Benchmark voice synthesis models on a standardized test passage.

Runs fail-fast GPU checks, then benchmarks each available TTS backend
on a 300-word Dan Carlin-style passage. Collects voice similarity,
naturalness MOS, inference speed, and memory usage.

Usage:
  uv run python scripts/benchmark_voice.py --style dan_carlin
  uv run python scripts/benchmark_voice.py --style dan_carlin --reference path/to/ref.wav
  uv run python scripts/benchmark_voice.py --models qwen3_tts  # Single model
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_available_synthesizers(
    models: list[str] | None = None,
) -> dict:
    """Discover and instantiate available voice synthesis backends."""
    from audio_commons.compute import ComputeTask, auto_select_backend

    backend = auto_select_backend(ComputeTask.INFERENCE)
    available = {}

    # Qwen3-TTS
    if not models or "qwen3_tts" in models:
        try:
            from podcast_ai.voice.qwen_tts import Qwen3TTSSynthesizer

            available["qwen3_tts"] = Qwen3TTSSynthesizer(compute_backend=backend)
            logger.info("Registered: qwen3_tts")
        except Exception as e:
            logger.warning("qwen3_tts unavailable: %s", e)

    # Fish Speech (if implemented)
    if not models or "fish_speech" in models:
        try:
            from podcast_ai.voice.fish_speech import FishSpeechSynthesizer

            available["fish_speech"] = FishSpeechSynthesizer(compute_backend=backend)
            logger.info("Registered: fish_speech")
        except (ImportError, Exception) as e:
            logger.info("fish_speech not yet available: %s", e)

    # CosyVoice (if implemented)
    if not models or "cosyvoice" in models:
        try:
            from podcast_ai.voice.cosyvoice import CosyVoiceSynthesizer

            available["cosyvoice"] = CosyVoiceSynthesizer(compute_backend=backend)
            logger.info("Registered: cosyvoice")
        except (ImportError, Exception) as e:
            logger.info("cosyvoice not yet available: %s", e)

    # ElevenLabs (if API key available)
    if not models or "elevenlabs" in models:
        try:
            from podcast_ai.voice.elevenlabs_tts import ElevenLabsSynthesizer

            available["elevenlabs"] = ElevenLabsSynthesizer()
            logger.info("Registered: elevenlabs")
        except (ImportError, Exception) as e:
            logger.info("elevenlabs not yet available: %s", e)

    return available


async def run_benchmark(args: argparse.Namespace) -> None:
    from podcast_ai.evaluation.benchmark import VoiceBenchmarkRunner
    from podcast_ai.evaluation.test_passage import BENCHMARK_PASSAGE

    output_dir = Path(args.output)
    reference = Path(args.reference) if args.reference else None

    if reference and not reference.exists():
        logger.error("Reference audio not found: %s", reference)
        return

    # Get available synthesizers
    models = args.models.split(",") if args.models else None
    synthesizers = get_available_synthesizers(models)

    if not synthesizers:
        logger.error("No voice synthesis backends available. Install model dependencies.")
        return

    logger.info("Running benchmark with %d models", len(synthesizers))
    logger.info("Test passage: %d chars, ~%d words", len(BENCHMARK_PASSAGE),
                len(BENCHMARK_PASSAGE.split()))

    runner = VoiceBenchmarkRunner(
        test_passage=BENCHMARK_PASSAGE,
        reference_audio=reference,
        output_dir=output_dir,
    )

    for name, synth in synthesizers.items():
        runner.add_synthesizer(name, synth)

    results = await runner.run_all()
    runner.print_report(results)
    runner.save_report(results, output_dir / "benchmark_results.json")

    # Save audio paths for manual listening
    logger.info("\nGenerated audio files:")
    for r in results:
        if r.audio_path:
            logger.info("  %s: %s", r.model_name, r.audio_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark voice synthesis models")
    parser.add_argument("--style", default="dan_carlin", help="Style profile name")
    parser.add_argument("--reference", help="Path to voice reference audio (WAV)")
    parser.add_argument("--output", default="./output/benchmark", help="Output directory")
    parser.add_argument("--models", help="Comma-separated model names to test")
    args = parser.parse_args()

    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
