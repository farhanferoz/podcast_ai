"""Voice model benchmark runner — compares TTS backends on a standardized test passage.

Runs each registered synthesizer on the same passage, collects metrics
(voice similarity, naturalness MOS, inference speed, memory), and produces
a comparison report.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from podcast_ai.models.script import ScriptSection
from podcast_ai.voice.base import VoiceSynthesizer

logger = logging.getLogger(__name__)


@dataclass
class VoiceBenchmarkResult:
    """Results from benchmarking a single voice synthesis model."""

    model_name: str
    voice_similarity: float = 0.0  # 0-1, resemblyzer d-vector cosine sim
    naturalness_mos: float = 0.0  # 1-5, automatic MOS predictor
    inference_speed_cps: float = 0.0  # characters per second
    peak_memory_mb: float = 0.0  # GPU memory high-water mark
    total_chars: int = 0
    total_duration_s: float = 0.0
    audio_path: Path | None = None
    error: str | None = None

    @property
    def passed_thresholds(self) -> bool:
        """Check if this result meets minimum quality thresholds."""
        return (
            self.voice_similarity >= 0.70
            and self.naturalness_mos >= 3.5
            and self.error is None
        )


@dataclass
class VoiceBenchmarkRunner:
    """Runs voice synthesis benchmarks across multiple models.

    Usage:
        runner = VoiceBenchmarkRunner(
            test_passage="...",
            reference_audio=Path("dan_carlin_ref.wav"),
            output_dir=Path("output/benchmark"),
        )
        runner.add_synthesizer("qwen3_tts", qwen_synth)
        results = await runner.run_all()
        runner.print_report(results)
    """

    test_passage: str
    reference_audio: Path | None
    output_dir: Path
    synthesizers: dict[str, VoiceSynthesizer] = field(default_factory=dict)

    def add_synthesizer(self, name: str, synth: VoiceSynthesizer) -> None:
        self.synthesizers[name] = synth

    async def run_all(self) -> list[VoiceBenchmarkResult]:
        """Run benchmark for all registered synthesizers."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        results: list[VoiceBenchmarkResult] = []

        for name, synth in self.synthesizers.items():
            logger.info("Benchmarking: %s", name)
            result = await self._benchmark_one(name, synth)
            results.append(result)
            logger.info(
                "  %s: similarity=%.3f, mos=%.2f, speed=%.0f cps",
                name, result.voice_similarity, result.naturalness_mos,
                result.inference_speed_cps,
            )

        return results

    async def _benchmark_one(
        self, name: str, synth: VoiceSynthesizer
    ) -> VoiceBenchmarkResult:
        """Benchmark a single synthesizer."""
        model_output_dir = self.output_dir / name
        model_output_dir.mkdir(exist_ok=True)

        section = ScriptSection(
            section_number=1,
            title="Benchmark Passage",
            text=self.test_passage,
        )

        total_chars = len(self.test_passage)
        result = VoiceBenchmarkResult(model_name=name, total_chars=total_chars)

        # Synthesis
        try:
            start = time.time()
            chunks = await synth.synthesize_section(
                section=section,
                voice_reference=self.reference_audio,
                output_dir=model_output_dir,
            )
            elapsed = time.time() - start

            result.inference_speed_cps = total_chars / elapsed if elapsed > 0 else 0
            result.total_duration_s = sum(c.duration_seconds for c in chunks)

            if chunks:
                result.audio_path = chunks[0].audio_path

        except Exception as e:
            result.error = str(e)
            logger.error("  %s failed: %s", name, e)
            return result

        # Voice similarity (if reference audio available)
        if self.reference_audio and result.audio_path:
            try:
                from audio_commons.evaluation.voice_similarity import compute_voice_similarity

                result.voice_similarity = compute_voice_similarity(
                    self.reference_audio, result.audio_path
                )
            except Exception as e:
                logger.warning("  Voice similarity failed: %s", e)

        # Naturalness MOS
        if result.audio_path:
            try:
                from podcast_ai.evaluation.naturalness import compute_naturalness_mos

                result.naturalness_mos = compute_naturalness_mos(result.audio_path)
            except Exception as e:
                logger.warning("  Naturalness MOS failed: %s", e)

        # GPU memory (best effort)
        try:
            import torch

            if torch.cuda.is_available():
                result.peak_memory_mb = torch.cuda.max_memory_allocated() / (1024**2)
        except Exception:
            pass

        return result

    def print_report(self, results: list[VoiceBenchmarkResult]) -> None:
        """Print a comparison table to stdout."""
        print("\n" + "=" * 80)
        print("Voice Model Benchmark Results")
        print("=" * 80)
        print(
            f"{'Model':<20} {'Similarity':>10} {'MOS':>6} {'Speed':>10} "
            f"{'Memory':>10} {'Status':>10}"
        )
        print("-" * 80)

        for r in results:
            status = "PASS" if r.passed_thresholds else ("ERROR" if r.error else "BELOW")
            print(
                f"{r.model_name:<20} {r.voice_similarity:>10.3f} {r.naturalness_mos:>6.2f} "
                f"{r.inference_speed_cps:>8.0f}/s {r.peak_memory_mb:>8.0f}MB "
                f"{status:>10}"
            )

        print("=" * 80)
        print("Thresholds: similarity >= 0.70, MOS >= 3.5")
        print()

        # Decision summary
        passed = [r for r in results if r.passed_thresholds]
        if passed:
            best = max(passed, key=lambda r: r.voice_similarity)
            print(f"Recommendation: Use {best.model_name} (zero-shot)")
        else:
            best_sim = max(results, key=lambda r: r.voice_similarity)
            if best_sim.voice_similarity >= 0.60:
                print(
                    f"No model passed thresholds. Best candidate: {best_sim.model_name} "
                    f"(similarity={best_sim.voice_similarity:.3f}) — try few-shot or fine-tuning."
                )
            else:
                print("No model achieved adequate voice similarity. Consider fine-tuning.")

    def save_report(self, results: list[VoiceBenchmarkResult], path: Path) -> None:
        """Save results as JSON for later analysis."""
        data = [asdict(r) for r in results]
        for d in data:
            if d["audio_path"]:
                d["audio_path"] = str(d["audio_path"])
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Report saved to %s", path)
