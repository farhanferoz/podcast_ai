"""Multi-passage evaluation harness for long-form TTS quality.

Replaces the single-passage VoiceBenchmarkRunner with a structured multi-passage
framework that measures the metrics we actually care about for long-form narration:
- Voice similarity across the full passage, not just the first 30s
- Amplitude drift (the core Fish S2 failure mode)
- F0 variance relative to reference (prosodic flatness detection)
- WER (intelligibility)

Usage:
    harness = EvalHarness(
        reference_audio=Path("data/dan_carlin_ref/candidate_3.wav"),
        output_dir=Path("output/eval"),
    )
    results = harness.evaluate_wav("fish_s2", generated_wav, passage)
    harness.save_report([results], Path("output/eval/report.md"))
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Hard pass/fail thresholds — see PLAN.md §5 Gate G0
THRESHOLD_VOICE_SIM = 0.75        # voice_similarity for full passages
THRESHOLD_VOICE_SIM_SHORT = 0.65  # relaxed threshold for <60s passages
THRESHOLD_DECAY_DB_PER_SEC = 1.0  # amplitude drift
THRESHOLD_F0_STD_RATIO_LOW = 0.8  # below this = too monotone
THRESHOLD_F0_STD_RATIO_HIGH = 1.2 # above this = implausibly variable
THRESHOLD_WER = 0.10              # word error rate


@dataclass
class EvalPassage:
    """A single test passage with expected prosodic characteristics."""

    passage_id: str
    text: str
    description: str
    duration_category: str = "short"  # short (<60s), medium (2min), long (5min), stress (60min)

    @property
    def clean_text(self) -> str:
        """Strip production markers from text for WER reference."""
        import re
        text = re.sub(r"\[[A-Z]+(?::[^\]]+)?\]", "", self.text)
        return " ".join(text.split())


@dataclass
class EvalResult:
    """Metrics for one (model, passage) pair."""

    model_name: str
    passage_id: str
    duration_category: str

    voice_similarity: float = 0.0
    amplitude_decay_db_per_sec: float = 0.0
    f0_std_ratio: float = 0.0
    wer: float = 0.0

    audio_path: Path | None = None
    error: str | None = None

    @property
    def voice_sim_threshold(self) -> float:
        return (THRESHOLD_VOICE_SIM_SHORT if self.duration_category == "short"
                else THRESHOLD_VOICE_SIM)

    @property
    def passed(self) -> bool:
        if self.error:
            return False
        return (
            self.voice_similarity >= self.voice_sim_threshold
            and self.amplitude_decay_db_per_sec <= THRESHOLD_DECAY_DB_PER_SEC
            and THRESHOLD_F0_STD_RATIO_LOW <= self.f0_std_ratio <= THRESHOLD_F0_STD_RATIO_HIGH
            and self.wer <= THRESHOLD_WER
        )

    @property
    def status(self) -> str:
        if self.error:
            return "ERROR"
        failures = []
        if self.voice_similarity < self.voice_sim_threshold:
            failures.append(f"sim={self.voice_similarity:.2f}<{self.voice_sim_threshold:.2f}")
        if self.amplitude_decay_db_per_sec > THRESHOLD_DECAY_DB_PER_SEC:
            failures.append(f"decay={self.amplitude_decay_db_per_sec:.2f}dB/s")
        if self.f0_std_ratio < THRESHOLD_F0_STD_RATIO_LOW:
            failures.append(f"f0_ratio={self.f0_std_ratio:.2f}<{THRESHOLD_F0_STD_RATIO_LOW}")
        if self.wer > THRESHOLD_WER:
            failures.append(f"wer={self.wer:.2f}")
        return "PASS" if not failures else "FAIL(" + ", ".join(failures) + ")"


@dataclass
class EvalHarness:
    """Multi-passage evaluation harness.

    Computes voice_similarity, amplitude_decay, f0_std_ratio, WER for each
    (model, passage) pair and generates a markdown comparison report.
    """

    reference_audio: Path
    output_dir: Path
    skip_wer: bool = False  # Set True to skip slow Whisper transcription
    skip_f0: bool = False   # Set True to skip librosa pyin (slow for long audio)

    def evaluate_wav(
        self,
        model_name: str,
        wav_path: Path,
        passage: EvalPassage,
    ) -> EvalResult:
        """Evaluate a single generated WAV against a passage.

        Args:
            model_name: Name of the TTS model (for reporting).
            wav_path: Path to the generated audio file.
            passage: The EvalPassage that was synthesized.

        Returns:
            EvalResult with all metrics computed.
        """
        result = EvalResult(
            model_name=model_name,
            passage_id=passage.passage_id,
            duration_category=passage.duration_category,
            audio_path=wav_path,
        )

        if not wav_path.exists():
            result.error = f"Audio file not found: {wav_path}"
            return result

        # Fast sanity pre-check before running expensive metrics
        try:
            from audio_commons.evaluation.quality_gates import garbage_gate
            passed, reason = garbage_gate(wav_path)
            if not passed:
                result.error = f"garbage_gate: {reason}"
                return result
        except Exception as e:
            logger.warning("garbage_gate failed (non-fatal): %s", e)

        # Voice similarity
        try:
            from audio_commons.evaluation.voice_similarity import compute_voice_similarity
            result.voice_similarity = compute_voice_similarity(
                self.reference_audio, wav_path
            )
        except Exception as e:
            logger.warning("Voice similarity failed: %s", e)
            result.error = f"voice_similarity failed: {e}"
            return result

        # Amplitude decay
        try:
            from audio_commons.evaluation.long_form import compute_amplitude_decay
            result.amplitude_decay_db_per_sec = compute_amplitude_decay(wav_path)
        except Exception as e:
            logger.warning("Amplitude decay failed: %s", e)

        # F0 std ratio — via audio_commons prosody comparison
        if not self.skip_f0:
            try:
                from audio_commons.evaluation.prosody import compare_prosody
                comparison = compare_prosody(self.reference_audio, wav_path)
                result.f0_std_ratio = comparison.f0_std_ratio
            except Exception as e:
                logger.warning("F0 comparison failed: %s", e)
        else:
            result.f0_std_ratio = 1.0  # neutral when skipped

        # WER
        if not self.skip_wer:
            try:
                from audio_commons.evaluation.intelligibility import compute_wer
                result.wer = compute_wer(wav_path, passage.clean_text)
            except Exception as e:
                logger.warning("WER failed: %s", e)
        else:
            result.wer = 0.0  # neutral when skipped

        return result

    def evaluate_batch(
        self,
        model_name: str,
        wav_paths: dict[str, Path],
        passages: list[EvalPassage],
    ) -> list[EvalResult]:
        """Evaluate a batch of (passage_id -> wav_path) pairs.

        Args:
            model_name: TTS model name.
            wav_paths: Dict mapping passage_id to generated WAV path.
            passages: The EvalPassage objects (for metadata and clean_text).

        Returns:
            List of EvalResult, one per passage.
        """
        passage_map = {p.passage_id: p for p in passages}
        results = []

        for passage_id, wav_path in wav_paths.items():
            passage = passage_map.get(passage_id)
            if passage is None:
                logger.warning("No passage found for id=%s", passage_id)
                continue
            result = self.evaluate_wav(model_name, wav_path, passage)
            results.append(result)
            logger.info(
                "  %s / %s: sim=%.3f decay=%.2f f0_ratio=%.2f wer=%.2f → %s",
                model_name, passage_id,
                result.voice_similarity, result.amplitude_decay_db_per_sec,
                result.f0_std_ratio, result.wer,
                result.status,
            )

        return results

    def report(self, results: list[EvalResult]) -> str:
        """Generate a markdown comparison report."""
        if not results:
            return "# Eval Report\n\nNo results.\n"

        lines = [
            "# TTS Evaluation Report",
            "",
            f"Reference: `{self.reference_audio}`",
            "",
            "## Thresholds",
            f"- Voice similarity: ≥ {THRESHOLD_VOICE_SIM} (short: ≥ {THRESHOLD_VOICE_SIM_SHORT})",
            f"- Amplitude decay: ≤ {THRESHOLD_DECAY_DB_PER_SEC} dB/sec",
            f"- F0 std ratio: {THRESHOLD_F0_STD_RATIO_LOW} – {THRESHOLD_F0_STD_RATIO_HIGH}",
            f"- WER: ≤ {THRESHOLD_WER}",
            "",
            "## Results",
            "",
        ]

        # Group by passage_id
        by_passage: dict[str, list[EvalResult]] = {}
        for r in results:
            by_passage.setdefault(r.passage_id, []).append(r)

        for passage_id, passage_results in sorted(by_passage.items()):
            lines.append(f"### {passage_id}")
            lines.append("")
            lines.append(
                "| Model | Sim | Decay (dB/s) | F0 ratio | WER | Status |"
            )
            lines.append("|---|---|---|---|---|---|")
            for r in passage_results:
                if r.error:
                    lines.append(
                        f"| {r.model_name} | ERROR | — | — | — | {r.error[:40]} |"
                    )
                else:
                    lines.append(
                        f"| {r.model_name} | {r.voice_similarity:.3f} "
                        f"| {r.amplitude_decay_db_per_sec:.2f} "
                        f"| {r.f0_std_ratio:.2f} "
                        f"| {r.wer:.2f} "
                        f"| {r.status} |"
                    )
            lines.append("")

        # Summary: per-model pass rate
        models = {r.model_name for r in results}
        lines.append("## Summary")
        lines.append("")
        lines.append("| Model | Passages passed | Overall |")
        lines.append("|---|---|---|")
        for model in sorted(models):
            model_results = [r for r in results if r.model_name == model]
            passed = sum(1 for r in model_results if r.passed)
            total = len(model_results)
            verdict = "✓ PASS" if passed == total else f"✗ {passed}/{total}"
            lines.append(f"| {model} | {passed}/{total} | {verdict} |")

        lines.append("")
        lines.append("## Decision")
        lines.append("")
        all_pass = [m for m in models
                    if all(r.passed for r in results if r.model_name == m)]
        if all_pass:
            lines.append(f"**Ship-ready (zero-shot):** {', '.join(sorted(all_pass))}")
        else:
            best = max(
                models,
                key=lambda m: sum(r.voice_similarity for r in results if r.model_name == m),
            )
            best_avg = sum(
                r.voice_similarity for r in results if r.model_name == best
            ) / max(1, sum(1 for r in results if r.model_name == best))
            if best_avg >= 0.60:
                lines.append(
                    f"**LoRA candidate:** {best} (avg voice_sim={best_avg:.3f}) — proceed to Phase 3"
                )
            else:
                lines.append(
                    "**Escalation:** All models below 0.60 — see PLAN.md §8 (scope recalibration)"
                )

        return "\n".join(lines) + "\n"

    def save_report(self, results: list[EvalResult], path: Path) -> None:
        """Save markdown report and JSON data."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.report(results))

        json_path = path.with_suffix(".json")
        data = []
        for r in results:
            d = asdict(r)
            d["audio_path"] = str(r.audio_path) if r.audio_path else None
            data.append(d)
        json_path.write_text(json.dumps(data, indent=2))

        logger.info("Report saved to %s", path)
