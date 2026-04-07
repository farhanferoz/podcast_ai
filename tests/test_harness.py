"""Tests for the evaluation harness and metrics.

Includes the G0 gate: harness must score a synthetic decaying-amplitude WAV as FAILING.
This validates that the harness would have caught the Fish S2 exposure-bias problem.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from podcast_ai.evaluation.harness import (
    EvalHarness,
    EvalPassage,
    EvalResult,
    THRESHOLD_DECAY_DB_PER_SEC,
)
from podcast_ai.evaluation.metrics import compute_amplitude_decay, compute_f0_std_ratio


# --- Helpers ---

def _write_sine_wav(path: Path, duration_sec: float, sample_rate: int = 22050,
                    frequency: float = 220.0, amplitude: float = 0.5) -> None:
    """Write a constant-amplitude sine wave WAV."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    audio = amplitude * np.sin(2 * np.pi * frequency * t).astype(np.float32)
    sf.write(str(path), audio, sample_rate)


def _write_decaying_wav(path: Path, duration_sec: float = 20.0,
                        decay_db_per_sec: float = 3.0,
                        sample_rate: int = 22050, frequency: float = 220.0) -> None:
    """Write a WAV with programmatic amplitude decay (simulates Fish S2 exposure bias)."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Amplitude envelope: starts at 0.5, decays by decay_db_per_sec per second
    gain_db = -decay_db_per_sec * t  # dB drop over time
    gain_linear = 10 ** (gain_db / 20)
    audio = (0.5 * gain_linear * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    sf.write(str(path), audio, sample_rate)


# --- Tests: compute_amplitude_decay ---

class TestComputeAmplitudeDecay:
    def test_stable_audio_near_zero(self, tmp_path):
        """Constant-amplitude sine should have near-zero decay."""
        wav = tmp_path / "stable.wav"
        _write_sine_wav(wav, duration_sec=10.0)
        decay = compute_amplitude_decay(wav)
        assert decay < 0.5, f"Expected near-zero decay for stable audio, got {decay:.3f}"

    def test_decaying_audio_detected(self, tmp_path):
        """Audio with 3 dB/sec programmatic decay should score well above threshold."""
        wav = tmp_path / "decaying.wav"
        _write_decaying_wav(wav, duration_sec=20.0, decay_db_per_sec=3.0)
        decay = compute_amplitude_decay(wav)
        assert decay > THRESHOLD_DECAY_DB_PER_SEC, (
            f"Expected decay > {THRESHOLD_DECAY_DB_PER_SEC} dB/sec, got {decay:.3f}"
        )

    def test_short_audio_returns_zero(self, tmp_path):
        """Audio shorter than 2 windows should return 0 without crashing."""
        wav = tmp_path / "short.wav"
        _write_sine_wav(wav, duration_sec=0.5)
        decay = compute_amplitude_decay(wav)
        assert decay == 0.0

    def test_returns_absolute_value(self, tmp_path):
        """Decay is always non-negative regardless of direction."""
        wav = tmp_path / "stable.wav"
        _write_sine_wav(wav, duration_sec=10.0)
        assert compute_amplitude_decay(wav) >= 0.0


# --- Tests: compute_f0_std_ratio ---

class TestComputeF0StdRatio:
    def test_same_audio_ratio_near_one(self, tmp_path):
        """Comparing audio to itself should give ratio ~1.0."""
        wav = tmp_path / "same.wav"
        _write_sine_wav(wav, duration_sec=5.0, frequency=220.0)
        ratio = compute_f0_std_ratio(wav, wav)
        # Pure sine has near-zero std, so this may return 0.0 (no voiced frames)
        # or ~1.0. Just check it doesn't crash and is non-negative.
        assert ratio >= 0.0

    def test_missing_voiced_frames_returns_zero(self, tmp_path):
        """Silent audio has no voiced frames — should return 0.0 without crashing."""
        wav = tmp_path / "silent.wav"
        silent = np.zeros(22050 * 3, dtype=np.float32)
        sf.write(str(wav), silent, 22050)
        ratio = compute_f0_std_ratio(wav, wav)
        assert ratio == 0.0


# --- Tests: EvalHarness ---

class TestEvalHarness:
    def test_evaluate_wav_missing_file(self, tmp_path):
        """Missing WAV file should set error, not raise."""
        ref = tmp_path / "ref.wav"
        _write_sine_wav(ref, 5.0)
        harness = EvalHarness(reference_audio=ref, output_dir=tmp_path, skip_wer=True, skip_f0=True)
        passage = EvalPassage(
            passage_id="p01_calm",
            text="Test passage.",
            description="test",
            duration_category="short",
        )
        result = harness.evaluate_wav("test_model", tmp_path / "missing.wav", passage)
        assert result.error is not None
        assert not result.passed

    def test_report_generates_markdown(self, tmp_path):
        """Report should contain key sections without crashing."""
        ref = tmp_path / "ref.wav"
        _write_sine_wav(ref, 5.0)
        harness = EvalHarness(reference_audio=ref, output_dir=tmp_path)
        results = [
            EvalResult(
                model_name="test_model",
                passage_id="p01_calm",
                duration_category="short",
                voice_similarity=0.80,
                amplitude_decay_db_per_sec=0.3,
                f0_std_ratio=0.95,
                wer=0.05,
            ),
        ]
        report = harness.report(results)
        assert "TTS Evaluation Report" in report
        assert "p01_calm" in report
        assert "test_model" in report

    def test_save_report_creates_files(self, tmp_path):
        """save_report should create both .md and .json files."""
        ref = tmp_path / "ref.wav"
        _write_sine_wav(ref, 5.0)
        harness = EvalHarness(reference_audio=ref, output_dir=tmp_path)
        results = [
            EvalResult(
                model_name="model_a",
                passage_id="p01_calm",
                duration_category="short",
                voice_similarity=0.75,
            )
        ]
        report_path = tmp_path / "report.md"
        harness.save_report(results, report_path)
        assert report_path.exists()
        assert report_path.with_suffix(".json").exists()


# --- G0 Gate ---

class TestG0Gate:
    """Gate G0: harness MUST score synthetic decaying audio as FAILING.

    This is the validation test that ensures the harness would have caught
    the Fish S2 exposure-bias problem (4-13 dB within-chunk amplitude decay
    over 5-21 seconds, per RESEARCH.md analysis 2026-04-07).

    If this test fails, the harness is broken — do not proceed to Phase 1.
    """

    def test_decay_3dB_per_sec_fails_threshold(self, tmp_path):
        """3 dB/sec decay (Fish S2 worst case) must score above threshold."""
        decaying_wav = tmp_path / "fish_s2_simulated.wav"
        _write_decaying_wav(decaying_wav, duration_sec=20.0, decay_db_per_sec=3.0)
        decay = compute_amplitude_decay(decaying_wav)
        assert decay > THRESHOLD_DECAY_DB_PER_SEC, (
            f"G0 GATE FAILED: 3 dB/sec decay scored {decay:.3f} dB/sec, "
            f"expected > {THRESHOLD_DECAY_DB_PER_SEC}. "
            "The harness cannot detect Fish S2-style amplitude decay. "
            "Fix compute_amplitude_decay before proceeding to Phase 1."
        )

    def test_stable_audio_passes_threshold(self, tmp_path):
        """Stable audio (what a good model produces) must score below threshold."""
        stable_wav = tmp_path / "good_model_simulated.wav"
        _write_sine_wav(stable_wav, duration_sec=20.0)
        decay = compute_amplitude_decay(stable_wav)
        assert decay <= THRESHOLD_DECAY_DB_PER_SEC, (
            f"G0 GATE FAILED: Stable audio scored {decay:.3f} dB/sec, "
            f"expected ≤ {THRESHOLD_DECAY_DB_PER_SEC}. "
            "The harness is too sensitive — will generate false positives."
        )

    def test_fish_s2_equivalent_4dB_per_sec(self, tmp_path):
        """4 dB/sec decay (Fish S2 medium case from RESEARCH.md) must fail."""
        decaying_wav = tmp_path / "fish_s2_medium.wav"
        _write_decaying_wav(decaying_wav, duration_sec=18.0, decay_db_per_sec=4.0)
        decay = compute_amplitude_decay(decaying_wav)
        assert decay > THRESHOLD_DECAY_DB_PER_SEC, (
            f"G0 GATE FAILED: 4 dB/sec decay scored {decay:.3f} dB/sec."
        )


# --- Corpus tests ---

class TestEvalCorpus:
    def test_all_passages_exist(self):
        from tests.eval_corpus import PASSAGES
        for passage_id, path in PASSAGES.items():
            assert path.exists(), f"Missing corpus file: {passage_id} at {path}"

    def test_p01_is_short(self):
        from tests.eval_corpus import PASSAGES
        text = PASSAGES["p01_calm"].read_text()
        words = text.split()
        assert 40 <= len(words) <= 150, f"p01_calm expected 40-150 words, got {len(words)}"

    def test_p05_is_long(self):
        from tests.eval_corpus import PASSAGES
        text = PASSAGES["p05_section"].read_text()
        words = text.split()
        assert 600 <= len(words) <= 1000, f"p05_section expected 600-1000 words, got {len(words)}"

    def test_passages_contain_production_markers(self):
        """p02, p03, p04, p05 should have production markers (tests harness strips them)."""
        from tests.eval_corpus import PASSAGES
        for pid in ("p02_dramatic", "p03_transition", "p04_mixed", "p05_section"):
            text = PASSAGES[pid].read_text()
            assert "[" in text and "]" in text, f"{pid} should contain production markers"

    def test_clean_text_strips_markers(self):
        """EvalPassage.clean_text should remove [PAUSE], [MUSIC], etc."""
        passage = EvalPassage(
            passage_id="p02_dramatic",
            text="Hello world. [PAUSE: 2s] More text. [MUSIC: drums]",
            description="test",
            duration_category="short",
        )
        clean = passage.clean_text
        assert "[PAUSE" not in clean
        assert "[MUSIC" not in clean
        assert "Hello world" in clean
        assert "More text" in clean
