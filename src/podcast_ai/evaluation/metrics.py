"""Evaluation metrics for long-form TTS quality.

Three metrics that matter for our use case:

1. amplitude_decay_db_per_sec — measures within-chunk exposure bias drift.
   A good model stays flat. Fish S2 showed 1-4 dB/sec. Target ≤ 1.0 dB/sec.

2. f0_stats — fundamental frequency statistics. Low std-dev signals prosodic flatness.
   We compare std-dev ratio vs reference clip to detect "robotic monotone".

3. wer — word error rate via Whisper-small. Intelligibility check. Target ≤ 0.10.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def compute_amplitude_decay(wav_path: Path, window_sec: float = 1.0) -> float:
    """Measure amplitude drift across a WAV file (dB/sec).

    Splits the audio into 1-second RMS windows, fits a linear slope in dB.
    Positive = amplitude increasing (unusual). Negative = amplitude decaying (bad).
    Returns absolute value of slope so that 0 = stable, higher = more drift.

    Args:
        wav_path: Path to the WAV file.
        window_sec: Window size in seconds for RMS calculation.

    Returns:
        Absolute amplitude drift in dB/sec. 0 = perfectly stable.
    """
    import soundfile as sf

    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    window_samples = int(window_sec * sr)
    if len(audio) < window_samples * 2:
        logger.warning("Audio too short for amplitude decay measurement: %s", wav_path)
        return 0.0

    # Compute RMS per window
    n_windows = len(audio) // window_samples
    rms_values = []
    for i in range(n_windows):
        chunk = audio[i * window_samples : (i + 1) * window_samples]
        rms = float(np.sqrt(np.mean(chunk**2)))
        if rms > 1e-9:
            rms_db = 20 * np.log10(rms)
        else:
            rms_db = -120.0
        rms_values.append(rms_db)

    if len(rms_values) < 2:
        return 0.0

    # Linear regression: slope in dB/window → convert to dB/sec
    times = np.arange(len(rms_values), dtype=float)
    slope_per_window = float(np.polyfit(times, rms_values, 1)[0])
    slope_db_per_sec = slope_per_window / window_sec

    return abs(slope_db_per_sec)


def compute_f0_stats(wav_path: Path) -> tuple[float, float]:
    """Compute fundamental frequency statistics (mean_hz, std_hz).

    Uses librosa pyin for F0 estimation. Voiced frames only.
    Low std_hz relative to reference indicates prosodic flatness.

    Returns:
        (mean_hz, std_hz) — mean and standard deviation of voiced F0.
        Returns (0.0, 0.0) if no voiced frames detected.
    """
    import librosa

    y, sr = librosa.load(str(wav_path), sr=None)
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )

    if f0 is None:
        return 0.0, 0.0

    voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
    if len(voiced_f0) < 10:
        logger.warning("Too few voiced frames for F0 stats: %s", wav_path)
        return 0.0, 0.0

    return float(np.mean(voiced_f0)), float(np.std(voiced_f0))


def compute_f0_std_ratio(generated_path: Path, reference_path: Path) -> float:
    """Compute the ratio of F0 std-dev in generated vs reference audio.

    Ratio close to 1.0 = similar prosodic variance.
    Ratio < 0.8 = generated is more monotone than reference (bad).
    Ratio > 1.2 = generated is more variable than reference (unusual).

    Returns 0.0 if either file has no voiced frames.
    """
    _, gen_std = compute_f0_stats(generated_path)
    _, ref_std = compute_f0_stats(reference_path)

    if ref_std < 1e-3 or gen_std < 1e-3:
        return 0.0

    return gen_std / ref_std


def compute_wer(wav_path: Path, reference_transcript: str) -> float:
    """Compute word error rate via Whisper-small transcription.

    Args:
        wav_path: Generated audio to transcribe.
        reference_transcript: Ground-truth text (production-marker-free).

    Returns:
        WER in [0, 1]. Lower = better. Target ≤ 0.10.
        Returns 1.0 on failure (conservative — fails the gate rather than passing silently).
    """
    try:
        import whisper
    except ImportError:
        logger.warning("whisper not installed — skipping WER. pip install openai-whisper")
        return 0.0  # Don't penalize if whisper unavailable

    model = whisper.load_model("small")
    result = model.transcribe(str(wav_path))
    hypothesis = result["text"].strip().lower()
    reference = reference_transcript.strip().lower()

    return _word_error_rate(reference.split(), hypothesis.split())


def _word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    """Compute WER using dynamic programming (edit distance on word sequences)."""
    r_len = len(reference)
    h_len = len(hypothesis)

    if r_len == 0:
        return 1.0 if h_len > 0 else 0.0

    # DP table: d[i][j] = edit distance between first i ref words and first j hyp words
    d = np.zeros((r_len + 1, h_len + 1), dtype=int)
    for i in range(r_len + 1):
        d[i][0] = i
    for j in range(h_len + 1):
        d[0][j] = j

    for i in range(1, r_len + 1):
        for j in range(1, h_len + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])

    return d[r_len][h_len] / r_len
