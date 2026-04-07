"""Automatic naturalness scoring for synthesized speech.

Uses UTMOS (MIT-licensed) for automatic Mean Opinion Score prediction.
Falls back to a simple energy-based heuristic if UTMOS is not installed.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def compute_naturalness_mos(audio_path: Path) -> float:
    """Compute automatic MOS (Mean Opinion Score) for naturalness.

    Returns a score in [1, 5]. Higher = more natural speech.
    Uses UTMOS if available, otherwise falls back to a basic heuristic.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Try UTMOS first
    try:
        return _utmos_score(audio_path)
    except ImportError:
        logger.debug("UTMOS not available, using heuristic MOS")
    except Exception as e:
        logger.warning("UTMOS failed, falling back to heuristic: %s", e)

    return _heuristic_mos(audio_path)


def _utmos_score(audio_path: Path) -> float:
    """Score using UTMOS model (requires torch + utmos package)."""
    import torch
    import torchaudio

    # Load UTMOS predictor
    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)

    wave, sr = torchaudio.load(str(audio_path))
    if sr != 16000:
        wave = torchaudio.functional.resample(wave, sr, 16000)

    # UTMOS expects mono, 16kHz
    if wave.shape[0] > 1:
        wave = wave.mean(dim=0, keepdim=True)

    with torch.no_grad():
        score = predictor(wave, sr=16000)

    return float(score.mean().item())


def _heuristic_mos(audio_path: Path) -> float:
    """Basic heuristic MOS based on audio energy and silence ratio.

    Not a real MOS predictor — just a sanity check that the audio isn't
    silent, clipped, or obviously broken. Returns 1.0-3.0 range.
    """
    try:
        from pydub import AudioSegment

        audio = AudioSegment.from_file(str(audio_path))
        dbfs = audio.dBFS

        # Very quiet audio (likely silence or near-silence)
        if dbfs < -40:
            return 1.5
        # Clipped/distorted audio
        if dbfs > -3:
            return 2.0
        # Reasonable range
        if -30 <= dbfs <= -10:
            return 3.0
        return 2.5
    except Exception:
        return 2.0  # Can't analyze — return low score
