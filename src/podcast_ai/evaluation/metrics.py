"""TTS evaluation metrics for podcast_ai.

Thin re-exports from audio_commons. The actual implementations live there so
suroor_ai and future projects can share them without copying code.

Generic metrics (in audio_commons):
  audio_commons.evaluation.long_form     — compute_amplitude_decay
  audio_commons.evaluation.intelligibility — compute_wer, word_error_rate
  audio_commons.evaluation.prosody       — compute_prosody_metrics, compare_prosody
  audio_commons.evaluation.quality_gates — garbage_gate, prosody_gate
  audio_commons.evaluation.voice_similarity — compute_voice_similarity

This file only contains podcast_ai-specific conveniences (none yet).
"""

from audio_commons.evaluation.intelligibility import compute_wer, word_error_rate
from audio_commons.evaluation.long_form import compute_amplitude_decay
from audio_commons.evaluation.prosody import compare_prosody, compute_prosody_metrics

__all__ = [
    "compute_amplitude_decay",
    "compute_wer",
    "word_error_rate",
    "compute_prosody_metrics",
    "compare_prosody",
]
