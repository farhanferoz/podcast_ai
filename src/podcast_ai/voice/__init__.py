"""Voice Synthesizer — converts scripts to audio with voice cloning.

Available backends:
- Qwen3TTSSynthesizer: Local GPU, 3-10s reference (primary)
- FishSpeechSynthesizer: Local GPU, 10s reference
- CosyVoiceSynthesizer: Local GPU, 3s reference
- ElevenLabsSynthesizer: Cloud API, 30s+ reference (commercial benchmark)
"""

from podcast_ai.voice.base import VoiceSynthesizer
from podcast_ai.voice.qwen_tts import Qwen3TTSSynthesizer

__all__ = ["Qwen3TTSSynthesizer", "VoiceSynthesizer"]

# Lazy imports for optional backends — avoid ImportError if dependencies missing
