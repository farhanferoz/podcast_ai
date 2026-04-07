"""Higgs Audio v2.5 voice synthesizer (Boson AI).

Higgs Audio v2.5 is the primary candidate for long-form narration. It ships with
explicit auto-conditioned long-form chunking as a first-class feature, making it
the only open model specifically designed for podcast-length generation.

Key properties:
- Architecture: AR LM (Llama-3.2-3B + DualFFN audio path), 25Hz tokens
- Context: 8K token window with auto-conditioning across chunks
- Expressiveness: emotion/style tags, beat gpt-4o-mini-tts on emotions (75.7% win rate)
- License: Apache-style (boson-ai/higgs-audio on HuggingFace)
- VRAM: ~6-8 GB (fits comfortably on A10G)

See: https://github.com/boson-ai/higgs-audio
See: https://www.boson.ai/blog/higgs-audio-v2.5

Inference runs on Modal A10G (Phase 2) after Kaggle GPU smoke test (Phase 1).
"""

from __future__ import annotations

import logging
from pathlib import Path

from podcast_ai.models.audio import AudioChunk
from podcast_ai.models.script import ScriptSection
from podcast_ai.voice.base import VoiceSynthesizer

logger = logging.getLogger(__name__)

# Boson's recommended chunk size for long-form podcasts: ~70-80 words / ~192 chars
HIGGS_CHUNK_WORDS = 75
HIGGS_CHUNK_CHARS = 192


class HiggsAudioSynthesizer(VoiceSynthesizer):
    """Voice synthesizer using Higgs Audio v2.5 for long-form narration.

    Uses Boson's official long-form chunking with auto-conditioning:
    each chunk is conditioned on the previous chunk's audio output,
    maintaining voice consistency across the full episode.

    Implementation status: STUB — implementation pending Kaggle GPU smoke test (Phase 1).
    The interface is defined so that evaluation harness and pipeline integration
    can be written before the model is available locally.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        chunk_chars: int = HIGGS_CHUNK_CHARS,
        device: str = "cuda",
    ):
        self.model_path = model_path
        self.chunk_chars = chunk_chars
        self.device = device
        self._model = None

    async def synthesize_section(
        self,
        section: ScriptSection,
        voice_reference: Path | None,
        output_dir: Path,
    ) -> list[AudioChunk]:
        """Synthesize a script section using Higgs Audio v2.5 long-form generation.

        Uses Boson's auto-conditioned chunking: the previous chunk's audio is passed
        as context for the next chunk, which is the key differentiator vs Fish S2.

        Raises:
            NotImplementedError: Until Phase 1 Kaggle smoke test is complete.
        """
        raise NotImplementedError(
            "HiggsAudioSynthesizer is a stub pending Phase 1 Kaggle smoke test. "
            "See PLAN.md §5 Phase 1 for implementation instructions."
        )

    async def get_supported_sample_rates(self) -> list[int]:
        return [24000]  # Higgs Audio v2.5 native sample rate
