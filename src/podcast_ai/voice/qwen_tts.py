"""Qwen3-TTS voice synthesizer — local GPU-based voice cloning.

This is the primary TTS backend. Qwen3-TTS supports:
- Zero-shot voice cloning from 3-10 seconds of reference audio
- Long-form stability (10+ minutes)
- Fine-tuning for better voice match

Requires: qwen3-tts package installed separately (not a pip dependency due to GPU requirements).
"""

from __future__ import annotations

import logging
from pathlib import Path

from audio_commons.compute import ComputeBackend

from podcast_ai.models.audio import AudioChunk
from podcast_ai.models.script import ScriptSection
from podcast_ai.voice.base import VoiceSynthesizer
from podcast_ai.voice.chunker import chunk_script_text

logger = logging.getLogger(__name__)


class Qwen3TTSSynthesizer(VoiceSynthesizer):
    """Voice synthesizer using Qwen3-TTS for zero-shot voice cloning.

    The model is loaded lazily on first synthesis call to avoid GPU memory
    allocation until needed. Uses audio_commons ComputeBackend for device selection.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-TTS",
        compute_backend: ComputeBackend | None = None,
        device: str = "auto",
        max_chunk_chars: int = 2000,
        sample_rate: int = 24000,
    ):
        self.model_name = model_name
        if compute_backend:
            self.device = compute_backend.get_device_name()
        else:
            self.device = device
        self.max_chunk_chars = max_chunk_chars
        self.sample_rate = sample_rate
        self._model = None
        self._processor = None

    def _ensure_model_loaded(self) -> None:
        """Lazy-load the model on first use."""
        if self._model is not None:
            return

        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as e:
            raise ImportError(
                "transformers is required for Qwen3-TTS. "
                "Install with: uv add transformers torch"
            ) from e

        logger.info("Loading Qwen3-TTS model: %s", self.model_name)
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map=self.device,
        )
        logger.info("Qwen3-TTS model loaded successfully")

    def _synthesize_chunk(
        self,
        text: str,
        voice_reference: Path | None,
        output_path: Path,
    ) -> float:
        """Synthesize a single text chunk to audio file. Returns duration in seconds."""
        self._ensure_model_loaded()

        try:
            import soundfile as sf
            import torch
        except ImportError as e:
            raise ImportError(
                "soundfile and torch are required for Qwen3-TTS synthesis. "
                "Install with: uv add soundfile torch"
            ) from e

        # Build input for the model
        # Qwen3-TTS uses a chat-like format with voice reference
        messages = []
        if voice_reference and voice_reference.exists():
            messages.append({
                "role": "system",
                "content": [{"type": "audio", "audio": str(voice_reference)}],
            })
        messages.append({"role": "user", "content": text})

        inputs = self._processor(
            messages,
            return_tensors="pt",
        ).to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(**inputs, max_new_tokens=4096)

        # Extract audio from model output
        audio = self._processor.decode_audio(outputs[0])
        duration = len(audio) / self.sample_rate

        sf.write(str(output_path), audio, self.sample_rate)
        return duration

    async def synthesize_section(
        self,
        section: ScriptSection,
        voice_reference: Path | None,
        output_dir: Path,
    ) -> list[AudioChunk]:
        """Synthesize a script section into audio chunks."""
        output_dir.mkdir(parents=True, exist_ok=True)

        text_chunks = chunk_script_text(section.text, max_chars=self.max_chunk_chars)
        audio_chunks: list[AudioChunk] = []

        for i, text_chunk in enumerate(text_chunks):
            output_path = output_dir / f"s{section.section_number:02d}_c{i:03d}.wav"

            logger.info(
                "Synthesizing section %d, chunk %d/%d (%d chars)",
                section.section_number, i + 1, len(text_chunks), len(text_chunk.text),
            )

            duration = self._synthesize_chunk(
                text=text_chunk.text,
                voice_reference=voice_reference,
                output_path=output_path,
            )

            # Account for pauses
            total_duration = (
                text_chunk.pause_before_seconds + duration + text_chunk.pause_after_seconds
            )

            audio_chunks.append(AudioChunk(
                section_number=section.section_number,
                chunk_index=i,
                text=text_chunk.text,
                audio_path=output_path,
                duration_seconds=total_duration,
                sample_rate=self.sample_rate,
            ))

        return audio_chunks

    async def get_supported_sample_rates(self) -> list[int]:
        return [24000]
