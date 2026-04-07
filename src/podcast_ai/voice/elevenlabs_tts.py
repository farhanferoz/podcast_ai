"""ElevenLabs voice synthesizer — commercial API-based voice cloning.

Acts as the quality benchmark. Supports:
- Professional voice cloning from 30+ minutes of reference
- Instant voice cloning from shorter samples
- No GPU required (cloud API)

Requires: ELEVENLABS_API_KEY environment variable.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from podcast_ai.models.audio import AudioChunk
from podcast_ai.models.script import ScriptSection
from podcast_ai.voice.base import VoiceSynthesizer
from podcast_ai.voice.chunker import chunk_script_text

logger = logging.getLogger(__name__)


class ElevenLabsSynthesizer(VoiceSynthesizer):
    """Voice synthesizer using ElevenLabs API for voice cloning.

    Commercial quality benchmark. Requires ELEVENLABS_API_KEY env var.
    """

    def __init__(
        self,
        voice_id: str | None = None,
        model_id: str = "eleven_multilingual_v2",
        max_chunk_chars: int = 4000,
        sample_rate: int = 44100,
    ):
        self.api_key = os.environ.get("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "ELEVENLABS_API_KEY environment variable not set. "
                "Get an API key from https://elevenlabs.io"
            )
        self.voice_id = voice_id
        self.model_id = model_id
        self.max_chunk_chars = max_chunk_chars
        self.sample_rate = sample_rate
        self._client = None

    def _ensure_client(self) -> None:
        """Lazy-init the ElevenLabs client."""
        if self._client is not None:
            return

        try:
            from elevenlabs.client import ElevenLabs
        except ImportError as e:
            raise ImportError(
                "elevenlabs package required. Install with: uv add elevenlabs"
            ) from e

        self._client = ElevenLabs(api_key=self.api_key)

    def _synthesize_chunk(
        self,
        text: str,
        output_path: Path,
    ) -> float:
        """Synthesize a single text chunk via ElevenLabs API."""
        self._ensure_client()

        if not self.voice_id:
            raise RuntimeError(
                "No voice_id set. Either pass voice_id to constructor "
                "or clone a voice first via the ElevenLabs dashboard."
            )

        audio_iter = self._client.text_to_speech.convert(
            voice_id=self.voice_id,
            text=text,
            model_id=self.model_id,
            output_format="mp3_44100_128",
        )

        # Write audio bytes to file
        with open(output_path, "wb") as f:
            for chunk in audio_iter:
                f.write(chunk)

        try:
            from pydub import AudioSegment

            audio = AudioSegment.from_file(str(output_path))
            return len(audio) / 1000.0
        except Exception:
            return 0.0

    async def synthesize_section(
        self,
        section: ScriptSection,
        voice_reference: Path | None,
        output_dir: Path,
    ) -> list[AudioChunk]:
        """Synthesize a script section via ElevenLabs API.

        Note: voice_reference is ignored — ElevenLabs uses pre-configured voice_id.
        Clone a voice first via the ElevenLabs dashboard, then pass the voice_id.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        text_chunks = chunk_script_text(section.text, max_chars=self.max_chunk_chars)
        audio_chunks: list[AudioChunk] = []

        for i, text_chunk in enumerate(text_chunks):
            output_path = output_dir / f"s{section.section_number:02d}_c{i:03d}.mp3"

            logger.info(
                "ElevenLabs: section %d, chunk %d/%d (%d chars)",
                section.section_number, i + 1, len(text_chunks), len(text_chunk.text),
            )

            duration = self._synthesize_chunk(
                text=text_chunk.text,
                output_path=output_path,
            )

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
        return [44100, 22050]
