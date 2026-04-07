"""Abstract base for voice synthesizers."""

from abc import ABC, abstractmethod
from pathlib import Path

from podcast_ai.models.audio import AudioChunk
from podcast_ai.models.script import ScriptSection


class VoiceSynthesizer(ABC):
    """Converts script text to audio using voice cloning."""

    @abstractmethod
    async def synthesize_section(
        self,
        section: ScriptSection,
        voice_reference: Path | None,
        output_dir: Path,
    ) -> list[AudioChunk]:
        """Synthesize a script section into one or more audio chunks.

        Handles chunking at sentence boundaries, production marker processing,
        and crossfade stitching.
        """

    @abstractmethod
    async def get_supported_sample_rates(self) -> list[int]:
        """Return sample rates supported by this backend."""
