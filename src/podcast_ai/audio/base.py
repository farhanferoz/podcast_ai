"""Abstract base for audio producers."""

from abc import ABC, abstractmethod
from pathlib import Path

from podcast_ai.models.audio import AudioChunk, AudioEpisode


class AudioProducer(ABC):
    """Post-production: music insertion, normalization, compression, chapter markers."""

    @abstractmethod
    async def produce_episode(
        self,
        chunks: list[AudioChunk],
        episode_number: int,
        title: str,
        output_dir: Path,
        music_library: Path | None = None,
    ) -> AudioEpisode:
        """Assemble audio chunks into a final produced episode.

        Handles: crossfading, intro/outro, background music at markers,
        volume normalization, compression, chapter markers.
        """
