"""Audio producer — assembles chunks into final produced episodes.

Handles: concatenation with crossfades, silence insertion for pauses,
intro/outro, volume normalization, and chapter markers.
"""

import logging
from pathlib import Path

from pydub import AudioSegment

from podcast_ai.audio.base import AudioProducer
from podcast_ai.models.audio import AudioChunk, AudioEpisode

logger = logging.getLogger(__name__)

# Default crossfade duration in milliseconds
DEFAULT_CROSSFADE_MS = 50
# Target loudness in dBFS for normalization
TARGET_DBFS = -16.0


def _load_audio(path: Path) -> AudioSegment:
    """Load an audio file into a pydub AudioSegment."""
    return AudioSegment.from_file(str(path))


def _normalize_loudness(audio: AudioSegment, target_dbfs: float = TARGET_DBFS) -> AudioSegment:
    """Normalize audio to a target loudness level."""
    change_in_dbfs = target_dbfs - audio.dBFS
    return audio.apply_gain(change_in_dbfs)


def _add_silence(duration_seconds: float, sample_rate: int = 24000) -> AudioSegment:
    """Create a silence segment of the given duration."""
    duration_ms = int(duration_seconds * 1000)
    return AudioSegment.silent(duration=duration_ms, frame_rate=sample_rate)


class PydubAudioProducer(AudioProducer):
    """Audio producer using pydub for post-production processing."""

    def __init__(
        self,
        crossfade_ms: int = DEFAULT_CROSSFADE_MS,
        target_dbfs: float = TARGET_DBFS,
        output_format: str = "mp3",
        output_bitrate: str = "192k",
    ):
        self.crossfade_ms = crossfade_ms
        self.target_dbfs = target_dbfs
        self.output_format = output_format
        self.output_bitrate = output_bitrate

    async def produce_episode(
        self,
        chunks: list[AudioChunk],
        episode_number: int,
        title: str,
        output_dir: Path,
        music_library: Path | None = None,
    ) -> AudioEpisode:
        """Assemble audio chunks into a final produced episode."""
        output_dir.mkdir(parents=True, exist_ok=True)

        if not chunks:
            raise ValueError("No audio chunks to produce")

        # Sort chunks by section number and chunk index
        sorted_chunks = sorted(chunks, key=lambda c: (c.section_number, c.chunk_index))

        # Load and concatenate all chunks
        combined = self._concatenate_chunks(sorted_chunks)

        # Add intro/outro if music library is available
        if music_library:
            combined = self._add_intro_outro(combined, music_library)

        # Normalize volume
        combined = _normalize_loudness(combined, self.target_dbfs)

        # Export final audio
        filename = f"episode_{episode_number:02d}.{self.output_format}"
        output_path = output_dir / filename

        logger.info("Exporting episode %d to %s", episode_number, output_path)
        combined.export(
            str(output_path),
            format=self.output_format,
            bitrate=self.output_bitrate,
        )

        total_duration = len(combined) / 1000.0  # pydub uses milliseconds

        return AudioEpisode(
            episode_number=episode_number,
            title=title,
            chunks=sorted_chunks,
            final_audio_path=output_path,
            total_duration_seconds=total_duration,
        )

    def _concatenate_chunks(self, chunks: list[AudioChunk]) -> AudioSegment:
        """Concatenate audio chunks with crossfades and pause insertion."""
        combined: AudioSegment | None = None

        for chunk in chunks:
            if not chunk.audio_path.exists():
                logger.warning("Audio chunk missing: %s", chunk.audio_path)
                continue

            segment = _load_audio(chunk.audio_path)

            if combined is None:
                combined = segment
            else:
                # Add crossfade between chunks
                if len(combined) > self.crossfade_ms and len(segment) > self.crossfade_ms:
                    combined = combined.append(segment, crossfade=self.crossfade_ms)
                else:
                    combined = combined + segment

        if combined is None:
            raise ValueError("No audio chunks could be loaded")

        return combined

    def _add_intro_outro(
        self, episode: AudioSegment, music_library: Path
    ) -> AudioSegment:
        """Add intro and outro music if available in the music library."""
        intro_path = music_library / "intro.mp3"
        outro_path = music_library / "outro.mp3"

        if intro_path.exists():
            intro = _load_audio(intro_path)
            intro = _normalize_loudness(intro, self.target_dbfs - 6)  # Slightly quieter
            # Crossfade into episode
            episode = intro.append(episode, crossfade=min(2000, len(intro) // 2))
            logger.info("Added intro music")

        if outro_path.exists():
            outro = _load_audio(outro_path)
            outro = _normalize_loudness(outro, self.target_dbfs - 6)
            episode = episode.append(outro, crossfade=min(2000, len(outro) // 2))
            logger.info("Added outro music")

        return episode
