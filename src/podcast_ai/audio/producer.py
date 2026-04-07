"""Audio producer — assembles chunks into final produced episodes.

Handles: concatenation with crossfades, silence insertion for pauses,
intro/outro, background music ducking, volume normalization, and chapter markers.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from pydub import AudioSegment

from podcast_ai.audio.base import AudioProducer
from podcast_ai.models.audio import AudioChunk, AudioEpisode

logger = logging.getLogger(__name__)

DEFAULT_CROSSFADE_MS = 50
TARGET_DBFS = -16.0
# Background music level relative to narration: -12 dB under speech
BED_MUSIC_DUCK_DB = -12.0


@dataclass
class ChapterMark:
    """A chapter marker for podcast chapter navigation."""
    title: str
    start_ms: int  # Position in the final audio in milliseconds


def _load_audio(path: Path) -> AudioSegment:
    return AudioSegment.from_file(str(path))


def _normalize_loudness(audio: AudioSegment, target_dbfs: float = TARGET_DBFS) -> AudioSegment:
    change_in_dbfs = target_dbfs - audio.dBFS
    return audio.apply_gain(change_in_dbfs)


def _add_silence(duration_seconds: float, sample_rate: int = 24000) -> AudioSegment:
    return AudioSegment.silent(duration=int(duration_seconds * 1000), frame_rate=sample_rate)


def write_chapter_markers(mp3_path: Path, chapters: list[ChapterMark], title: str) -> None:
    """Write ID3v2 chapter markers (CHAP + CTOC frames) to an MP3 file.

    Chapter markers are supported by Apple Podcasts, Overcast, Pocket Casts,
    and most modern podcast players. Requires mutagen.

    Args:
        mp3_path: Path to the MP3 file (must already exist).
        chapters: List of ChapterMark with title and start_ms.
        title: Episode title for the TIT2 frame.
    """
    if not chapters:
        return

    try:
        from mutagen.id3 import (
            CHAP,
            CTOC,
            ID3,
            TIT2,
            CTOCFlags,
            Encoding,
            TIT2,
        )
        from mutagen.id3 import error as ID3Error
    except ImportError:
        logger.warning("mutagen not installed — skipping chapter markers. pip install mutagen")
        return

    try:
        try:
            tags = ID3(str(mp3_path))
        except ID3Error:
            from mutagen.id3 import ID3NoHeaderError
            tags = ID3()

        # Add episode title
        tags.add(TIT2(encoding=Encoding.UTF8, text=title))

        # Add individual chapter frames
        chapter_ids = []
        for i, chapter in enumerate(chapters):
            chapter_id = f"chp{i}"
            chapter_ids.append(chapter_id)

            # end_ms: start of next chapter, or a large number for the last chapter
            end_ms = (chapters[i + 1].start_ms if i + 1 < len(chapters) else 0x7FFFFFFF)

            tags.add(CHAP(
                element_id=chapter_id,
                start_time=chapter.start_ms,
                end_time=end_ms,
                start_offset=0xFFFFFFFF,
                end_offset=0xFFFFFFFF,
                sub_frames=[TIT2(encoding=Encoding.UTF8, text=chapter.title)],
            ))

        # Add table of contents frame (required by the spec for chapter support)
        tags.add(CTOC(
            element_id="toc",
            flags=CTOCFlags.TOP_LEVEL | CTOCFlags.ORDERED,
            child_element_ids=chapter_ids,
            sub_frames=[TIT2(encoding=Encoding.UTF8, text="Table of Contents")],
        ))

        tags.save(str(mp3_path))
        logger.info("Wrote %d chapter markers to %s", len(chapters), mp3_path)

    except Exception as e:
        logger.warning("Failed to write chapter markers: %s", e)


class PydubAudioProducer(AudioProducer):
    """Audio producer using pydub for post-production processing."""

    def __init__(
        self,
        crossfade_ms: int = DEFAULT_CROSSFADE_MS,
        target_dbfs: float = TARGET_DBFS,
        output_format: str = "mp3",
        output_bitrate: str = "192k",
        bed_music_duck_db: float = BED_MUSIC_DUCK_DB,
    ):
        self.crossfade_ms = crossfade_ms
        self.target_dbfs = target_dbfs
        self.output_format = output_format
        self.output_bitrate = output_bitrate
        self.bed_music_duck_db = bed_music_duck_db

    async def produce_episode(
        self,
        chunks: list[AudioChunk],
        episode_number: int,
        title: str,
        output_dir: Path,
        music_library: Path | None = None,
        section_titles: list[str] | None = None,
    ) -> AudioEpisode:
        """Assemble audio chunks into a final produced episode.

        Args:
            chunks: Synthesized audio chunks in any order.
            episode_number: Episode number for the filename.
            title: Episode title (used in ID3 tag and chapter TOC).
            output_dir: Directory for output MP3.
            music_library: Optional directory with intro.mp3, outro.mp3, bed.mp3.
            section_titles: Optional list of section titles for chapter markers.
                            If provided, one chapter is written per unique section_number.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        if not chunks:
            raise ValueError("No audio chunks to produce")

        sorted_chunks = sorted(chunks, key=lambda c: (c.section_number, c.chunk_index))

        # Concatenate with chapter boundary tracking
        combined, chapter_marks = self._concatenate_with_chapters(
            sorted_chunks, section_titles or []
        )

        # Add bed music under narration if library provides one
        if music_library:
            combined = self._add_bed_music(combined, music_library, len(combined))

        # Add intro/outro
        if music_library:
            intro_offset_ms, combined = self._add_intro_outro(combined, music_library)
            # Shift chapter marks to account for intro
            chapter_marks = [
                ChapterMark(c.title, c.start_ms + intro_offset_ms) for c in chapter_marks
            ]

        # Normalize volume
        combined = _normalize_loudness(combined, self.target_dbfs)

        # Export
        filename = f"episode_{episode_number:02d}.{self.output_format}"
        output_path = output_dir / filename

        logger.info("Exporting episode %d to %s", episode_number, output_path)
        combined.export(
            str(output_path),
            format=self.output_format,
            bitrate=self.output_bitrate,
        )

        # Write chapter markers (MP3 only — ID3 chapters)
        if self.output_format == "mp3" and chapter_marks:
            write_chapter_markers(output_path, chapter_marks, title)

        total_duration = len(combined) / 1000.0

        return AudioEpisode(
            episode_number=episode_number,
            title=title,
            chunks=sorted_chunks,
            final_audio_path=output_path,
            total_duration_seconds=total_duration,
        )

    def _concatenate_with_chapters(
        self,
        chunks: list[AudioChunk],
        section_titles: list[str],
    ) -> tuple[AudioSegment, list[ChapterMark]]:
        """Concatenate chunks with crossfades, track chapter start times."""
        combined: AudioSegment | None = None
        chapter_marks: list[ChapterMark] = []
        current_section = -1
        current_ms = 0

        titles_by_index = {i: t for i, t in enumerate(section_titles)}

        for chunk in chunks:
            if not chunk.audio_path.exists():
                logger.warning("Audio chunk missing: %s", chunk.audio_path)
                continue

            segment = _load_audio(chunk.audio_path)

            # Record chapter start at first chunk of each new section
            if chunk.section_number != current_section:
                current_section = chunk.section_number
                section_title = titles_by_index.get(
                    chunk.section_number - 1,
                    f"Section {chunk.section_number}",
                )
                chapter_marks.append(ChapterMark(title=section_title, start_ms=current_ms))

            if combined is None:
                combined = segment
            else:
                fade = min(self.crossfade_ms, len(combined), len(segment))
                if fade > 0:
                    combined = combined.append(segment, crossfade=fade)
                    current_ms += len(segment) - fade
                else:
                    combined = combined + segment
                    current_ms += len(segment)

        if combined is None:
            raise ValueError("No audio chunks could be loaded")

        return combined, chapter_marks

    def _add_bed_music(
        self, episode: AudioSegment, music_library: Path, episode_ms: int
    ) -> AudioSegment:
        """Overlay looped bed music under the full episode at a ducked level.

        The bed music is mixed in at bed_music_duck_db relative to the narration.
        It loops if shorter than the episode.
        """
        bed_path = music_library / "bed.mp3"
        if not bed_path.exists():
            return episode

        bed = _load_audio(bed_path)
        # Duck the bed music
        bed = bed.apply_gain(self.bed_music_duck_db)

        # Loop bed to match episode length
        if len(bed) < episode_ms:
            repeats = (episode_ms // len(bed)) + 1
            bed = bed * repeats
        bed = bed[:episode_ms]

        # Overlay: bed under narration (narration takes priority)
        mixed = episode.overlay(bed)
        logger.info("Added bed music from %s (ducked %+.0f dB)", bed_path, self.bed_music_duck_db)
        return mixed

    def _add_intro_outro(
        self, episode: AudioSegment, music_library: Path
    ) -> tuple[int, AudioSegment]:
        """Add intro and outro music. Returns (intro_duration_ms, combined_audio)."""
        intro_offset_ms = 0
        intro_path = music_library / "intro.mp3"
        outro_path = music_library / "outro.mp3"

        if intro_path.exists():
            intro = _load_audio(intro_path)
            intro = _normalize_loudness(intro, self.target_dbfs - 6)
            fade = min(2000, len(intro) // 2)
            intro_offset_ms = len(intro) - fade
            episode = intro.append(episode, crossfade=fade)
            logger.info("Added intro music")

        if outro_path.exists():
            outro = _load_audio(outro_path)
            outro = _normalize_loudness(outro, self.target_dbfs - 6)
            episode = episode.append(outro, crossfade=min(2000, len(outro) // 2))
            logger.info("Added outro music")

        return intro_offset_ms, episode
