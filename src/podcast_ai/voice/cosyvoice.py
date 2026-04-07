"""CosyVoice 3 voice synthesizer — local GPU-based voice cloning.

CosyVoice 3 (1.5B params) supports:
- Zero-shot voice cloning from 3 seconds of reference audio
- RL post-trained for best content consistency (0.81% CER)
- Trained on 1M hours of data

Requires: cosyvoice installed in vendor/cosyvoice/.venv
"""

from __future__ import annotations

import logging
from pathlib import Path

from audio_commons.compute import ComputeBackend
from audio_commons.subprocess_model import VendoredModel

from podcast_ai.models.audio import AudioChunk
from podcast_ai.models.script import ScriptSection
from podcast_ai.voice.base import VoiceSynthesizer
from podcast_ai.voice.chunker import chunk_script_text

logger = logging.getLogger(__name__)

COSYVOICE_DIR = Path(__file__).parent.parent.parent.parent / "vendor" / "cosyvoice"


class CosyVoiceSynthesizer(VoiceSynthesizer, VendoredModel):
    """Voice synthesizer using CosyVoice 3 for zero-shot voice cloning."""

    def __init__(
        self,
        compute_backend: ComputeBackend | None = None,
        device: str = "auto",
        max_chunk_chars: int = 2000,
        sample_rate: int = 22050,
        cosyvoice_dir: Path | None = None,
    ):
        self._cosyvoice_dir = cosyvoice_dir or COSYVOICE_DIR
        if compute_backend:
            self.device = compute_backend.get_device_name()
        else:
            self.device = device
        self.max_chunk_chars = max_chunk_chars
        self.sample_rate = sample_rate

    @property
    def vendor_dir(self) -> Path:
        return self._cosyvoice_dir

    def _synthesize_chunk(
        self,
        text: str,
        voice_reference: Path | None,
        output_path: Path,
    ) -> float:
        """Synthesize a single text chunk via CosyVoice subprocess."""
        cmd = [
            str(self._python), "-m", "cosyvoice.cli.inference",
            "--mode", "zero_shot",
            "--text", text,
            "--output", str(output_path),
        ]
        if voice_reference and voice_reference.exists():
            cmd.extend(["--prompt_audio", str(voice_reference)])

        self.run_subprocess(cmd)

        if not output_path.exists():
            raise RuntimeError(f"CosyVoice did not produce output: {output_path}")

        try:
            import soundfile as sf

            info = sf.info(str(output_path))
            return info.duration
        except Exception:
            return 0.0

    async def synthesize_section(
        self,
        section: ScriptSection,
        voice_reference: Path | None,
        output_dir: Path,
    ) -> list[AudioChunk]:
        """Synthesize a script section into audio chunks."""
        output_dir.mkdir(parents=True, exist_ok=True)
        self.check_venv()

        text_chunks = chunk_script_text(section.text, max_chars=self.max_chunk_chars)
        audio_chunks: list[AudioChunk] = []

        for i, text_chunk in enumerate(text_chunks):
            output_path = output_dir / f"s{section.section_number:02d}_c{i:03d}.wav"

            logger.info(
                "CosyVoice: section %d, chunk %d/%d (%d chars)",
                section.section_number, i + 1, len(text_chunks), len(text_chunk.text),
            )

            duration = self._synthesize_chunk(
                text=text_chunk.text,
                voice_reference=voice_reference,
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
        return [22050, 24000]
