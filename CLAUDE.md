# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Podcast AI generates long-form, single-narrator podcast series from source materials, targeting a specific podcaster's style (e.g., Dan Carlin's Hardcore History). It combines multi-agent script generation with voice cloning to produce full audio episodes.

This is distinct from tools like NotebookLM or Podcastfy which produce short, 2-host discussions. This project targets 45+ minute single-narrator episodes with deep research, fact-checking, and style replication across multi-episode series.

## Architecture

Four-stage pipeline:

1. **Research Engine** — Ingests books/PDFs/URLs, builds structured knowledge base with timeline, key events, figures, and primary sources. Uses Claude long-context + web search.
2. **Script Generator** — Hierarchical generation: series outline → episode outlines → section-by-section (~500-800 words each) → assembly. Each claim tagged with `[SOURCE: ...]`. Style matched via prompt engineering with few-shot examples.
3. **Voice Synthesizer** — Chunks scripts at sentence/paragraph boundaries, generates audio with voice cloning (Qwen3-TTS primary), handles production markers (`[PAUSE]`, `[EMPHASIS]`, `[MUSIC]`), concatenates with crossfades.
4. **Audio Producer** — Post-production: intro/outro music, background music insertion, volume normalization, compression, chapter markers. Uses pydub, librosa, ffmpeg.

Multi-agent approach for script quality: researcher → writer → fact-checker → editor agents.

## Tech Stack

- **Language:** Python 3.12+, uv for package management
- **Script generation:** Claude API (multi-agent)
- **Voice synthesis:** Qwen3-TTS 1.7B (primary), Dia2 for multi-speaker, ElevenLabs as commercial benchmark
- **Audio processing:** pydub, librosa, ffmpeg
- **Hardware:** Intel Arc GPU (28.5GB) for voice synthesis

## Shared Code: audio_commons

GPU compute, evaluation metrics, and fail-fast utilities live in `~/dev/audio_commons/` — a shared package used by both podcast_ai and suroor_ai. Referenced as a path dependency in pyproject.toml.

Key modules: `audio_commons.compute` (XPU/CUDA/CPU backend selection), `audio_commons.fail_fast` (GPU checks, checkpoint/resume), `audio_commons.evaluation` (voice similarity, speaker embeddings, FAD).

## Development Commands

```bash
uv sync --extra dev       # Install all dependencies (including dev tools)
uv run pytest tests/ -v   # Run all tests
uv run pytest tests/test_models.py::TestTopicSpec::test_basic_creation  # Run a single test
uv run ruff check src/ tests/ scripts/  # Lint
uv run podcast-ai --help  # CLI entry point
uv run python scripts/smoke_test_gpu.py --level 1  # Validate GPU before synthesis
uv run python scripts/benchmark_voice.py --style dan_carlin  # Compare TTS models
```

## Key Design Decisions

- **Zero-shot voice cloning first** — test Qwen3-TTS, Fish Speech, CosyVoice 3, VEVO before any fine-tuning
- **Outline-first script generation** — hierarchical approach prevents quality degradation in long-form content
- **Generic from day 1** — style profiles are YAML config (`styles/`), topic/sources are input, voice backend is swappable via abstract interface
- **Every factual claim must have a source citation** — hallucination prevention is the top priority
- **~6,750 words per 45-min episode** (150 wpm speaking rate)
- **Section generation context** includes: series outline, episode outline, previous section's last 2 paragraphs, section-specific research notes, style guide, and production annotation guidelines

## Voice Model Evaluation

Evaluation thresholds in `config/evaluation.yaml`. Decision tree:
- voice_similarity ≥ 0.75 AND MOS ≥ 3.5 → accept zero-shot
- voice_similarity ≥ 0.60 → try few-shot (5 min reference audio)
- voice_similarity < 0.60 → reject model

Fine-tuning strategy: LoRA SFT (research-backed for high-variability speakers like Dan Carlin). See suroor_ai for proven LoRA patterns.

## Session State
- **Next steps**: see `RESUME.md` (always loaded, keep concise)
- **Completed work, model history, key paths**: see `ARCHIVE.md` (read when needed)
- **Research findings & past experiments**: see `RESEARCH.md` (read when needed)
