#!/usr/bin/env bash
# Build this report with the shared research-report toolchain: the contract
# guard, then pandoc with pdflatex + the book-chapter template + citeproc
# (sibling references.bib). Regenerate figures first with `python make_figures.py`.
set -euo pipefail
cd "$(dirname "$0")"
SKILL=/home/ff235/.claude/skills/research-report
bash "$SKILL/scripts/build_report.sh" per_speaker_chunk_conditioned_tts_2026-06-16.md
