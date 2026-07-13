# RESUME — podcast_ai

<!-- ccage budget: keep lean. Update the State sections in place; keep at most
     ~3 ## Session blocks — roll older ones into CHANGELOG. RESUME is auto-read
     into context on every session start, so smaller = cheaper + sharper. -->

## State

### Now
1. **Read the custom-TTS research report** — rebuilt 2026-06-16 to the research-report standard (self-contained, 8 figures, 4 derivation appendices, verified author–year bib, 3 cold-reads passed; 27 pp): `/home/ff235/dev/podcast_ai/notes/research/per_speaker_chunk_conditioned_tts_2026-06-16/per_speaker_chunk_conditioned_tts_2026-06-16.pdf` (`.md` + `make_figures.py` + `references.bib` + `build_report.sh` alongside; raw run + original v1 in `deep_research_2026-06-06/`; v1 also in `notes/research/_archive/`). Ranked plan in §11: G0 (listen to 4.5A wavs) → Path A (VibeVoice-1.5B/7B eval + per-speaker LoRA) → Path B (chunk-conditioned CosyVoice2 + hybrid TF/FR + iterative DPO) → C/D research tracks.
2. **G0 — Phase 4.5A blind A/B listen** (unchanged, still pending): 9 wavs in `/home/ff235/dev/podcast_ai/output/phase45a/` (`notag`/`matched`/`swapped` × p01/p02/p03). Record verdict in `docs/RESEARCH.md`.

### Threads
- Phase 4.5 S2-Pro GRPO tag probe — generation DONE, human verdict PENDING. Decision tree:
  - Tags work + voice good → S2-Pro is production model
  - Tags work + voice needs help → Phase 4.5B fine-tune on GCP A100 spot (~$10–20)
  - Tags don't work → stay with CosyVoice2 LoRA + script-layer style
- Phase 4b StyleTTS2 — data prep + Modal train script written (`/home/ff235/dev/podcast_ai/scripts/modal/phase4b_styletts2_train.py`), parked behind Phase 4.5 outcome

### Decisions
- Voice model (current best): CosyVoice2-0.5B LoRA (Phase 3.2 v2), voice_sim 0.906, human PASS
- Style variation is UNSOLVED by SFT/LoRA (16 experiments — collapse to mean by design); S2-Pro GRPO inline tags are the live lead (RL-aligned, 88–93% tag adherence, never tested on base model for Carlin until 4.5A)
- Free models only; chained audio with ~20-word chunks; every claim sourced
- Canonical corpus = `data/carlin_corpus_modal/phase3_corpus` (16,070 chunks, 73 h); local duplicate + all Qwen3-era checkpoints pruned 2026-06-06 (manifest in `CHANGELOG.md`); project docs live in `docs/`, dead-era scripts in `scripts/legacy/qwen3/`
- **`CLAUDE.md` is uncommitted and needs your sign-off** — the docs/ path fix (`git diff CLAUDE.md`) was withheld 2026-07-13 per the standing no-auto-commit-AI-instruction-files rule; until approved, the committed `CLAUDE.md` still points at root-level `ARCHIVE.md`/`RESEARCH.md` (moved to `docs/`).

### Open questions
- Does base S2-Pro int8 (no SFT) honor inline style tags for the Carlin voice? (4.5A wavs answer this — just needs ears)
- If tags work, does long-form chaining hold up on S2-Pro, or does the 90s drift wall reappear?

### Live jobs
- none (deep-research workflow `wf_154ce7f2-294` completed 2026-06-06; report delivered)

## Session 2026-07-13
Repo hygiene checkpoint: last commit before this session was 2026-04-07, so ~4 months of work sat uncommitted. Ran autonomously (AskUserQuestion blocked, user away) per the autonomous-execution protocol — reversible defaults, no destructive actions. Made 4 commits: reorg (docs/ move, legacy Qwen3 scripts) → Phase 1.5–4b pipeline scripts + `pyproject.toml` deps + docs content → the two research reports under `notes/research/` → corpus + StyleTTS2 manifests under `data/` (verified `*.wav` gitignore rule already excludes the 34 GB of audio — 0 wav files staged). `CLAUDE.md` left uncommitted, see Decisions above.

## Session 2026-06-16
Rebuilt the custom-TTS research report to the research-report-skill standard (user wanted figures, more technical/math depth, fully self-contained, specific proposals — without losing any strengths of the 2026-06-06 draft). New artifact dir `notes/research/per_speaker_chunk_conditioned_tts_2026-06-16/` (md+pdf 27 pp, `figures/` ×8, `make_figures.py`, `references.bib` 44 entries author–year, `build_report.sh`). Kept the `[V a/b/c]/[L]/[E]/[P]` evidence-tag system (defined once in §1). Added 8 figures (exposure-bias drift bound, prosody CER-vs-ELO Pareto, regression-to-mean collapse, chunk-cond architecture, hybrid TF/FR schedule, frame-population, Spark-vs-A100 compute bars, decision tree) + 4 derivation appendices (drift bound from Lipschitz+ε; squared-error→conditional-mean collapse; DPO from KL-reg reward + Bradley–Terry; moment-propagation variance recursion). Stripped paths/jargon; refs → `[@key]` citeproc; verified DPO (Rafailov 2023) + Bradley–Terry (1952) this session. Process: guard clean → pdflatex book-chapter build → 2 parallel cold-readers → fixed every blocker (expand GRPO/DPO; gain L→κ to avoid `[L]` collision; Appendix A `q_t=G(q_{t-1})` explicit; Appendix C `Z(x)` cancellation shown; $10/$47/$100 cost split; ELO/CER precision; chunk count 150–350; "18 experiments") → confirming cold-read passed all 8 + no new blockers. Organized `notes/research/` (README index; v1 → `_archive/` + `deep_research_2026-06-06/`). Next unchanged: read §11, then G0.

## Session 2026-06-06
Three-part session. (1) Housekeeping checkpoint after a ~7-week gap: discovered the Phase 4.5A probe **did run** on 2026-04-13 evening (9 wavs on Intel Arc) but the blind A/B verdict was never recorded; created CHANGELOG.md, tidied memory. (2) Deep research on training a custom per-speaker chunk-conditioned TTS (user request, run while away): tiered workflow (122 agents, 20 sources, 30 claims adversarially verified → 15 confirmed / 13 leads / 2 refuted) + ~18 supplementary fetches → 17-page technical report at `/home/ff235/dev/podcast_ai/notes/research/per_speaker_chunk_conditioned_tts_2026-06-06.{md,pdf}`. Headlines: chunk-conditioning has real prior art but needs train-time self-conditioning (hybrid TF/FR objective) to avoid exposure-bias drift; style collapse is an objective problem (GRPO-on-CER quantified proof; iterative DPO ~200 pairs/round restores it); VibeVoice-1.5B/7B (MIT, 90-min single pass, community LoRA) is the new top base candidate; Drifting has reached speech enhancement (DriftSE) but not TTS — frame-population positives resolve the n+=1 degeneracy; from-scratch at 73 h not recommended (F5-at-500h collapse precedent); DGX Spark sufficient-but-never-necessary (~$200 of GCP credit covers the whole program). (3) Repo reorganization: PLAN/RESEARCH/ARCHIVE/HANDOVER → `docs/`, 20 Qwen3-era scripts → `scripts/legacy/qwen3/`, ~66 GB of verified dead-path artifacts deleted (full manifest in `CHANGELOG.md` — notable: ALL local checkpoints were `qwen3_tts` incl. `fullsft_icl` that HANDOVER calls "Fish S2"; its blessed epoch-2 was already missing), raw research-run JSON persisted to `notes/research/runs/`, all cross-references + report PDF updated, temp files purged. Next: read report §11, then G0.

## Compute
- Intel Arc XPU: S2-Pro int8 inference (10 GB, proven by 4.5A run)
- Kaggle T4: backup inference
- Modal intellicommtech: ~$13.68 remaining
- GCP $300 free credits: A100-40GB spot $1.20/hr → ~250 hrs for Phase 4.5B

## Key paths
- 4.5A probe output (UNEVALUATED): `/home/ff235/dev/podcast_ai/output/phase45a/`
- 4.5A probe script: `/home/ff235/dev/podcast_ai/scripts/local/phase45a_s2pro_tag_probe.py`
- S2-Pro installation: `/home/ff235/dev/fish-speech/` (int8 checkpoint at `checkpoints/s2-pro-int8/`, smoke test `smoke_test_xpu.py`)
- CosyVoice2 LoRA checkpoint (fallback): Modal volume `output/phase3_lora/checkpoints/best_adapter`
- Reference clip: `/home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav`
- Emotion tagger: `/home/ff235/dev/audio_commons/src/audio_commons/text/emotion_tagger.py`
- Gemini research report: `/home/ff235/Downloads/Dan Carlin Style TTS Project.pdf`

## References
- Full R&D summary: `docs/HANDOVER.md` · Active plan: `docs/PLAN.md` §Phase 4.5 · Findings: `docs/RESEARCH.md` §"Gemini Report Analysis" · Completed work: `docs/ARCHIVE.md`
