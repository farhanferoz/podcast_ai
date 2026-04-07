# RESUME.md — Next Steps

Updated: 2026-04-07

## Immediate: Targeted Research → Ultraplan

**Status:** Strategic reset. Tactical fixes on Fish S2 chunked generation have hit diminishing returns.

**Context:** 5+ iterations of chunked AR generation with Fish S2 all show within-chunk amplitude decay (4-13 dB internal per chunk) + voice degradation. Per-chunk normalization works at boundaries but can't fix exposure bias *within* a chunk. Conclusion: this may be the wrong tool for the job, not just the wrong configuration.

### Step 1: Targeted Research Session (4 questions, focused, no rabbit holes)
- [ ] How does ElevenLabs handle 45+ min single-narrator audio? (architecture, patents, blogs)
- [ ] Is anyone in the open-source community using Fish S2 (or S1) for >2 min long-form? What do they report?
- [ ] What models are actually used for long-form? (Tortoise, F5-TTS, StyleTTS2, MARS5, OpenVoice, Seed-TTS, CosyVoice 3, VEVO) — which handle exposure bias?
- [ ] For high prosodic-variance speakers like Dan Carlin, what's the SOTA approach?

### Step 2: Ultraplan Session
Armed with concrete findings, lay out full strategy:
- Model selection (commit to Fish S2 or pivot)
- Zero-shot vs fine-tuning
- Evaluation criteria
- Fallback paths

## Modal Credits
- Used: ~$1.69 of $30 free tier
- Last session: 4 chunked variants ($0.72) + 1 aborted ($0.07)

## References
- **Completed work, model history, A/B results:** see `ARCHIVE.md`
- **Research findings & past experiments:** see `RESEARCH.md` (chunked v2 results appended)
