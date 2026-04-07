# RESUME.md — Next Steps

Updated: 2026-04-07

## Active plan: see `PLAN.md`

Full implementation plan with compute matrix, decision gates, parallel tracks (TTS bake-off / script gen / audio production), failure modes, and budget. **Read PLAN.md before resuming work.**

## Where we are

**Phase 0 complete.** Harness built, G0 gate passes (17/17 tests). Track B and C code complete. All committed.

**Phase 1 probe scripts written.** Ready to run.

- `scripts/kaggle/phase1_cosyvoice3.py` — CosyVoice 3 on Kaggle T4 (free)
- `scripts/modal/phase1_higgs_probe.py` — Higgs Audio v2.5 on Modal A10G (~$0.10-0.15)

## Next concrete action

**Step 1 — Run CosyVoice 3 on Kaggle:**
1. Create private Kaggle dataset `dan-carlin-ref`, upload `clip_56_200s_15s.wav`
2. Upload `scripts/kaggle/phase1_cosyvoice3.py` as a notebook, attach T4 GPU
3. Download `phase1_cosyvoice3/` output

**Step 2 — Run Higgs probe on Modal:**
```bash
modal volume put podcast-ai-data \
    data/dan_carlin_ref/clip_56_200s_15s.wav \
    data/dan_carlin_ref/clip_56_200s_15s.wav
modal run scripts/modal/phase1_higgs_probe.py --check  # preflight first
modal run scripts/modal/phase1_higgs_probe.py          # ~$0.15
```

Then download and apply G1 gate (see PLAN.md §5).

## Modal Credits
- Used: ~$1.69 of $30
- Remaining: ~$28
- Hard wall: stop and reassess if $20 of further spend doesn't yield a passing model

## References
- **Active plan:** `PLAN.md`
- **Completed work, model history:** `ARCHIVE.md`
- **Research findings & past experiments:** `RESEARCH.md`
