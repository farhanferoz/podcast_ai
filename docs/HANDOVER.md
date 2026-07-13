# HANDOVER.md — Voice Synthesis R&D Summary

**Project:** Podcast AI — long-form (~60 min) single-narrator podcast generation in Dan Carlin's voice and style  
**Date:** 2026-04-12  
**Status:** Voice model locked. Moving to production pipeline (Phase 5).

---

> **Editor's note (2026-06-06):** Local Qwen3-era checkpoint weights referenced below were pruned (see CHANGELOG.md); eval wavs and training logs are retained. The §9 path *output/dan_carlin_fullsft_icl/checkpoint-epoch-2/* was already absent before pruning (only epoch-4 existed). Also note: §3 records the runner-up base as "Fish Speech S2", but the on-disk checkpoint config identifies `qwen3_tts`, and the flags cited (sub_talker, code_predictor) are Qwen3-TTS concepts — treat the §3 base-model label with caution.


## 1. Objective

Generate ~60 min single-narrator podcast episodes that:
- Sound like Dan Carlin (voice_sim >= 0.75 vs reference)
- Have stylistic range (calm analytical → dramatic intensity → reflective)
- No drift, quality decay, or intelligibility loss over the full episode

## 2. Production voice model (decided)

**CosyVoice2-0.5B LoRA** — Phase 3.2 v2 checkpoint at step 1500.

| Property | Value |
|---|---|
| Base model | CosyVoice2-0.5B (Alibaba, Apache 2.0), Qwen2 LM backbone + flow-matching decoder |
| Method | LoRA (rank 32, alpha 64) on Qwen2 attention + MLP projections. Decoder & vocoder frozen. |
| Learning rate | 2e-5 (10x higher than v1; v1 at 2e-6 converged too slowly for 0.5B) |
| Best checkpoint | Step 1500 of 3000 (val_loss 3.68, mild overfit after) |
| Effective batch | 4 samples x 8 grad_accum = 32 |
| Training data | 16,070 chunks from 62 Dan Carlin episodes (~73 hrs clean audio) |
| GPU | Modal A10G |
| voice_sim | 0.906 (WavLM cosine vs 15s Carlin reference) |
| Human gate | PASS — "better than baseline" |
| Inference | Zero-shot voice clone: text + reference clip -> wav (24 kHz) |
| Checkpoint | Modal volume `output/phase3_lora/checkpoints/best_adapter` |

**Style variation decision:** Comes from the *script layer* (sentence structure, rhetorical devices, pacing), NOT the voice model. See Section 5 for why.

---

## 3. Runner-up: Fish Speech S2 Full SFT

Achieved higher voice_sim on short clips but lost on long-form human eval.

| Property | Value |
|---|---|
| Base model | Fish Speech S2 (DualAR, 1.7B) |
| Method | Full SFT (all weights), ICL inference mode |
| Learning rate | 2e-6 (correct for 1.7B — higher destroys it) |
| Critical flag | `--no_freeze_code_predictor --sub_talker_weight=0.3` (freezing kills prosody) |
| Best checkpoint | Epoch 2 of 5 (early stopped at 4) |
| Training data | 1,944 aligned ICL samples (v4 — required full rebuild after data mismatch) |
| voice_sim | 0.915 (WavLM) |
| Composite | 0.7888 (WavLM*0.6 + UTMOS/5*0.4) |
| Inference | Chained, ~20-word chunks, ICL mode (previous chunk conditions next) |
| Checkpoint | `output/dan_carlin_fullsft_icl/checkpoint-epoch-2/` |

**Why it lost:** Exposure bias drift on long-form. Teacher forcing during training vs autoregressive at inference creates accumulated error. By minute 30+ quality degrades. CosyVoice2 LoRA stays stable across a full episode.

---

## 4. All experiments conducted (chronological)

### Fish Speech S2 era (Phases 1-2, pre-April 2026)

| # | Experiment | Model | Method | Result | Why it failed/succeeded |
|---|---|---|---|---|---|
| 1 | v3 data training | Fish S2 1.7B | Full SFT, frozen code_predictor | Monotone after 30s | Training data had text/audio/codes from 3 different pipeline runs |
| 2 | v4 data, frozen code_predictor | Fish S2 1.7B | Full SFT | voice_sim 0.906, monotone | Frozen code_predictor can't learn prosody (groups 1-15) |
| 3 | v4 data, unfrozen code_predictor | Fish S2 1.7B | Full SFT + sub_talker_weight=0.3 | **voice_sim 0.915** | Best Fish model. Good voice but flat style. |
| 4 | Higher temperature (1.0/1.2) | Fish S2 1.7B | Inference-only | Rougher transitions, same style | Trade-off knob, not a fix |
| 5 | Long chunks (30-60s) | Fish S2 1.7B | Full SFT | 20 wpm (target 150) | Model learned excessive slowness from long training chunks |
| 6 | Text-prefix style tags | Fish S2 1.7B | SFT with `[CALM]`/`[DRAMATIC]` | Model spoke tags aloud | ICL dominates any tag effect |
| 7 | Multi-ref switching | Fish S2 1.7B | Inference-only | Jarring transitions | Abrupt ref-clip switches heard as broken, not style shifts |
| 8 | Sampling param variation | Fish S2 1.7B | Inference-only | Less variation than baseline | temperature/rep_penalty not effective levers |
| 9 | Combined multi-ref + sampling | Fish S2 1.7B | Inference-only | Same as multi-ref | Stacked approaches don't compound |

### CosyVoice2 era (Phase 3, April 2026)

| # | Experiment | Method | Result | Why it failed/succeeded |
|---|---|---|---|---|
| 10 | Zero-shot probe | CosyVoice2-0.5B, no training | voice_sim 0.894-0.914, style flat | Style flatness expected at zero-shot |
| 11 | LoRA v1 (LR=2e-6) | LoRA rank 32, 3000 steps | voice_sim 0.91, style flat | LR too conservative for 0.5B (was tuned for 1.7B) |
| 12 | **LoRA v2 (LR=2e-5)** | LoRA rank 32, 3000 steps | **voice_sim 0.906, voice PASS** | **Production model.** Style still flat. |
| 13 | Instruct mode + LoRA | `inference_instruct2()` with style prompts | Generic TTS prosody | Instruction mechanism doesn't produce speaker-specific style |
| 14 | CFG beta sweep | Flow matching guidance 0.3/0.7/1.0/1.5 | No style variation | CFG affects speaker similarity, not prosodic style |

### StyleTTS2 era (Phase 4, April 2026)

| # | Experiment | Method | Result | Why it failed |
|---|---|---|---|---|
| 15 | Zero-shot probe (4A) | LibriTTS pretrained, Carlin ref clip | All 16 combos sound similar | LibriTTS audiobook prior dominates; wrong style space |
| 16 | Finetune on Carlin (4B) | A100-80GB, 2 epochs, 12,899 chunks | Duration spread 45%, human FAIL | Quantitative variation present but not audible as distinct style |

### Analytical experiments

| # | Experiment | Method | Result | Implication |
|---|---|---|---|---|
| 17 | emotion2vec clustering | HDBSCAN + GMM on 1,944 chunks | **0 clusters, 100% noise** | Carlin's prosody has no discrete modes — continuous manifold |
| 18 | Cross-chunk energy std | Frame energy analysis | 3.4 dB (threshold 13 dB) | Style variation is within-chunk, not between-chunk |

---

## 5. Why voice-level style variation failed (root cause)

Three independent lines of evidence converge:

1. **Experimental:** 16 voice-level experiments across 3 architectures (Fish S2, CosyVoice2, StyleTTS2) — none produced audible style differentiation that passes human gate.

2. **Statistical:** emotion2vec embeddings of 1,944 Carlin chunks form one continuous blob. HDBSCAN finds 0 clusters at all settings (100% classified as noise). GMM best-fit K=2 has silhouette 0.17 (marginal). There are no discrete style modes to learn.

3. **Architectural:** CosyVoice2's LM-based prosody collapses to the speaker mean. StyleTTS2's explicit diffusion controls produce measurable but not *audibly meaningful* variation on single-speaker data. The problem is in the data distribution, not model capacity.

**The root cause:** Dan Carlin's prosody is a continuous single-speaker manifold. Cross-chunk energy std is only 3.4 dB (needs >13 dB for discrete style conditioning per arXiv:2603.10904). Style variation exists within chunks but averages out at the chunk level. No architecture can produce discrete style modes from a distribution that doesn't have them.

**Production decision:** Style variation comes from the **script layer** — sentence length, pacing, rhetorical questions, bridge sentences, paragraph structure. The voice model delivers whatever the script says with consistent Carlin timbre.

---

## 6. Key bugs and hard-won lessons

### Data integrity
- **v3 data mismatch:** JSONL text, audio_codes, and wav files came from 3 different pipeline runs. Caused monotone output. Fix: full pipeline rebuild with verification (decode → transcribe → compare). See `RESEARCH.md §Data Integrity`.
- **Always verify alignment:** Decode a sample of audio_codes, Whisper-transcribe, compare to JSONL text field before training.

### Fish Speech S2 specific
- **Frozen code_predictor kills prosody:** code_predictor controls codec groups 1-15 (fine audio detail). Even 0.6% weight drift produces unintelligible audio. BUT freezing it during SFT kills all prosodic variation. Solution: `--no_freeze_code_predictor --sub_talker_weight=0.3`.
- **Vendor SFT bugs (3 critical):** Double label-shift, missing text_projection, sub-talker mask misalignment. All fixed in our code, not upstream.
- **LR 2e-6 for 1.7B, 2e-5 for 0.5B:** Scale matters. Community-validated.

### CosyVoice2 specific
- **LoRA wrapping level matters:** Must wrap `Qwen2Model` (not `Qwen2Encoder`). CosyVoice2's forward hardcodes `self.llm.model.model.embed_tokens`.
- **PEFT incompatibility:** `get_peft_model()` fails because Qwen2Encoder is not PreTrainedModel. Use `peft.tuners.LoraModel` directly with `task_type=None`.
- **Pre-tokenise corpus:** ONNX speech tokenizer takes 1.3s/chunk on CPU. 16K chunks = 5.8 hrs single-threaded. ThreadPoolExecutor 16 workers → 29 min. Save to JSONL.

### StyleTTS2 specific
- **PLBERT 512 token limit:** Blocks long passages. Use `LFinference()` (sentence-by-sentence with `s_prev`).
- **GPU sizing:** A10G OOMs at batch=8. A100-40 OOMs at batch=8. Need A100-80GB or reduce batch to 4.
- **diff_epoch=0 required:** Must train diffusion from step 0, not delayed. joint_epoch=99 skips SLM joint (not needed for our use case).

### Infrastructure
- **Modal GPU spec mistakes cost ~$5:** `gpu="A100"` defaults to A100-80GB at $4/hr. Always be explicit (`"A100-40GB"`, `"L40S"`). Default CPU/memory adds ~$1.85/hr overhead.
- **Kaggle P100 incompatibility:** PyTorch needs sm_70+. Always force T4 via `"accelerator": "nvidiaTeslaT4"`.
- **Intel Arc XPU limits:** 28.5GB shared memory, no flash-attention, 4GB single-allocation cap. Too small for >3B AR models.

---

## 7. Training data

| Dataset | Size | Source | Used by |
|---|---|---|---|
| Phase 2 ICL data | 1,944 chunks, 245 min, 24 episodes | Dan Carlin Hardcore History | Fish S2 Full SFT |
| Phase 3 corpus | 16,070 train + 292 val chunks, 73 hrs, 62 episodes | Same source, larger extraction | CosyVoice2 LoRA, StyleTTS2 finetune |
| Phase 4B filtered | 12,899 chunks (<=20s, <=510 phoneme tokens) | Subset of Phase 3 | StyleTTS2 finetune |

**Corpus pipeline:** energy VAD → WavLM speaker filter (96% Carlin) → macro-blocks → Whisper large-v3 → resegment at sentence boundaries → quality filter (SNR, rate, duration). Episode intros skipped (first 3 min is different narrator).

---

## 8. Compute spent

| Phase | Platform | GPU | Cost | Outcome |
|---|---|---|---|---|
| Phase 0 (harness) | Local | Intel Arc | $0 | Eval pipeline built |
| Phase 1 (zero-shot probes) | Kaggle T4 | Free | $0 | CosyVoice2 advances, Chatterbox eliminated |
| Phase 2 (long-form bake-off) | Modal A10G | A10G | ~$3-5 | CosyVoice2 passes G2 (no drift at 998s) |
| Phase 3.1 (corpus build) | Modal A10G | A10G | ~$3 | 16,362 chunks, 73 hrs clean |
| Phase 3.2 (LoRA v1+v2) | Modal A10G | A10G | ~$5-10 | **v2 = production model** |
| Phase 4A (StyleTTS2 probe) | Kaggle T4 | Free | $0 | FAIL |
| Phase 4B (StyleTTS2 finetune) | Modal A100-80GB | A100-80 | ~$16.32 | FAIL |
| **Total** | | | **~$30-35** | |

Two Modal workspaces used:
- jordanelridge31: ~$50 ($30 free + $20 over) — Phases 1-3
- intellicommtech: ~$16.32 of $30 free credit — Phase 4B

---

## 9. Key file paths

| Path | What |
|---|---|
| `output/phase3_lora/checkpoints/best_adapter` | **Production checkpoint** (Modal volume, step 1500) |
| `output/dan_carlin_fullsft_icl/checkpoint-epoch-2/` | Fish S2 runner-up checkpoint |
| `data/dan_carlin_ref/clip_56_200s_15s.wav` | 15s Carlin reference clip for inference |
| `data/carlin_corpus_modal/phase3_corpus/chunks/` | 16,362 training wavs (12 GB) |
| `scripts/modal/phase3_cosyvoice2_lora.py` | CosyVoice2 LoRA training script |
| `scripts/legacy/qwen3/finetune_icl.py` | Fish S2 ICL training script |
| `scripts/legacy/qwen3/generate_chained_audio.py` | Fish S2 chained inference |
| `output/phase4b/eval/` | StyleTTS2 finetune eval (48 wavs, archive) |
| `output/style_embeddings/` | emotion2vec analysis outputs |

---

## 10. What's next (Phase 5)

1. Pull CosyVoice2 LoRA checkpoint from Modal to local
2. Build `src/podcast_ai/voice/synthesizer.py` — abstract TTS interface
3. Build `src/podcast_ai/voice/backends/cosyvoice.py` — CosyVoice2 LoRA backend
4. Build script generation pipeline (Track B) — style comes from here
5. Build audio post-production pipeline (Track C)
6. Gate G5: one full Bronze Age Collapse episode, end-to-end

---

## 11. References

- `PLAN.md` — full phase-by-phase plan with decision gates
- `RESEARCH.md` — detailed findings, architecture notes, training logs
- `ARCHIVE.md` — historical checkpoints, A/B comparison data, working commands
- `CLAUDE.md` — project conventions and dev commands
- arXiv:2603.10904 — "When Fine-Tuning Fails" (energy std threshold for style)
- arXiv:2509.17021 — exposure bias in chained TTS
