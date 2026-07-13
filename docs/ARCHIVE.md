# ARCHIVE.md — Completed Work & Historical Results

Moved from RESUME.md to reduce context. Read only when needed.

## Current Best Models

### v5 (unfrozen code_predictor — current)
| Run | Method | Data | Best Epoch | Composite | WavLM | Status |
|-----|--------|------|------------|-----------|-------|--------|
| **`dan_carlin_fullsft_icl`** | **Full SFT + ICL (unfrozen code_predictor)** | **1944 aligned ICL samples (v4)** | **epoch 2** | **0.7888** | **0.915** | **Best** |

Training: 5 epochs, early stopped at epoch 4 (patience=2). Best was epoch 2.
| Epoch | WavLM | WER | Composite | Loss |
|-------|-------|-----|-----------|------|
| 0 | 0.909 | 0.120 | 0.7853 | 5.234 |
| 1 | 0.914 | 0.139 | 0.7882 | 5.276 |
| **2** | **0.915** | **0.167** | **0.7888** | **5.285** |
| 3 | 0.902 | 0.133 | 0.7812 | 5.288 |
| 4 | 0.911 | 0.133 | 0.7867 | 5.290 |

### v4 (frozen code_predictor — archived)
| Run | Method | Data | Best Epoch | Composite | WavLM | Status |
|-----|--------|------|------------|-----------|-------|--------|
| `dan_carlin_fullsft_icl_v4_frozen_backup` | Full SFT + ICL (frozen code_predictor) | 1944 aligned ICL samples (v4) | epoch 0 | 0.7836 | 0.906 | Archived |

### v3 data (mismatched text-audio — archived)
| Run | Method | Data | Best Epoch | Composite | WavLM | Status |
|-----|--------|------|------------|-----------|-------|--------|
| `dan_carlin_fullsft_icl_v3_backup` | Full SFT + ICL | 1944 ICL samples (v3) | epoch 0 | 0.7881 | 0.913 | Archived |

Production checkpoint: `output/dan_carlin_fullsft_icl/checkpoint-epoch-2`
Production inference: ICL mode (`x_vector_only_mode=False`)

## Data Rebuild (2026-04-04)
Discovered v3 training data had mismatched text-audio pairs (text from one extraction, audio_codes from another, wav files from a third). Rebuilt everything from scratch:
1. Fresh chunk extraction from source episodes (1944 chunks)
2. Fresh Whisper transcription
3. Fresh audio code extraction (batch_size=1, checkpointed — `scripts/legacy/qwen3/extract_audio_codes.py`)
4. Fresh ICL pairing (`data/dan_carlin_training/train_icl.jsonl`)
5. Verified integrity: decode-transcribe sample matches JSONL text

Old v3 data backed up to `data/dan_carlin_training/_backup_v3/` and `output/dan_carlin_fullsft_icl_v3_backup/`.

## A/B Comparison Results

### v5 model (unfrozen code_predictor, epoch 2)
- Script: `scripts/legacy/qwen3/generate_ab_comparison.py`
- Original: `output/ab_comparison/original.wav` (186.2s from source episode)
- Generated: `output/ab_comparison/generated.wav` (123.5s, 12.6 min gen time)
- **Avg WavLM (gen vs original):** 0.846 across 21 chunks
- **WavLM (gen vs ref clip):** 0.840
- **MCD transition ratio:** 0.984 (near seamless, 1.0=perfect)
- **Avg F0 jump:** 4.1 Hz | **Avg energy jump:** 5.34 dB

### v5 with higher temperature (1.0/1.2) — not sufficient
- temperature=1.0, subtalker_temperature=1.2 (defaults: 0.9/0.9)
- Less monotone but transitions rougher (MCD 1.213 vs 0.984)
- Some chunks still monotone. Not a fix, just a trade-off knob.

### v4 model (frozen code_predictor) — archived
- Avg WavLM vs original: 0.850 | WavLM vs ref: 0.856
- **Monotone after ~30s** — caused by frozen code_predictor

### v3 model (mismatched data) — archived
- Monotone after ~30s (caused by mismatched training data)

## Fish S2 Setup (Completed)
- Installed in `/home/ff235/dev/fish-speech/` (separate venv, torch 2.8.0+xpu)
- Downloaded `fishaudio/s2-pro` (9.1GB) to `checkpoints/s2-pro/`
- Smoke test passed — zero-shot voice clone, single chunk
- **Performance fix**: Default `max_seq_len=32768` caused 32K*32K causal mask. Patched `inference.py`: `max_length=6144` in `init_model` + `from_pretrained`, `model.max_seq_len` in `generate()`. Result: 8.5s->1.35s/token (bf16) or 1.67s/token (int8).
- **GQA fix**: Removed `repeat_interleave` K/V expansion for SDPA path, using `enable_gqa=True`. Non-SDPA path (fast layers) still expands since manual attention doesn't support GQA.
- **Int8 quantization**: Ran `tools/llama/quantize.py` -> `checkpoints/s2-pro-int8/`. Weights 9.1GB->4.8GB. Smoke test passed at **10.0 GB** (vs 14.7 GB bf16). All 3 bf16 longform runs crashed (14.7 GB too large for unified memory).
- Built emotion tagger: `/home/ff235/dev/audio_commons/src/audio_commons/text/emotion_tagger.py`
- Two ref clips approved: calm (`clip_56_200s_15s.wav`) + dramatic (`style_ref_dramatic.wav`)

### Memory analysis (30 GB unified memory system)
- Int8 model + DAC + KV cache (6144): 10.0 GB (measured)
- OS + system baseline: 6.2 GB
- Peak during loading: ~22.8 GB (state dicts temporary)
- Peak during generation: ~16.5 GB (13.5 GB free — stable, doesn't grow with token count)
- Smoke test (int8, 120 tokens): PASSED

### Smoke test outputs
- bf16: `/home/ff235/dev/fish-speech/output/smoke_test_optimized.wav` (5.2s, RTF=31x)
- int8: `/home/ff235/dev/fish-speech/output/smoke_test_int8.wav` (5.7s, RTF=38x)

### OOM Root Causes (researched 2026-04-06)
1. **Causal mask**: `from_pretrained` already overrides `config.max_seq_len=6144` before model init, so mask is 6144^2 (35 MB), NOT 32K^2. This fix was already in place.
2. **XPU 4 GB single-allocation limit** — Intel Arc default per-allocation cap causes false OOM. Fix: `export UR_L0_USE_RELAXED_ALLOCATION_LIMITS=1`.
3. **KV cache 6144 vs 4096** — only 0.3 GB difference, not worth changing until we verify actual token count.

## Working Commands

```bash
# Generate chained audio (uses best checkpoint)
uv run python scripts/legacy/qwen3/generate_chained_audio.py

# Train with ICL data (Full SFT)
cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/legacy/qwen3/finetune_icl.py \
  --train_jsonl podcast_ai/data/dan_carlin_training/train_icl.jsonl \
  --output_model_path podcast_ai/output/dan_carlin_fullsft_icl \
  --num_epochs 10 --batch_size 1 --lr 2e-6 --grad_accum 16 \
  --no_freeze_code_predictor --sub_talker_weight 0.3

# Autoresearch (train + eval loop)
cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/legacy/qwen3/autoresearch_train.py

# ICL inference
model.generate_voice_clone(
    text=text, language="English",
    ref_audio="data/dan_carlin_ref/clip_56_200s_15s.wav",
    ref_text="all these sorts of little details...",
    x_vector_only_mode=False,
    max_new_tokens=int(len(text) * 2.0),
)
```

## Key Paths

| Path | Purpose |
|------|---------|
| `output/dan_carlin_fullsft_icl/checkpoint-epoch-2/` | Best model checkpoint (v5, unfrozen code_predictor) |
| `output/chained_test/full_chained_crossfade.wav` | Best chained audio (73s) |
| `data/dan_carlin_ref/clip_56_200s_15s.wav` | Reference audio (15s Dan Carlin) |
| `data/dan_carlin_ref/style_library.json` | 5 style ref clips (not used in production) |
| `data/dan_carlin_training/train_icl.jsonl` | ICL training data (1944 samples) |
| `data/dan_carlin_training/train_with_codes_v4.jsonl` | Audio codes (1944 samples, aligned) |
| `scripts/legacy/qwen3/generate_chained_audio.py` | Production chained generation |
| `scripts/legacy/qwen3/finetune_icl.py` | ICL fine-tuning script |
| `scripts/legacy/qwen3/autoresearch_train.py` | Train + eval orchestration |
| `/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS/` | Source audio (65 episodes) |

## Phase 3 — CosyVoice2 LoRA (2026-04-09)

### Phase 3.1 — Corpus build
- 62 episodes processed on Modal A10G, 73.2 hrs clean, 16,362 chunks
- Pipeline: energy VAD → WavLM speaker filter (96% Carlin) → macro-blocks → Whisper large-v3 → resegment → quality filter
- Pre-tokenised to Modal volume: `train_tokens.jsonl` (16,070), `val_tokens.jsonl` (292)
- Script: `scripts/data/build_carlin_corpus.py` (local), `scripts/modal/phase31_corpus_build.py` (Modal)

### Phase 3.2 v1 — LoRA training (LR=2e-6)
- 3000 steps, rank 32, alpha 64, batch 4×8, A10G
- val_loss: 3.94 → 3.85 (best step 1500) → plateau
- voice_sim: p01=0.897, p02=0.919, p03=0.927, mean=0.91
- **Human gate: FAIL** — style flat, no differentiation between analytical/dramatic/reflective
- Root cause: LR too low for 0.5B (was validated for 1.7B) + no contrastive style signal
- Eval audio: `output/phase3_eval/`
- Checkpoints: Modal volume `output/phase3_lora/checkpoints/`

### Phase 3.2 v2 — LoRA training (LR=2e-5) (2026-04-10)
- 3000 steps, rank 32, alpha 64, batch 4×8, A10G. Fresh start (no resume).
- val_loss: 3.74 → 3.68 (best step 1500) → mild overfit (3.69 at step 3000)
- train_loss: 3.82 → 3.42 (much faster convergence than v1)
- voice_sim: p01=0.886, p02=0.919, p03=0.914, mean=0.906
- **Human gate: voice quality PASS (better than baseline), style FAIL (still flat)**
- Confirmed LR was bottleneck for convergence but not for style
- Eval audio: `output/phase3_eval_v2/`
- Best checkpoint: Modal volume `output/phase3_lora/checkpoints/best_adapter` (step 1500)

### Phase 3.2 inference experiments (2026-04-10)
Two free inference-time experiments, no retraining:

**Instruct mode** — CosyVoice2's `inference_instruct2()` with style instructions + LoRA:
- analytical (calm/measured): 37.4s, voice_sim=0.882
- dramatic (intense/varied): 39.9s, voice_sim=0.895
- reflective (slow/thoughtful): 38.2s, voice_sim=0.908
- **Human gate: FAIL** — formulaic, generic prosody, not Carlin-specific style

**CFG beta sweep** — varying flow matching guidance strength with LoRA:
- beta 0.3/0.7/1.0/1.5 all ~26s, voice_sim 0.885-0.894
- **Human gate: FAIL** — no meaningful style variation across betas

**Conclusion: 8 voice-level approaches exhausted.** Style variation must come from script layer, not voice model. LoRA v2 kept for voice quality only.

| # | Approach | Result |
|---|----------|--------|
| 1 | Fish Speech LoRA (frozen code_predictor) | Monotone after 30s |
| 2 | Fish Speech LoRA (unfrozen code_predictor) | Better voice, flat style |
| 3 | Fish Speech mismatched data | Monotone |
| 4 | Fish S2 zero-shot | Dead end (memory) |
| 5 | CosyVoice2 LoRA v1 (LR=2e-6) | Flat style |
| 6 | CosyVoice2 LoRA v2 (LR=2e-5) | Better voice, flat style |
| 7 | CosyVoice2 instruct mode | Generic, not speaker-specific |
| 8 | CosyVoice2 CFG sweep | No effect |

### Phase 3.3 — emotion2vec clustering analysis (2026-04-10/11)

**Goal:** Test whether style-conditioned LoRA training is viable by checking if Carlin's speech has discrete style clusters that could be auto-labeled.

**Setup:** 1,944 Phase 2 chunks (Modal credits exhausted, so local data only), emotion2vec_base extraction on CPU (32 min, zero failures).

**Methods:**
- PCA → 32 dims (57.9% variance)
- GMM K=2..10 BIC sweep
- HDBSCAN at min_cluster_size 50/100/200
- UMAP 2D visualization

**Results:**
- GMM best K=2 (silhouette 0.17, marginal)
- HDBSCAN: **0 clusters at all settings, 100% noise**
- UMAP: one continuous blob, no density gaps

**Conclusion:** Carlin's speech style is a continuous manifold, not discrete categories. Discrete style labeling is a non-starter — forcing clusters would create arbitrary boundaries through dense regions, training on noisy labels = no signal = same flat output.

**Companion energy std check:**
- Frame-level energy std: 19.0 dB PASS (threshold 13 dB)
- Cross-chunk energy std: 3.4 dB FAIL
- Style variation IS in the data but it's continuous and within-chunk, not between-chunk

**Files:** `output/style_embeddings/emotion2vec_embeddings.npy`, `umap_clusters.png`, `metadata.json`

### Phase 3 final conclusion (2026-04-11)
CosyVoice2 cannot produce style variation. Three independent lines of evidence:
1. 8 failed voice-level training/inference experiments
2. emotion2vec clustering finding no discrete structure
3. Architectural analysis (LM-based prosody collapses to mean by design)

**Pivot decision:** Move to StyleTTS2 (Phase 4 in PLAN.md). StyleTTS2 has explicit, named, continuous style controls (`embedding_scale`, `beta`, stochastic diffusion) — architecturally designed to resist mode collapse.

LoRA v2 checkpoint kept on Modal volume `output/phase3_lora/checkpoints/best_adapter` for potential reuse if StyleTTS2 voice quality regresses.

## Phase 4A — StyleTTS2 zero-shot probe (2026-04-11)

### Goal
Verify StyleTTS2's continuous style controls produce audibly distinct deliveries on a Carlin reference clip BEFORE committing training compute.

### Setup
- Kaggle T4 (free), `yl4579/StyleTTS2` LibriTTS pretrained checkpoint
- Reference: `data/dan_carlin_ref/clip_56_200s_15s.wav` (first 10s, trimmed)
- Sweep: `embedding_scale` ∈ {0.5, 1.0, 1.5, 2.0} × `beta` ∈ {0.3, 0.5, 0.7, 0.9}, alpha=0.3
- 48 wavs (3 passages × 16 combos), 5 diffusion steps

### Bugs hit and fixed during script development
1. P100 vs T4 — Kaggle assigned P100 (sm_60), incompatible with PyTorch's sm_70+ requirement. Fix: pass `--accelerator NvidiaTeslaT4` as CLI flag (metadata field is ignored).
2. PyTorch 2.6 weights_only check — needed monkey-patch for trusted HF checkpoints.
3. `build_model` requires real `text_aligner`/`pitch_extractor`/`bert` (cannot be None) — sub-models bundled in repo at `Utils/`, loaded via `load_ASR_models`/`load_F0_models`/`load_plbert`.
4. Initial inference function passed `ref_s` (128-dim style_encoder output) but StyleTTS2 demo uses `torch.cat([ref_s, ref_p], dim=1)` (256-dim).
5. PLBERT 512 token limit blocked long passages — fix: use `LFinference` (sentence-by-sentence with `s_prev` style consistency).

### Result: FAIL G4A (human listen, 2026-04-11)
- All 16 combos sound very similar
- Voice close to Carlin but not as good as CosyVoice2 LoRA fine-tune
- Style "slow & formulaic" — LibriTTS audiobook prior dominates
- es=2.0/b=0.9 collapses after ~50s due to s_prev drift accumulation

### Conclusion
Zero-shot StyleTTS2 fails. Hypothesis: it's a wrong-style-space problem (LibriTTS audiobook readers, not Carlin), not an architectural flatness problem. Fine-tuning the F0/duration/style-encoder modules on Carlin should fix it. → Phase 4B.

### Files
- Output sweep: `output/phase4a/phase4a_styletts2/` (48 wavs)
- Kaggle script: `scripts/kaggle/phase4a_styletts2_probe.py`

## Phase 4B — StyleTTS2 finetune on Carlin (2026-04-11/12)

### Setup
- Modal A100-80GB (after L40S/A10G/A100-40 OOM trials), $4.92/hr effective
- Data: 12,899 chunks ≤20s ≤510 phoneme tokens (from 16,070 total Phase 3.1 corpus)
- Config: 2 epochs, batch=4, max_len=400, diff_epoch=0, joint_epoch=99 (no SLM joint)
- Pretrained: LibriTTS `epochs_2nd_00020.pth` (735 MB)

### Cost (lessons in PLAN.md §Phase 4B)
- Failed shake-down launches: $5.21 (GPU sizing/OOMs/bugs)
- Successful training: $11.11 across 2026-04-11/12
- **Total: ~$16.32** (under $20 hard wall)

### Training summary
- 6,448 total steps over ~3.2 hours
- Final train loss: ~0.32 | val loss: 0.396 | Diff Loss: ~0.5 | Sty Loss: ~0.06
- Diffusion training active from step 0 (key difference from Phase 4A zero-shot)
- Checkpoints: `output/phase4b/run2/epoch_2nd_00000.pth` and `epoch_2nd_00001.pth` (2.1 GB each)

### Eval (autonomous)
- Local CPU inference, 48/48 wavs generated, 0 errors, ~30 min wall
- Output: `output/phase4b/eval/`
- **Quantitative signal:** duration spread 45% on the same text (78s → 114s) — much wider than Phase 4A baseline. Suggests diffusion produces meaningfully different prosody at different parameters.

### Gate G4B result (2026-04-12): FAIL
- Duration spread 45% confirms diffusion produces different prosody at different params
- Human listen: variation NOT audible as meaningful style differentiation
- Voice quality below CosyVoice2 LoRA
- Root cause: continuous single-speaker manifold (emotion2vec: 0 clusters, 100% noise)
- **Phase 4 CLOSED.** CosyVoice2 LoRA (Phase 3.2 v2) is the production voice model. Style variation → script layer.

## Critical Reminders
- **Chunk size must match training data**: ~15-25 words (mean=21). Longer chunks degrade.
- **Do NOT freeze code_predictor** — use `--no_freeze_code_predictor --sub_talker_weight 0.3`. Freezing kills prosody (codec groups 1-15).
- **lr=2e-6** (not 2e-5) for Full SFT on 1.7B.
- **Vendor patches lost on `uv sync`** — qwen_tts patched for ICL on custom_voice. Re-patch installed package after sync.
- **`transformers` pinned to <5.0** (4.57.3). 5.x has breaking changes: removed `check_model_inputs`, `pad_token_id` attr, `ROPE_INIT_FUNCTIONS['default']`. Pin is in `audio_commons/pyproject.toml`.
- **Episode intros skip**: First 3 min is different narrator (`EXTRACT_OFFSET_S=180`).
