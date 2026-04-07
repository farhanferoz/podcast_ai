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
3. Fresh audio code extraction (batch_size=1, checkpointed — `scripts/extract_audio_codes.py`)
4. Fresh ICL pairing (`data/dan_carlin_training/train_icl.jsonl`)
5. Verified integrity: decode-transcribe sample matches JSONL text

Old v3 data backed up to `data/dan_carlin_training/_backup_v3/` and `output/dan_carlin_fullsft_icl_v3_backup/`.

## A/B Comparison Results

### v5 model (unfrozen code_predictor, epoch 2)
- Script: `scripts/generate_ab_comparison.py`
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
uv run python scripts/generate_chained_audio.py

# Train with ICL data (Full SFT)
cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/finetune_icl.py \
  --train_jsonl podcast_ai/data/dan_carlin_training/train_icl.jsonl \
  --output_model_path podcast_ai/output/dan_carlin_fullsft_icl \
  --num_epochs 10 --batch_size 1 --lr 2e-6 --grad_accum 16 \
  --no_freeze_code_predictor --sub_talker_weight 0.3

# Autoresearch (train + eval loop)
cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/autoresearch_train.py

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
| `scripts/generate_chained_audio.py` | Production chained generation |
| `scripts/finetune_icl.py` | ICL fine-tuning script |
| `scripts/autoresearch_train.py` | Train + eval orchestration |
| `/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS/` | Source audio (65 episodes) |

## Critical Reminders
- **Chunk size must match training data**: ~15-25 words (mean=21). Longer chunks degrade.
- **Do NOT freeze code_predictor** — use `--no_freeze_code_predictor --sub_talker_weight 0.3`. Freezing kills prosody (codec groups 1-15).
- **lr=2e-6** (not 2e-5) for Full SFT on 1.7B.
- **Vendor patches lost on `uv sync`** — qwen_tts patched for ICL on custom_voice. Re-patch installed package after sync.
- **`transformers` pinned to <5.0** (4.57.3). 5.x has breaking changes: removed `check_model_inputs`, `pad_token_id` attr, `ROPE_INIT_FUNCTIONS['default']`. Pin is in `audio_commons/pyproject.toml`.
- **Episode intros skip**: First 3 min is different narrator (`EXTRACT_OFFSET_S=180`).
