# RESEARCH.md — Findings & Development Log

Organized by topic. This is the institutional memory — what we tried, what worked, what failed, and why.

## Voice Cloning Modes (Qwen3-TTS)

- **x_vector_only_mode=True**: Captures only timbre. Monotone delivery. Not suitable for narration.
- **x_vector_only_mode=False (ICL mode)**: Captures timbre + prosody + style from ref_audio. Requires ref_text (transcript of ref_audio). **This is the production inference mode.**
- **custom_voice**: No ref audio at inference → flat delivery, doesn't capture style. Worst of all modes.
- Fine-tuned ICL > zero-shot ICL > x_vector > custom_voice (human listening verdict).
- Ref clip selection matters: dramatic clips transfer more dramatic style.
- 15s ref clip is optimal (official 10-20s, plateau at 15s, instability >30s).

## Fine-Tuning: What Works

### Validated parameters
- **Method**: Full SFT with frozen code_predictor (NOT LoRA — Full SFT beats LoRA: composite 0.7881 vs 0.7827)
- **Learning rate**: 2e-6 (community-validated for 1.7B). Higher LR (2e-5) causes noise, EOS forgetting, gibberish. Validated by @fumyou13, @rekuenkdr, @dariox1337.
- **Scheduler**: Cosine annealing with 10% linear warmup
- **Frozen layers**: All `code_predictor` parameters (88 params). See critical finding below.
- **Sub-talker loss weight**: 0.0 (disabled)
- **Batch size**: 1 with grad_accum=16 for Full SFT on Arc GPU (bs=2 OOMs with optimizer states)
- **Speaker embedding**: Normalize from ~17.5 to ~0.54 (codec avg norm) at checkpoint save
- **Composite metric**: `WavLM * 0.6 + UTMOS/5 * 0.4`

### CRITICAL: Freeze code_predictor during SFT
The code_predictor generates codec streams 1-15 (fine audio detail). Even ~0.6% relative weight drift produces completely unintelligible audio (WavLM drops from 0.90+ to 0.31). Proven via hybrid test:
- SFT talker weights + base code_predictor = WavLM 0.836 with perfect Whisper
- Base talker + SFT code_predictor = garbage

The official `sft_12hz.py` sub-talker mask is broken (misaligned), which ironically prevented the sub-talker from learning — our FIX 3 corrected the alignment, making the sub-talker train effectively, which then destroyed it. Fix: `--freeze_code_predictor` + `--sub_talker_weight 0.0`.

### Loss-quality decoupling
Loss keeps improving but audio quality can degrade. Must evaluate perceptually at every checkpoint, never trust loss alone (confirmed by arXiv:2603.10904).

## Fine-Tuning: Training Runs

### v3: First working run (321 chunks, 41 min, 9 episodes)
10 epochs, lr=2e-6, frozen code_predictor, batch_size=2, grad_accum=4.
All epochs intelligible (WavLM 0.90-0.92). Best: epoch 5 (composite=0.7210, WavLM=0.921).

### v4: Expanded data (1944 chunks, 245 min, 24 episodes)
Non-ICL training (text → audio only). Autoresearch early-stopped at epoch 7. Best: **epoch 4** (composite=0.7795, WavLM=0.899). Long-form generation holds quality over 70s.

### ICL training: Context-conditioned (1944 ICL samples)
Training with (preceding_chunk_audio + text → target_audio) — the VALL-E paradigm. Each sample includes predecessor's text + audio codes as ICL context. 24 first-in-episode chunks use ref clip, 1920 paired with predecessor.

- **sft_icl (LoRA)**: 9 epochs, best epoch 6 (composite=0.7827)
- **fullsft_icl (Full SFT)**: 3 epochs (early-stopped), best epoch 0 (composite=0.7881). Started from base model, not v4. Sequences ~2x longer (mean=260 positions), ~48 min/epoch, VRAM 13.4GB.

## Style Variation (UNSOLVED — all voice-level approaches failed)

Dan Carlin varies dramatically within episodes (calm → building → explosive → reflective). Tested 6 approaches, all rejected:

1. **v5: Long chunks (30-60s)** — Model learned excessive slowness (20 wpm vs 150 wpm target). 547 chunks, 259 min. Don't use.
2. **v6: Text-prefix style tags** — `[CALM]`, `[DRAMATIC]` etc. prepended to text. Tags from GMM clustering on 12 audio features. Model speaks tags aloud. ICL dominates any tag effect. Rejected.
3. **Multi-ref switching** — Different ref clip per section style (5 styles: calm/building/dramatic/intense/reflective). Creates abrupt, jarring transitions. First section often monotone.
4. **Sampling param variation** — Varying temperature/rep_penalty per style. Less variation than baseline. Not effective.
5. **Combined (multi-ref + sampling)** — Same transition problem as multi-ref alone.
6. **CosyVoice2 LoRA SFT on unlabeled Carlin speech (2026-04-09)** — LoRA rank 32 on Qwen2-0.5B LM backbone, trained on 16K chunks (73 hrs), 3000 steps. Voice quality preserved (sim 0.91) but style completely flat — p01 (analytical), p02 (dramatic), p03 (reflective) sound identical in delivery. Root cause: no contrastive style signal in training data. The model learned Carlin's average voice distribution, not when to be emphatic vs calm.

**Key finding**: Metrics and human perception diverge. Higher F0 spread does NOT equal better. Humans hear abrupt ref-clip switches as broken transitions, not natural style shifts.

**Conclusion (2026-04-12, REVISED 2026-04-13)**: Style variation failed on all SFT/LoRA-trained models across CosyVoice2 and StyleTTS2. Root cause: SFT/LoRA collapse to the mean of single-speaker data. Script-layer style is confirmed as the fallback.

**However:** Experiment #2 (text-prefix tags) was conducted on our SFT'd Fish S2, which likely destroyed the base model's GRPO alignment. The base S2-Pro (4.4B, GRPO-aligned) has built-in instruction tag support with 88-93% adherence — this was never tested for Carlin style variation. See "Gemini Report Analysis" section below.

**Production approach (current)**: CosyVoice2 LoRA for voice quality + script-layer style. Pending: Phase 4.5 probe of base S2-Pro GRPO tags.

## Chained Audio Generation

Production pipeline for long-form output:
- **Key constraint**: Chunk sizes must match training data (~15-25 words, mean=21). Longer chunks (50+) produce degraded audio.
- Auto-conditioning chain: each chunk uses previous chunk's output as ICL context.
- 200ms crossfade between chunks.
- Tested: 73s, 11 chunks, 5 tonal styles. Best audio produced so far (user confirmed).
- Script: `scripts/legacy/qwen3/generate_chained_audio.py`

### Transition quality
MCD ratio 1.72 (slightly above 1.5 jarring threshold). Worst at style boundaries (calm→building, 33dB energy jump at ~19.3s). Potential improvements: breath insertion (100-300ms), longer crossfade (500ms), volume normalization, background music at transitions.

## Bugs Found & Fixed in Qwen3-TTS

1. **Double label-shift** (QwenLM/Qwen3-TTS#179): Official `sft_12hz.py` shifts labels manually AND HuggingFace shifts internally → one-position misalignment. Fixed by removing manual shift. Official fix commit `022e286` is also wrong per @sleepbro.
2. **Missing text_projection** (QwenLM/Qwen3-TTS#188): Training skips a projection layer used during inference → train/inference mismatch. Fixed by adding `model.talker.text_projection()`.
3. **Sub-talker mask misalignment**: Official script uses `codec_mask[:, :-1]` for hidden states but `codec_mask` (unshifted) for codec_ids — different number of elements. Fixed to use `codec_mask[:, 1:]` for both.
4. **torchcodec crash on XPU**: torchaudio 2.11 imports torchcodec (CUDA-only .so files) at module level. Fixed with stub module in `audio_commons/separation.py`.
5. **Speaker embedding normalization**: Raw norm ~17.5, codec avg ~0.54. 32x oversized embedding overwhelms attention → garbage.
6. **LoRA checkpoint keys**: `base_layer.weight` not renamed to `weight` after merge_adapter → 231 missing keys at load.

## Data Preparation

- **Source audio**: `/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS/` (65 episodes)
- **Episode intros are NOT Dan Carlin**: First ~3 minutes have a different narrator. Skip with `EXTRACT_OFFSET_S = 180`.
- **Demucs not critical**: Middle sections have minimal background music. Demucs separation barely changed RMS values.
- **Current training data**: 1944 short chunks (5-15s, 245 min) from 24 episodes, Whisper transcribed, 24kHz mono.
- **ICL data**: Same 1944 chunks with predecessor pairing. 24 first-in-episode use ref clip, 1920 paired with preceding chunk.
- **Failed data**: 547 long chunks (30-60s) — v5 trained excessive slowness. Style-tagged data — v6 tags spoken aloud.
- **Ref audio**: `data/dan_carlin_ref/clip_56_200s_15s.wav` (15s, verified Dan Carlin narration from 3:20 into episode 56)

## CosyVoice2 LoRA Fine-Tuning (2026-04-09)

### Architecture
CosyVoice2 model structure for LoRA:
- `cosyvoice.model.llm` → CosyVoiceLLM (nn.Module)
- `cosyvoice.model.llm.llm` → Qwen2Encoder (nn.Module, NOT PreTrainedModel)
- `cosyvoice.model.llm.llm.model` → Qwen2ForCausalLM
- `cosyvoice.model.llm.llm.model.model` → Qwen2Model ← **LoRA wraps here**

Must wrap Qwen2Model (not Qwen2Encoder) because CosyVoiceLLM.forward hardcodes `self.llm.model.model.embed_tokens`. Wrapping at any other level breaks this path.

PEFT `get_peft_model()` fails because Qwen2Encoder is not PreTrainedModel. Use `peft.tuners.LoraModel` directly with `task_type=None`.

### Speech tokenization
- Text: `cosyvoice.frontend.tokenizer.encode(text, add_special_tokens=False)`
- Speech: `cosyvoice.frontend.speech_tokenizer_session.run(None, {"feats": mel_np, "feats_length": len_np})` — ONNX, CPU only, returns single output `indices`
- Mel features: `whisper.log_mel_spectrogram(audio_16k, n_mels=128)` → shape `[128, T]`, unsqueeze → `[1, 128, T]`

### Training v1 results
- LR=2e-6, rank 32, alpha 64, 3000 steps, batch 4 × grad_accum 8
- 16,070 train / 292 val chunks (73 hrs total)
- val_loss: 3.94 (step 500) → 3.85 (step 1500, best) → 3.86 plateau
- voice_sim: 0.897/0.919/0.927 (p01/p02/p03), mean 0.91
- Style: flat — no audible differentiation between passages
- VRAM: 10.4 GB / 23.7 GB (44%) on A10G
- Step time: ~6s/step

### Training v2 results (LR=2e-5, 2026-04-10)
- LR=2e-5 (10x v1), rank 32, alpha 64, 3000 steps, batch 4 × grad_accum 8
- val_loss: 3.74 → 3.68 (step 1500, best) → 3.69 (mild overfit)
- train_loss: 3.82 → 3.42 (much faster descent than v1)
- voice_sim: 0.886/0.919/0.914 (p01/p02/p03), mean 0.906
- **Voice quality PASS** — noticeably better than zero-shot baseline
- **Style: still flat** — confirmed with A/B against real Carlin analytical/dramatic/reflective clips
- Higher LR would overfit faster, not improve style (val already rising at step 2000)

### Inference experiments (2026-04-10)
Two free inference-time tests, no retraining:

**Instruct mode** (`inference_instruct2` with style instructions + LoRA):
- Analytical/dramatic/reflective instructions on same text
- Result: formulaic, generic prosody. Not Carlin-specific style variation.
- CosyVoice2's instruction mechanism works but produces generic TTS style, not speaker-specific style.

**CFG beta sweep** (flow matching guidance 0.3/0.7/1.0/1.5):
- `cosyvoice.model.flow.decoder.inference_cfg_rate` is the attribute
- No meaningful style variation across beta values
- CFG primarily affects speaker similarity, not prosodic style

### Key lessons
- **LR 2e-6 is too low for 0.5B**: Was validated for Fish Speech 1.7B. 2e-5 converges well.
- **Pre-tokenise corpus offline**: ONNX speech tokenizer takes ~1.3s/chunk on CPU. 16K chunks = 5.8 hrs single-threaded. ThreadPoolExecutor with 16 workers → 29 min. Save to JSONL on volume, load at training time.
- **Style needs contrastive signal**: Unlabeled SFT teaches the model's average voice, not style differentiation. 8 approaches failed (see ARCHIVE.md).
- **LoRA rank 32 is sufficient**: Research (LoRP-TTS, TTS-Hub) shows diminishing returns above r=16. Not the bottleneck.
- **Instruct mode is generic**: CosyVoice2's instruction conditioning produces generic TTS style, not speaker-learned style variations.
- **Relevant paper**: "When Fine-Tuning Fails" (arXiv:2603.10904, Mar 2026) — acoustically homogeneous single-speaker data causes LoRA to overfit narrow manifolds. Energy std > 13 dB needed for style.

### Script
`scripts/modal/phase3_cosyvoice2_lora.py`
- `--preprocess` — pre-tokenise corpus (run once, ~29 min)
- `--smoke-test-flag` — 10 steps on 32 chunks
- `--train` — full training
- `--evaluate` — generate p01-p03 baseline + LoRA, compute voice_sim
- `--experiment` — instruct mode + CFG beta sweep inference tests

## emotion2vec Clustering Analysis (2026-04-10/11)

### Setup
- 1,944 Carlin chunks (Phase 2 training data, locally available — Modal credits exhausted)
- emotion2vec_base (FunASR, 768-dim utterance embeddings)
- 32 min CPU extraction, zero failures
- PCA → 32 dims (57.9% variance)
- GMM K=2..10 BIC sweep + HDBSCAN validation

### Results
- **GMM BIC**: Best K=2 (silhouette 0.17 — marginal). All higher K worse.
- **HDBSCAN**: **0 clusters at all settings** (min_cluster_size 50/100/200) — 100% noise
- **UMAP 2D**: One continuous blob, no density gaps
- The K=2 GMM split is just slicing a gradient (62/38 split, same word counts)

### Implications
**Carlin's speech style is a continuous manifold, not discrete categories.** This conclusively rules out discrete style labeling approaches:
- Forcing K=5 clusters would create arbitrary boundaries through dense regions
- Training on noisy labels = no contrastive signal = same flat output as unlabeled
- emotion2vec is the strongest available speech-style representation; if it can't find structure, hand-crafted features won't either

This is the third independent line of evidence (after 8 failed voice-level training experiments and inference-time experiments) that Carlin's style cannot be captured via discrete categories within CosyVoice2's framework.

### Energy std check (companion analysis)
- Frame-level energy std: **19.0 dB PASS** (threshold 13 dB from arXiv:2603.10904)
- Cross-chunk energy std: 3.4 dB FAIL
- **Interpretation:** Style variation IS in the raw data, but it's continuous and within-chunk, not between-chunk. Our chunk-level training averages it out.

### Files
- `scripts/local/emotion2vec.py` — extraction
- `output/style_embeddings/emotion2vec_embeddings.npy` — 1944 × 768
- `output/style_embeddings/umap_clusters.png` — visualization showing one continuous blob
- `output/style_embeddings/metadata.json` — chunk_id + text for each row

## StyleTTS2 Research (2026-04-11)

### Architectural rationale
After 8 failed voice-level approaches with CosyVoice2 + LoRA and the emotion2vec result above, pivoting from CosyVoice2 (LM-based, implicit prosody) to StyleTTS2 (diffusion-based, explicit prosody controls).

**Why CosyVoice2 fails:** Prosody is implicit in an autoregressive LM. Training on single-speaker data collapses to the mean. No way to inject style at inference (instruct mode generic; CFG doesn't affect style).

**Why StyleTTS2 should work:** Has explicit, named, continuous style controls:
- `embedding_scale` — classifier-free guidance on text→style. Higher = more emotional. **A literal CFG knob.**
- `beta` — mix of sampled prosody vs reference prosody (0=copy reference, 1=fully resample)
- `alpha` — timbre blend (low=lock voice)
- Stochastic diffusion sampling — `torch.randn(1,1,256)` per call → varied output by construction
- `LFinference()` for long-form: convex-combines previous sentence's style: `s = t*s_prev + (1-t)*s_pred`

**Mode collapse to flat prosody is NOT a commonly reported issue with StyleTTS2 finetunes** — the opposite (over-emoting) is more common. Strongest positive signal vs CosyVoice2.

### Known failure modes for StyleTTS2 (early warning)
1. **Catastrophic forgetting** (Discussion #81) — aggressive finetuning wipes the expressive prior. Mitigation: conservative LR (1e-5), fewer epochs, keep SLM discriminator engaged.
2. **Output identical regardless of `embedding_scale`** → SLM not engaging or LR too high
3. **Voice drifts off speaker at high beta** → expected, cap beta
4. **Punctuation pause issues** → espeak phonemization, fix transcripts
5. **DDP broken** in repo — single-GPU only
6. **`max_len` pitfall** — needs >=400 (5s segments) or distortion at boundaries

### Training cost on 73h Carlin
- Init from LibriTTS pretrained checkpoint (preserves expressive prior)
- ~10-15 hours on Modal A10G with SLM discriminator on
- T4 marginal — need A10G for memory
- Phase 4 plan: $5-10 budget on Modal

### StyleTTS-ZS rejected
NAACL 2025 follow-up. Time-varying style codes, 10-20× faster inference. **But explicitly underperforms original on similarity/naturalness for seen-speaker finetunes.** Optimizes speed, not quality. We want quality. Use original StyleTTS2.

### Why FastSpeech2 was rejected
- Voice quality MOS 3.8-4.0 vs StyleTTS2/CosyVoice2 ~4.3-4.5. Audible regression.
- Style control only via manual contour override (we'd build it, no native CFG knob)
- Deterministic by default — no built-in style sampling
- Community has largely moved on; ming024 repo stale since 2022

### Plan C: F5-TTS
If StyleTTS2 also fails. MIT license, flow-matching, more expressive prior than CosyVoice2. NOT FastSpeech2.

### Reference reading
- StyleTTS2 paper: arXiv:2306.07691
- StyleTTS2 GitHub: yl4579/StyleTTS2
- Finetuning Discussion #81: catastrophic forgetting risks
- StyleTTS-ZS NAACL 2025: time-varying codes (rejected)

## Evaluation Pipeline

### Per-checkpoint gates
1. **Garbage gate**: Duration sanity + RMS check
2. **Intelligibility**: Whisper WER (base model, CPU)
3. **Speaker identity**: WavLM cosine similarity vs Dan Carlin reference
4. **Naturalness**: UTMOS score (falls back to heuristic on XPU due to torchcodec)
5. **Prosody match**: F0 variance ratio + energy std ratio vs reference
6. **Human listening**: Final arbiter — automated metrics can't judge "sounds like Dan Carlin"

### Advanced metrics (integrated but not yet in autoresearch loop)
- **emotion2vec** (ACL 2024): Expressiveness/monotone detection via emotion embedding variance. Part of FunASR.
- **Audiobox Aesthetics** (Meta): Content enjoyment score. Needs monkey-patched `read_wav` for XPU.
- **Transition smoothness**: DIY metric — MCD + F0 jump + RMS jump in 50ms windows at chunk boundaries vs mid-chunk. Built in `audio_commons/evaluation/transition_smoothness.py`.
- **Sliding-window**: 2-min windows for long-form consistency drift (planned, not yet implemented).

## XPU Limitations

- No flash-attention (not compatible with Intel XPU)
- Inference speed ~6x real-time on XPU (40s to generate 6s audio, ~1 cps with eager attention)
- A 45-min episode (~100 chunks) would take ~67 min for chained generation
- Demucs works well on XPU (convolutional, parallelizable)
- Whisper is faster on CPU than XPU (autoregressive bottleneck)
- Full SFT bs=2 OOMs (optimizer states fill 28.5GB). bs=1 + grad_accum=16 works.
- `transformers==4.57.3` required (5.x breaks qwen_tts imports)

## Data Integrity (2026-04-04)

### Problem: text↔audio mismatch in v3 training data
The `text`, `audio_codes`, and chunk wav files in `train_with_codes_v3.jsonl` were from different pipeline runs:
- **text**: Whisper transcript from one extraction
- **audio_codes**: Codec encoding from a different extraction
- **wav files on disk**: From yet another extraction

Root cause: `if not chunk_path.exists()` guard in `create_training_chunks()` preserved old wav files while text was regenerated.

### Impact on training quality
The v3 model (trained on mismatched data) produced Dan Carlin voice that went monotone after ~30s of chained generation. The v4 model (aligned data) achieves similar composite metrics (0.7836 vs 0.7881) but needs listening evaluation to confirm monotone is fixed.

### Fix: full pipeline rebuild
1. Removed `if not chunk_path.exists()` guard → always re-extract with `ffmpeg -y`
2. Rebuilt entire pipeline: extract → transcribe → chunk → encode → ICL pair
3. Audio code extraction with batch_size=1 (not 32 — 32 caused OOM crashes, system killed)
4. Verified integrity: decode audio_codes → Whisper transcribe → compare to JSONL text field
5. Key script: `scripts/legacy/qwen3/extract_audio_codes.py` (safe, checkpointed, batch_size=1)

### Training results (v4 data)
| Epoch | Composite | WavLM | MOS | WER | Loss |
|-------|-----------|-------|-----|-----|------|
| 0 | **0.7836** | **0.906** | 3.0 | 0.146 | 1.728 |
| 1 | 0.7824 | 0.904 | 3.0 | 0.203 | 1.746 |
| 2 | 0.2734 | 0.511 | 3.0 | 0.769 | 1.750 |

Pattern: epoch 0 is best, epoch 2 collapsed (WER 0.769). Same as v3 — early stopping is correct.

### A/B comparison (v4 model)
21 chunks from Episode 04, chained auto-conditioning:
- Avg WavLM (gen vs original Dan Carlin): 0.850
- WavLM (gen vs ref clip): 0.856
- Per-chunk range: 0.653 – 0.949

## Vendor Patches

The installed qwen_tts package (`.venv/lib/.../qwen_tts/`) was patched to allow ICL inference on custom_voice models. These patches are LOST on `uv sync`. See scripts for re-application details.

## TTS Fine-Tuning Data Preparation: Literature Review (2026-04-04)

Comprehensive survey of best practices across academic papers, model documentation, and community experience.

### 1. Optimal Training Data Size

**The landscape (2024-2026):**

| Approach | Minimum | Recommended | Diminishing Returns | Source |
|----------|---------|-------------|---------------------|--------|
| Zero-shot (no fine-tuning) | 3-6s ref audio | 10-15s | >30s causes instability | Qwen3-TTS, Fish Audio, NeuTTS |
| Few-shot (5-min ref) | 1 min | 5 min | ~20 min | Qwen3-TTS official docs |
| Fine-tuning (single speaker) | 5 min (unstable) | 30 min – 3 hours | ~3 hours | ElevenLabs PVC, community consensus |
| Fine-tuning (production) | 30 min | 2-3 hours | Unknown ceiling | ElevenLabs, CosyVoice |

**Key findings:**
- **Qwen3-TTS official**: "Gather at least 5 minutes or more of audio data. Results with only 1 minute may be unstable." (mintlify.com/QwenLM/Qwen3-TTS/advanced/fine-tuning)
- **ElevenLabs PVC**: Bare minimum 30 min, optimal 2-3 hours. "Total runtime matters — not number of samples." Split multi-hour uploads into ~30-min chunks.
- **CosyVoice**: Base model fine-tuned with 2 hours of target speaker data. CosyVoice 3 recommends 50-100 hours for optimal prosodic modeling (but this is multi-speaker).
- **arXiv:2603.10904** ("When Fine-Tuning Fails"): Data DIVERSITY matters more than raw quantity. Speakers with high acoustic variability got +0.42 DNS-MOS gain. Speakers with acoustically homogeneous data saw limited gains or DEGRADATION even when voice similarity improved. This directly applies to Dan Carlin — his high dynamic range is an ADVANTAGE for fine-tuning.
- **Community (Real-Time-Voice-Cloning #437)**: 0.2 hours sufficient for a pretrained synthesizer; a few thousand steps produces improvement.
- **Our experience**: v3 used 41 min (321 chunks, 9 episodes); v4 used 245 min (1944 chunks, 24 episodes). Both produced good WavLM scores. Epoch 0 was best in both cases — more epochs hurts. The data quantity may already be past diminishing returns; the bottleneck is data quality/alignment (see Data Integrity section).

**Practical conclusion for our project**: 245 min (4 hours) from 24 episodes is well into the "good" range. More data is unlikely to help unless it covers missing prosodic territory (e.g., more whisper/intense segments). Priority should be data quality (alignment, noise) over quantity.

### 2. Chunk/Segment Length

**Model-specific recommendations:**

| Model | Recommended Segment | Max Segment | Notes |
|-------|-------------------|-------------|-------|
| Qwen3-TTS | Not officially specified | ~30s practical limit | Official SFT uses variable-length, our training mean=21 words (~7s) |
| XTTS-v2 | 6-11s preferred | 30s | `gpt_cond_chunk_len` default=4s for reference, `gpt_cond_len`=12s |
| Fish Speech | Variable (timestamp-named) | Not specified | Segments named by timestamp (e.g., 21.15-26.44.mp3) |
| CosyVoice 3 | Variable, filtered | Removes top 5% and bottom 1% by length ratio | Filters extreme outliers |
| Muyan-TTS | 1-minute chunks | 1 min | "Uniformly segmented into 1-minute chunks" for podcast data |
| Unsloth/Orpheus | ~7s recommended | Not specified | "Split into smaller chunks (~7 seconds) at natural pauses" |

**Key principles:**
- Segment length should match inference use case. Our ~20-word chunks (~5-10s) trained for chained generation is correct.
- Too-short segments (<2s) lack prosodic context; too-long segments (>30s) cause instability and VRAM issues.
- CosyVoice 3's approach of filtering extreme length ratios (text length vs audio length) is smart — removes misaligned or abnormal samples.
- **Our validated finding**: Chunks must match training data at inference (~15-25 words, mean=21). Longer chunks (50+) produce degraded audio.

### 3. Audio Quality Requirements

**Sample rate:**
- Modern TTS standard: 22.05 kHz – 48 kHz. 16 kHz is too low for high-quality TTS.
- Our data: 24 kHz mono (Qwen3-TTS native rate). Appropriate.

**Noise and recording quality:**
- Clean audio is strongly preferred. Background noise hurts alignment learning.
- **arXiv:2406.05699** ("Noise Robustness for Flow-Matching TTS"): Quality deteriorates significantly when audio prompt contains noise.
- **DenoiSpeech & MQTTS**: Competitive performance achievable with non-studio data (podcasts, YouTube), but requires careful preprocessing.
- **Muyan-TTS** (podcast-focused, arXiv:2504.19146): Uses NISQA (neural speech quality metric) to score each source, then determines retention proportion based on scores. All audio uniformly segmented into 1-min chunks. Trained on 100K+ hours of podcast audio — proof that podcast-quality data CAN work at scale.
- **ElevenLabs**: "The AI will replicate ALL unwanted audio." No background noise, reverb, echo, or other speakers. Maintain ONE consistent style — mixing animated and subdued makes the AI unstable.
- **Coqui TTS docs**: Check spectrograms — cluttered spectrograms (especially in silent parts) indicate unsuitable data.

**Impact of podcast audio specifically:**
- Podcast audio varies in quality across episodes and years. Background music in intros/outros is a problem; mid-episode speech is usually cleaner.
- Our finding: "Demucs not critical — middle sections have minimal background music. Demucs separation barely changed RMS values." This suggests our Dan Carlin data is reasonably clean in the speech-only sections.
- **Recommendation**: For podcast data, skip intros/outros (we already do: `EXTRACT_OFFSET_S=180`), run spectral analysis to identify and exclude noisy segments, consider NISQA or DNS-MOS filtering per segment.

**Dynamic range:**
- ElevenLabs recommends peaks of -6 dB to -3 dB, average loudness -18 dB.
- Dan Carlin's wide dynamic range (whisper to yelling) is a FEATURE, not a bug — arXiv:2603.10904 showed acoustic variability helps fine-tuning. But volume normalization per chunk may be needed to prevent the model from learning volume as a fixed property.

### 4. Train/Test Distribution Mismatch (Exposure Bias in TTS)

**This is a known, actively researched problem. It directly applies to our chained generation pipeline.**

**The core problem (arXiv:2509.17021, "Bridging the Gap"):**
- During training: decoder uses ground-truth (real) audio tokens as context (teacher forcing).
- During inference: decoder uses its own previously generated tokens as context (free running).
- This mismatch is called "exposure bias" — the model never sees its own errors during training, so errors compound at inference time.

**Manifestations in TTS (documented in arXiv:2509.17021):**
1. **Accelerated speech**: Models generate progressively faster during long utterances.
2. **EOS misprediction**: Early stopping (cuts off speech) or failure to stop (repeats).
3. **Prosodic flatness**: Generated speech loses expressiveness over time — becomes monotone.

**This directly explains our v3 monotone-after-30s problem.** Even with fixed data alignment (v4), the fundamental exposure bias exists whenever chained generation uses model output as next-chunk context.

**Proposed solutions:**

1. **Hybrid training (arXiv:2509.17021)**: Mix teacher-forcing with free-running during training. Gradually replace ground-truth tokens with self-generated tokens. Includes EOS prediction mechanism and prompt protection. "Effectively narrows the training-inference gap, improving quality of long-form speech." **This is the most directly applicable solution for our ICL training.**

2. **Scheduled sampling**: Replace ground-truth inputs with model predictions at increasing rates during training. Classic approach (Bengio et al., 2015). However, research shows it "is harmful to synthesized speech quality" while improving generalization — a trade-off.

3. **Teacher-student training (ICASSP 2020)**: Train a "student" model that explicitly uses predicted (not ground-truth) frames as input. Addresses the "adverse effect of scheduled sampling on temporal dependency."

4. **GAN-based training (arXiv:1904.04775)**: Use adversarial training to avoid exposure bias entirely. More complex but avoids the teacher-forcing paradigm.

5. **Non-autoregressive models**: F5-TTS, E1-TTS, and flow-matching approaches bypass autoregressive decoding entirely, eliminating exposure bias. Trade-off: may lose some expressiveness.

**Practical implications for our project:**
- Our ICL training already partially addresses this: we train with (previous_chunk_audio → current_chunk_audio), which teaches the model to condition on real preceding audio. But at inference, the preceding audio is model-generated.
- **The hybrid training approach from arXiv:2509.17021 is the most promising next step**: during ICL training, randomly replace some predecessor chunks with model-generated versions, so the model learns to handle imperfect context.
- Short-term mitigation: keep chunk sizes small (our ~20-word chunks limit error accumulation), use crossfading (already at 200ms), and potentially re-anchor with real reference audio every N chunks.

### 5. Expressive Speaker / Podcast Voice Cloning

**No one has publicly documented cloning Dan Carlin specifically.** The closest cases:

- **George Carlin AI controversy**: An AI-generated comedy special using George Carlin's voice (trained on decades of material) was released without estate permission. Legal settlement required removal. This is a copyright/ethics case, not a technical reference.
- **Muyan-TTS (arXiv:2504.19146)**: Purpose-built for podcast scenarios. Trained on 100K+ hours of podcast audio with $50K budget. Uses Llama-3.2-3B as backbone with GPT-SoVITS architecture. Demonstrates that podcast-quality long-form TTS is achievable. Uses NISQA filtering and ASR-based transcription pipeline.
- **TTS-1 (OpenAI, arXiv:2507.21138)**: 8.8B parameter model with professional voice cloning via fine-tuning. Supports both instant cloning (reference audio only) and professional cloning (fine-tuning). This is the commercial state of the art.

**Challenges specific to highly expressive speakers:**
- arXiv:2603.10904 finding: acoustic variability in training data HELPS fine-tuning (DNS-MOS +0.42 for high-variability speakers). Dan Carlin's wide dynamic range is an advantage.
- However, the same paper warns: LoRA "can faithfully clone speaker identity while also amplifying noise characteristics and recording artifacts present in narrow training distributions." Full SFT may be better for noisy podcast data (which we already use).
- ElevenLabs warns against mixing styles: "either keep animated throughout or subdued throughout." This conflicts with Dan Carlin's natural variation. Solution: our approach of training on the full range and relying on text-driven style (validated in Style Variation section).
- IndexTTS2 and GLM-TTS offer emotion control separate from speaker identity — potentially useful for controlling expressiveness post-cloning.

**Key insight: The "style lives in the script" conclusion (from our style variation experiments) is validated by the literature.** Modern TTS models naturally follow textual cues. The bottleneck for long-form podcast generation is (a) exposure bias / chained drift and (b) script quality, not voice model expressiveness.

## Vendor Code Comparison & Community Bugs (2026-04-04)

Deep comparison of our `finetune_icl.py` against vendor `sft_12hz.py` + community issue tracker.

### CRITICAL: Frozen code_predictor causes monotone

**Our config:** `--freeze_code_predictor` (default True), `--sub_talker_weight 0.0`
**Vendor config:** Trains ALL parameters including code_predictor, `sub_talker_weight=0.3`

The `code_predictor` is a small transformer generating codec groups 1-15 conditioned on group 0 + talker hidden state. Groups 1-15 encode **prosodic detail** — pitch contours, energy variation, spectral fine structure. When we fine-tune the talker (changing its hidden state distribution) but freeze code_predictor, it receives out-of-distribution hidden states → progressively flatter prosody. This compounds in chained generation.

**Fix:** `--no_freeze_code_predictor --sub_talker_weight 0.3`

### Known vendor bugs (community-reported)

1. **Double label-shift (Issue #179)**: Vendor shifts labels manually AND HuggingFace shifts internally. Loss starts ~22 instead of ~8, speech accelerates. Fix: don't manually shift (which is what we already do). Our code is correct.

2. **Missing text_projection (PR #188)**: Vendor uses `model.talker.model.text_embedding()` but inference uses `model.talker.text_projection(model.talker.get_text_embeddings()(...))`. Our code includes text_projection — more correct than vendor.

3. **LR too high (Issue #39)**: Original default 2e-5 causes noise + EOS forgetting. Community consensus: 2e-6. We use 2e-6 — correct.

4. **LoRA inference scale**: If using LoRA, scale 0.3-0.35 at inference, NOT 1.0. Default 1.0 over-steers. Source: cheeweijie/qwen3-tts-lora-finetuning repo.

5. **RL/teacher-forcing mismatch (@sleepbro)**: Released model was trained with RL during pre/post-training. Teacher-forcing SFT may not align well → degraded expressiveness. Fundamental limitation of SFT approach.

### What we got right
- text_projection in embeddings (matches inference, vendor is wrong)
- Single label shift via HF (vendor double-shifts)
- Speaker embedding normalization in checkpoint save (vendor doesn't)
- LR 2e-6, cosine warmup, gradient checkpointing

### What we got wrong
- Frozen code_predictor (should train it with sub_talker_weight=0.3)
- Effective batch size 16 (vendor recommends 32)

## Alternative: Fish Audio S2

**Fish Audio S2** (March 2026) is a strong alternative to Qwen3-TTS for this project.

- **Architecture**: DualAR (dual autoregressive), trained on 10M+ hours of speech data
- **Key advantage**: Emotion control via natural language instructions — you can say "speak dramatically" or "whisper intensely" and it follows. This is RL-aligned (reinforcement learning from human feedback), NOT teacher-forcing SFT, so it avoids the exposure bias problem entirely for emotion control.
- **Voice cloning**: Zero-shot with 10-30s reference audio. LoRA fine-tuning supported but works differently — LoRA learns speech patterns/accent, timbre comes from reference prompts.
- **Quality**: Competitive with commercial TTS. 80+ languages. Apache-2.0 license.
- **Why relevant**: For Dan Carlin's dramatic narration with style shifts (calm → intense → whisper), instruction-controllable emotion may be more effective than trying to fine-tune prosody into Qwen3-TTS. The style variation could be driven by script annotations (`[DRAMATIC]`, `[WHISPER]`) mapped to Fish S2 emotion instructions.
- **Trade-off**: Less fine-grained voice cloning than Qwen3-TTS fine-tuning. Better for "Carlin-like" than "exact Carlin". But our current Qwen3-TTS approach also isn't achieving "exact Carlin" in long-form generation.
- **Links**: [fish.audio/s2](https://fish.audio/s2/), [arxiv.org/abs/2603.08823](https://arxiv.org/abs/2603.08823), Apache-2.0

**Decision framework:**
- If unfreezing code_predictor + hybrid training fixes the monotone issue → stay with Qwen3-TTS
- If monotone persists → evaluate Fish S2 zero-shot + LoRA as Plan B
- Fish S2's instruction-following may complement Qwen3-TTS rather than replace it (e.g., Fish S2 for dramatic sections, Qwen3-TTS for calm narration)

### References

- arXiv:2509.17021 — "Bridging the gap between training and inference in LM-based TTS models" (Zhang et al., Sep 2025)
- arXiv:2603.10904 — "When Fine-Tuning Fails and when it Generalises" (Purwar & Choudhary, Mar 2026)
- arXiv:2504.19146 — "Muyan-TTS: Trainable TTS Optimized for Podcast Scenarios with $50K Budget" (2025)
- arXiv:2507.21138 — "TTS-1 Technical Report" (OpenAI, Jul 2025)
- arXiv:2601.15621 — "Qwen3-TTS Technical Report" (Alibaba, Jan 2026)
- arXiv:2406.05699 — "Investigation of Noise Robustness for Flow-Matching-Based Zero-Shot TTS" (2024)
- arXiv:1911.02839 — "Teacher-Student Training for Robust Tacotron-based TTS" (ICASSP 2020)
- arXiv:1904.04775 — "A New GAN-based End-to-End TTS Training Algorithm" (2019)
- Qwen3-TTS fine-tuning guide: mintlify.com/QwenLM/Qwen3-TTS/advanced/fine-tuning
- ElevenLabs PVC docs: elevenlabs.io/docs/creative-platform/voices/voice-cloning/professional-voice-cloning
- Coqui TTS dataset guide: docs.coqui.ai/en/latest/what_makes_a_good_dataset.html
- Unsloth TTS fine-tuning: unsloth.ai/docs/basics/text-to-speech-tts-fine-tuning
- arXiv:2603.08823 — "Fish Audio S2 Technical Report" (Fish Audio, Mar 2026)
- Qwen3-TTS Issue #179 — Double label-shift bug (fumyou13, sleepbro)
- Qwen3-TTS Issue #72 — custom_voice disables ICL (EthanLifeGreat)
- Qwen3-TTS Issue #39 — LR too high causes noise
- Qwen3-TTS PR #188 — Missing text_projection fix
- cheeweijie/qwen3-tts-lora-finetuning — LoRA companion repo with 11 documented pitfalls

## Qwen3-TTS Monotone Problem — Resolution Attempts (2026-04-05)

### Problem
Chained generation goes monotone after ~30s (~chunk 5). Voice identity stays Carlin but prosody flattens. Consistent across v3, v4, and v5 training runs.

### Root Cause
**Exposure bias**: model trained on real audio context (teacher forcing) but at inference sees its own generated output. Errors compound → flat prosody. arXiv:2509.17021 documents this for LM-based TTS.

### What we tried
1. **v4 data rebuild** (aligned text↔audio) — fixed data integrity, did NOT fix monotone
2. **v5 unfrozen code_predictor** (sub_talker_weight=0.3) — improved single-chunk metrics (composite 0.7888 vs 0.7836), but monotone persists in chained generation
3. **Higher temperature** (temperature=1.0, subtalker_temperature=1.2) — less monotone but rougher transitions, some chunks still flat. Trade-off knob, not a fix.
4. **Periodic ref clip reset** — rejected: production scripts won't have matching audio, and it masks the problem rather than solving it

### Conclusion
Qwen3-TTS exposure bias in chained generation is a fundamental architectural limitation. No inference-time fix resolves it. Moving to Fish Audio S2 which uses RL alignment (not teacher forcing) and has instruction-controllable emotion via inline tags.

## Fish Audio S2 — Evaluation Plan (2026-04-05)

### Model
- **Repo**: fishaudio/s2-pro on HuggingFace (gated), GitHub fishaudio/fish-speech
- **Size**: 4.56B params (4B Slow AR + 400M Fast AR + codec), 9.1GB bf16
- **License**: Fish Audio Research License (non-commercial free; commercial requires paid license)
- **Architecture**: DualAR — Slow AR (Qwen3 backbone) generates semantic codebook autoregressively, Fast AR generates residual 9 codebooks per timestep

### Key advantages for our use case
- **Instruction-controllable emotion**: Inline `[tag]` syntax in text — `[dramatic]`, `[whisper]`, `[intense]`, `[pause]`, free-form descriptions. 93.3% tag adherence rate.
- **RL-aligned**: Trained with GRPO, not teacher forcing → should not have the exposure bias / monotone drift problem
- **Built-in iterative prompting**: Long-form generation with sliding context window, not manual chaining
- **Zero-shot voice cloning**: 10-30s reference audio, no fine-tuning required
- **Intel XPU**: Explicitly supported in install docs

### Concerns
- **24GB VRAM minimum** — our Intel Arc has 28.5GB, should fit but tight
- **LoRA fine-tuning discouraged** on RL-trained model (distribution shift)
- **PyTorch 2.8.0 pinned** — may conflict with shared .venv (Qwen3-TTS uses torch 2.10.0+xpu)
- **No torch.compile on XPU** — slower than CUDA benchmarks
- **Non-commercial license** — production use requires paid license

### Installation
```bash
git clone https://github.com/fishaudio/fish-speech.git
cd fish-speech
uv sync --python 3.12 --extra cpu  # or xpu if supported
huggingface-cli download fishaudio/s2-pro --local-dir checkpoints/s2-pro
```

### Inference (3-step pipeline or direct)
```bash
# Direct zero-shot with instruction tags
python fish_speech/models/text2semantic/inference.py \
    --text "[dramatic] And then the gates of Rome fell silent." \
    --prompt-text "Transcript of reference audio" \
    --prompt-audio "reference.wav" \
    --checkpoint-path checkpoints/s2-pro
```

## Fish Audio S2 — XPU Performance Investigation (2026-04-05)

### Problem
Initial smoke test: 8.5s/token, RTF=186x. A single 6s chunk took 18.5 min. Completely impractical.

### Investigation

**torch.compile**: Installed `oneapi-level-zero-devel` + `intel-level-zero-devel` to enable inductor+Triton on XPU. Result: **slower** (11-15s/token vs 8s eager). Inductor generates suboptimal XPU kernels — it's CUDA-optimized. Don't use compile on XPU.

**SDPA backends**: Benchmarked FLASH_ATTENTION, EFFICIENT_ATTENTION, MATH on XPU at decode dimensions (seq_len=1 query). All ~0.7-0.9ms — no meaningful difference at decode time. The forced `SDPBackend.MATH` in the decode loop is not the bottleneck.

**Kernel launch overhead**: Measured sync overhead at ~10% — not the issue.

**Profiling decode_one_token_ar directly** (bypassing thread queue, max_seq_len=2048):
- Slow model forward (36 layers): 628 ms (52%)
- Fast model forward (4 layers × 10 codebooks): 530 ms (44%)
- Sampling: 38 ms (3%)
- **Total: 1207 ms** — far less than the observed 8000 ms

### Root Cause: max_seq_len=32768

The `generate()` function and `launch_thread_safe_queue` both call `setup_caches(max_seq_len=model.config.max_seq_len)` where `max_seq_len=32768`. This creates:
1. A 32768×32768 causal mask tensor
2. KV cache sized for 32K tokens
3. Every decode step processes a mask of shape (1, 1, 1, 32768)

Even at position 500, the attention kernel processes all 32K mask positions.

Benchmarked:
| max_seq_len | ms/token |
|---|---|
| 2,048 | 1,293 |
| 8,192 | 1,553 |
| 32,768 | 8,736 |

### Fix
Capped `max_seq_len` at 4096 in `inference.py` — three locations:
1. `generate()` function: cache setup (line ~286)
2. `generate()` function: max_new_tokens / empty tensor allocation (lines ~262-296)
3. `launch_thread_safe_queue`: cache setup (line ~764)

### Result
| Metric | Before | After | Improvement |
|---|---|---|---|
| Token speed | 8.5 s/token | 1.35 s/token | 6.3x |
| Chunk gen time | 18.5 min | 2.7 min | 6.8x |
| RTF | 186x | 31x | |
| VRAM | 18.6 GB | 14.7 GB | -3.9 GB |

4096 is sufficient for our use case: ~500 token prompts + ~130 generated tokens = ~630 tokens max.

### Other findings
- **torchaudio bug**: `reference_loader.py` line 48 `import torchaudio.io._load_audio_fileobj` makes Python treat `torchaudio` as local variable in entire `__init__` scope, breaking module-level import at line 39. Fixed with `importlib.import_module()`.
- **torch 2.8.0 from PyPI**: Defaults to CUDA build (+cu128). Must `uv pip install --reinstall --index-url https://download.pytorch.org/whl/xpu` for XPU.

## Fish S2 — Unified Memory OOM & Longform Strategy (2026-04-05)

### Problem
System has **unified memory** (28.5GB shared CPU+GPU), not separate RAM + VRAM. Fish S2 Pro (4.56B) uses ~15GB, leaving ~13GB for OS + generation. Two attempts to run 21-chunk longform test crashed the system.

### Crash 1: Multi-variant with generate_long() context accumulation
`generate_long()` accumulates VQ codes from all previous batches in a `Conversation` object, then `deepcopy`s it for each new batch. With 12-14 batches × ~130 tokens × 10 codebooks, the conversation object grows unboundedly. Combined with the model's 15GB, this exceeded unified memory.

### Crash 2: Subprocess orchestrator
Even with subprocess isolation per variant, the orchestrator process + subprocess both existed simultaneously. The subprocess loading a 9.1GB model while the orchestrator held Python memory was enough to OOM.

### Solution: Single-batch, single-process
- `chunk_length=5000` (larger than full text) → entire passage is one batch → no context accumulation, no deepcopy
- `max_seq_len=6144` (up from 4096) → fits ref clip (~315 tokens) + text (~900 tokens) + output (~3150 tokens) with 1729 token headroom
- VRAM increase: +0.32 GB (KV cache growth) — negligible
- Speed: ~1.5s/token at 6144 (vs 1.35s at 4096) — acceptable
- Run one variant at a time directly, no orchestrator

### Token budget for longform (21 chunks, ~2300 chars)
| Component | Tokens |
|---|---|
| Ref audio (15s × 21 Hz) | 315 |
| Text + tags | ~900 |
| System overhead | ~50 |
| Output (~2.5 min × 21 Hz) | ~3150 |
| **Total** | **~4415** |
| max_seq_len | 6144 |
| Headroom | 1729 |

### Emotion Tagging Research
Built automated tagger at `audio_commons/src/audio_commons/text/emotion_tagger.py`. Uses `j-hartmann/emotion-english-distilroberta-base` (7 emotions, 84% accuracy). However, **text-based emotion classification doesn't match audio-derived style** — narration text reads as neutral regardless of vocal delivery intensity. Existing audio-derived style labels (from acoustic k-means clustering: F0, RMS, speaking rate) are more accurate for Carlin's content.

Fish S2 tag best practices (from official docs):
- Tags are per-sentence, do NOT persist across sentences
- Tags at start of sentence: `[dramatic] Text here.`
- Max 3 combined tags: `[dramatic][loud] Text here.`
- Intensity modifiers work: `[slightly sad]`, `[very excited]`
- Free-form descriptions work: `[professional broadcast tone]`
- English Tag Activation Rate: 88.1% (vs 98.4% Chinese)
- 15,000+ unique tags supported

### Reference clip best practices (from Fish Audio docs)
- Optimal length: 10-30s (our 15s clips are fine)
- If robotic output: try longer clip (30-60s)
- Clean audio, single speaker, consistent volume
- Emotional tone of ref clip sets baseline — tags push away from it
- Multiple refs supported via `<|speaker:0|>` tagging

## Fish S2 — Int8 Quantization & Memory (2026-04-05)

### Problem: bf16 model (14.7 GB) crashed system 3 times
System has 30 GB unified memory (shared CPU+GPU). bf16 model uses 14.7 GB loaded, leaving only ~9 GB. During longform generation, OOM crashed the system. Root causes:
1. Crash 1: `generate_long()` context accumulation — deepcopy of growing conversation object
2. Crash 2: subprocess orchestrator + child both in memory
3. Crash 3: bf16 model too large for sustained longform generation

### Solution: Int8 weight-only quantization + memory optimizations

**Quantization**: Used existing `tools/llama/quantize.py --checkpoint-path checkpoints/s2-pro --mode int8`. Runs on CPU, produces `model.pth` with int8 Linear weights + bf16 scales. Output: `checkpoints/s2-pro-int8/` (4.8 GB model.pth + 1.8 GB codec.pth). Must copy `codec.pth` from original (quantize script removes it). Must delete old safetensors from output dir to avoid confusion.

**GQA optimization**: Removed `repeat_interleave` K/V expansion (8→32 heads) for SDPA attention path. Added `enable_gqa=True` parameter to `scaled_dot_product_attention`. Fast layers (use_sdpa=False) still use manual attention with expansion since `eq_scaled_dot_product_attention` doesn't support GQA.

**Causal mask fix**: Pass `max_length=6144` to `DualARTransformer.from_pretrained()` in `init_model()`. This sets `config.max_seq_len=6144` before model init, so causal mask is 6144² (0.04 GB) instead of 32768² (1.07 GB).

**Int8 `.to(dtype)` behavior**: PyTorch's `Module.to(dtype=torch.bfloat16)` only converts floating-point tensors. Int8 registered buffers (from `WeightOnlyInt8Linear`) are preserved. Confirmed by measured 10.0 GB (int8 preserved) vs expected 14.7 GB (if converted to bf16).

### Results

| Metric | bf16 | int8 | Savings |
|---|---|---|---|
| Model weights | 9.1 GB | 4.8 GB | -4.3 GB |
| Loaded (total) | 14.7 GB | 10.0 GB | -4.7 GB |
| Free during gen | ~9 GB | ~13.5 GB | +4.5 GB |
| Token speed | 1.35 s/tok | 1.67 s/tok | 24% slower (dequant overhead) |
| RTF | 31x | 38x | |
| Smoke test | PASS | PASS | |
| Longform test | CRASH (3x) | Pending | |

### Int8 dequantization overhead
`WeightOnlyInt8Linear.forward()` does `self.weight.to(dtype=input.dtype)` — creates temporary bf16 copy per layer per token. Largest layer (FFN w1: 9728×2560) = 47 MB temporary. Freed after each layer, reused by allocator. Peak addition: ~50 MB. This is why int8 is 24% slower.

## Fish S2 Longform Test Results (2026-04-06)

### Intel Arc: Not Viable
- Intel Arc 28.5 GB "VRAM" is shared system RAM. Running Fish S2 (~15+ GB) starves the OS, causes swap thrashing and system crashes.
- XPU backend has no `set_per_process_memory_fraction`, no recoverable OOM errors (silent crash via `UR_RESULT_ERROR_DEVICE_LOST`), and all `empty_cache()` calls gated behind `torch.cuda.is_available()`.
- `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS` (not `USE`, docs are wrong) lifts 4GB per-alloc cap but doesn't prevent system-level OOM.
- **Verdict: Fish S2 inference must run on dedicated GPU (not shared memory).**

### Modal A10G: Works
- A10G has 22 GB dedicated VRAM. LLM int8 = 5.6 GB, DAC = 4.6 GB on CPU.
- DAC encoder/decoder must run on CPU — encoder intermediates use ~11 GB for a 15s clip, decoder OOMs on GPU alongside LLM.
- `max_seq_len` must be set to 6144 (upstream default is 32768 → causal mask OOMs on 22 GB).
- Peak VRAM during generation: 6.0 GB (with DAC on CPU) or 21.0 GB (with DAC on GPU).
- Cost: ~$0.18 per variant (~10 min A10G at $1.10/hr).

### Single-Batch Results (chunk_length=5000)

| Variant | Duration | Gen Time | RTF | Peak VRAM |
|---------|----------|----------|-----|-----------|
| calm_audio_tags | 135.8s | 9.4 min | 4.2x | 21.0 GB |
| calm_text_tags | 138.7s | 9.6 min | 4.2x | 21.2 GB |
| dramatic_audio_tags | 158.4s | 10.4 min | 3.9x | 6.0 GB |
| dramatic_text_tags | 157.0s | 10.3 min | 3.9x | 6.0 GB |

**Voice quality:** Sounds like Dan Carlin (voice cloning works). But ALL 4 variants show:
- Monotonic amplitude decay (waveform envelope decreases continuously from start to end)
- Progressive prosodic flattening (starts lively, becomes monotone)
- Style tags (`[narrative]`, `[dramatic]`, etc.) have no audible effect
- Dramatic ref clip produces slightly longer audio (158s vs 136s) but same decay pattern

**Root cause:** Exposure bias in single-pass AR generation (~2900 tokens). Well-documented across all AR TTS (arXiv:2509.17021). The model conditions on its own increasingly degraded outputs, compounding errors. The DAC decoder is stateless — decay is in the semantic token generation, not audio reconstruction.

### Fish S2 generate_long() Architecture Issues
- `iterative_prompt=True` accumulates **full conversation history** (no sliding window, no truncation)
- Hard crash at `max_seq_len - 2048` when context overflows
- Default `chunk_length=200` bytes (~30-40 words) is the designed operating point
- Full-history accumulation causes 70.97% WER in long-form (arXiv:2603.06444); sliding window achieves 4.77%

### Next: Sliding-Window Chunked Generation
- chunk_length=200, sliding window (keep last 1 turn only)
- Per-chunk RMS normalization to -16 LUFS + 50ms Hann crossfade
- Same 4 variants for A/B comparison

## Chunked v2 Results (2026-04-07)

**Implementation:** `modal_longform.py` `generate_long_sliding()` — copies upstream `generate_long()` with:
- Sentence-boundary text splitting (upstream's `group_turns_into_batches` only splits on speaker tags, never within a single-speaker turn — critical bug fix)
- Sliding window: keep system + last 1 conversation turn (default `sliding_window_turns=1`)
- Per-chunk RMS normalization to -16 LUFS (RMS approximation of K-weighted LUFS)
- 50ms Hann crossfade at chunk boundaries

**Run:** All 4 variants on Modal A10G, ~10 min generation each + ~5 min CPU decode. Cost: ~$0.72 total.

### Start→End Amplitude Comparison (chunked v2 vs single-batch v1)

| Variant | v2 duration | v2 decay | v1 decay | Improvement |
|---------|-------------|----------|----------|-------------|
| calm_audio_tags | 146.3s | -4.9 dB | -13.3 dB | +8.4 dB |
| calm_text_tags | 152.4s | -1.4 dB | -9.3 dB | +7.9 dB |
| dramatic_audio_tags | 158.6s | -2.1 dB | -6.5 dB | +4.3 dB |
| dramatic_text_tags | 161.7s | -6.6 dB | -8.3 dB | +1.7 dB |

**Naïve interpretation:** Major improvement, problem ~mostly solved.
**Listening reality:** First half good, second half still shows amplitude fade + voice becomes robotic. Better than v1 but not acceptable.

### Root Cause: Within-Chunk Exposure Bias (Critical Finding)

**Per-chunk RMS analysis of `calm_audio_tags`:**

| Batch | Tokens | Duration | Chunk RMS | Start 1s | End 1s | Internal decay |
|-------|--------|----------|-----------|----------|--------|----------------|
| 0 | 123 | 5.7s | -15.3 dB | -13.3 | -17.6 | -4.2 dB |
| 3 | 403 | 18.5s | -15.3 dB | -8.9 | -20.1 | **-11.1 dB** |
| 5 | 464 | 21.3s | -20.1 dB | -12.8 | -25.5 | **-12.7 dB** |
| 9 | 364 | 16.7s | -29.7 dB | -24.4 | -31.5 | -7.1 dB |
| 11 | 357 | 16.4s | -28.1 dB | -21.2 | -33.5 | **-12.2 dB** |
| 14 | 106 | 4.9s | -18.9 dB | -17.0 | -21.4 | -4.3 dB |

**Key findings:**
1. **Per-chunk normalization IS working** — verified by amplitude jumps at chunk boundaries (e.g., +11.9 dB jump at batch 12→13 boundary, +10.5 dB at batch 10→11). The function correctly amplifies low-RMS chunks back to -16 LUFS.
2. **But within each long chunk, exposure bias decay is severe** — 4-13 dB of internal decay over 5-21 seconds.
3. **Longer chunks decay more** — batch 3 (18.5s) loses 11 dB internally; batch 8 (4.7s) only loses 2 dB.
4. **The visual waveform looks like "overall decline" because within-chunk decay dominates** — chunk averages may be normalized but the listener hears each chunk as "loud start, quiet end."
5. **Cross-chunk propagation also compounds** — batch 5+ have lower pre-norm averages than batches 0-4, suggesting the sliding window's 1-turn lookback still propagates degraded codes.

**Implication:** Chunking + sliding window + normalization cannot solve this. The fundamental problem is that **autoregressive Fish S2 cannot maintain stable amplitude/quality for >5 seconds in a single generation pass.** No amount of chunking circumvents this; it only reduces the per-segment severity.

### Why "More Chunking" Won't Save Us
- ~50-byte chunks → ~3s audio → ~1-2 dB internal decay (acceptable)
- But: ~40-50 chunks per 2.5 min → 40-50 transition boundaries → audible artifacts even with crossfade
- And: each chunk needs full LLM context reload → generation time scales linearly
- And: doesn't solve the *robotic voice* problem (codes lose detail, not just amplitude)

### Strategic Conclusion (2026-04-07)
Tactical fixes on Fish S2 chunked generation are exhausted. Time for strategic reset:
1. Research how production systems (ElevenLabs, etc.) actually do long-form
2. Determine whether Fish S2 is even a viable choice for >2 min audio
3. Identify alternative models with documented long-form capability
4. Ultraplan the path forward (commit to Fish S2 with major changes, or pivot to a different model)

---

## 4-Agent Research Synthesis (2026-04-07)

After the strategic conclusion above, ran 4 parallel research agents to inform the pivot decision. Findings are summarized here so future sessions don't redo the work.

### Q1: How does ElevenLabs handle 45+ min long-form?

**Mechanism:** Server-side **Request Stitching** via API params `previous_text` / `next_text` + `previous_request_ids` / `next_request_ids` (max 3 each). The presence of *request_ids* (not just text) is the most informative signal — the server keeps cached latent/audio state from prior requests and conditions new generation on it. Pure text context wouldn't need an ID handle.

**v3 (their expressive model)** explicitly **does not** support request stitching, is not real-time, and is marketed for "long-form narration and expressive dialogue" — implying a longer native context window (or non-streaming architecture) instead of cross-request conditioning. Per-request caps: v2 10k chars, Turbo/Flash 40k, v3 5k.

**Studio / Projects feature:** A timeline-based editor over the same TTS API. Documented behaviors: chapter segmentation, per-fragment regeneration billing ("intelligent regeneration"), section locking. The "consistency across a book" claim reduces to: same voice ID + request stitching + **human-in-the-loop regenerate-bad-segments workflow.** Even ElevenLabs treats some chunks as failures.

**No published architecture papers, no patents, no engineering deep-dives.** Founder interviews (Staniszewski/Dabkowski) are business-focused.

**Implication:** ElevenLabs' answer to exposure bias is server-side cross-request conditioning on cached state + selective regeneration as the production fix, not a model-level guarantee.

Sources: elevenlabs.io/docs/cookbooks/text-to-speech/request-stitching, elevenlabs.io/docs/overview/models, elevenlabs.io/blog/eleven-v3, elevenlabs.io/docs/eleven-creative/products/studio

### Q2: Is anyone using Fish Speech S1/S2 for >2 min long-form?

**Critical finding: NO concrete evidence of successful long-form OSS deployment.** Across GitHub issues, Reddit, HuggingFace discussions: zero user reports of stable >2-minute single-pass with the open-source weights.

Direct evidence:
- **fishaudio/fish-speech#597** "Inconsistent Voice Quality in Long Speech Generation: Voice Changes After First Few Minutes" — closed without fix. Maintainer `AnyaCoder` workaround: *"use webui / gui for long sentences"*. Lead `leng-yue`: *"We are working on some better dpo version to reduce the chance of voice changes."* Never shipped.
- **#836** voice swaps mid-generation, prosody loss, monotone delivery even with 25 clean reference samples
- **#633** voice "skipping" after a few hundred words
- **#972, #1201** related drift / timbre issues
- HuggingFace `fishaudio/s2-pro` discussions: 21 threads, **zero on long-form, drift, or chunking**

**Fish's own S2 technical report (arXiv:2603.08823)** explicitly names the targets of GRPO post-training: *"hallucinations, token skipping, and timbre drift commonly observed in autoregressive audio generation."* These are intrinsic DualAR pathologies that RL only **mitigates**, not eliminates.

**Fish's own marketing** quietly admits the field-wide ceiling: *"varying emotion across multi-minute scripts without drifting into the flat, robotic tone that plagues most generators beyond the 90-second mark"* — and only claims their **hosted Story Studio S2 Pro** crosses it, not the open weights.

**Official chunk_length parameter cap:** 100-300 characters (~15-45s). That's the de facto upper bound the codebase is designed for.

**Hybrid / scheduled-sampling fine-tunes for Fish:** None. Vanilla teacher-forced SFT only. Fish docs actively warn against fine-tuning after RL.

**Realistic stable single-pass: ~30-60 seconds.** This validates our empirical finding and the pivot decision.

### Q3: Alternative TTS models for long-form

| Model | AR/non-AR | Max stable single-pass | Voice clone | License | Long-form story |
|---|---|---|---|---|---|
| **Higgs Audio v2.5** (Boson) | AR LM (Llama-3.2-3B + DualFFN, 25Hz tokens) | **8K context, explicit auto-conditioned chunking** for long-form podcasts | Strong, multi-speaker, expressive tags | Apache-style | **Sleeper pick.** Beats gpt-4o-mini-tts on Emotions 75.7%. The chained-audio pattern our memory already endorses, shipped as a feature. |
| **CosyVoice 3** (Alibaba) | Hybrid AR LM (1.5B) + **non-AR flow-matching DiT decoder** (300M) | Long sentences explicitly improved over CV2 | Excellent zero-shot, cross-lingual | CV2 Apache; **CV3 weights license unclear** | Strongest empirical track record among open Chinese labs. Only architecture with non-AR waveform stage. |
| **F5-TTS** (SWivid) | Non-AR (flow matching + DiT) | **~15s hard ceiling** per official issue #195 | Strong, ~10s ref enough | Code MIT, **weights CC-BY-NC** | Audiobook users chunk it; not suited for production but useful as non-AR control |
| **MiniMax-Speech** | AR LM + diffusion | N/A | N/A | **Closed API.** Paper only. | Top of TTS Arena. **Dropped per free-models-only constraint.** |
| **Seed-TTS** (ByteDance) | — | — | — | **Closed.** Weights & code not released | Not viable for self-hosted |
| **StyleTTS2** | Non-AR (style diffusion + adversarial) | Sentence-level, external chunking | Good timbre, weaker prosody for dramatic speakers | MIT | Mature audiobook community; emotional range limited |
| **MARS5** (CAMB.AI) | Hybrid AR-NAR | 6s ref optimal | Praised for prosody | AGPL-3.0 (commercial blocked) | Marketed for prosody; few independent long-form reports |
| **OpenVoice v2** (MyShell) | Base + tone color converter | — | **Only timbre cloned, not emotion** | MIT | **Disqualified for Carlin** — flattens accents/emotion by design |
| **Tortoise TTS** | AR | Sentence-level | Good MOS, slow | Apache | Same AR class as Fish, same drift risks |
| **Kokoro-82M** | Non-AR (StyleTTS-derived) | Paragraph-level, consistent | **No voice cloning** | Apache | Disqualified — no cloning |
| **VEVO** (Amphion) | Non-AR | Sentence-level | Research toolkit | MIT | Disqualified — no deployments found |

**Recommendation (free-models-only):** Higgs Audio v2.5 and CosyVoice 3 as primary candidates, F5-TTS as non-AR control.

### Q4: SOTA for high-prosodic-variance speakers (Dan Carlin–like)

**Top open-source approaches in 2025-2026:**
- **CosyVoice 3** (arXiv:2505.17589) — 1.5B, 1M hrs training, 5,000 hrs of instruction-following data covering emotions/speed/role-play. SOTA open expressive prosody.
- **Higgs Audio v2.5** — expressive control tags, beats gpt-4o-mini-tts on emotions
- **F5-TTS** (arXiv:2410.06885) — non-AR, sidesteps exposure bias entirely *within* a chunk, but still chunks and has the 15s ceiling
- **StyleTTS 2** (arXiv:2306.07691) — style diffusion + adversarial, mature for audiobook-length narration but emotional range limited

**Closed/research-only (cannot use):** MiniMax-Speech, BASE TTS (Amazon), NaturalSpeech 3, VALL-E 2, Seed-TTS.

**LoRA fine-tune empirical findings:**
- **LoRP-TTS (arXiv:2502.07562, Samsung):** LoRA on TTS improves speaker similarity by **up to 30 percentage points** even from a single noisy recording. Optimal hyperparams **r=16, α=16**. Maintains intelligibility (WER/CER) better than naive LoRA.
- **Failure mode:** mode collapse to "average dramatic" if training data isn't curated for variance — must oversample whispers, shouts, transitions deliberately
- **Minimum data:** community converges on 30 min – 3 hrs single speaker; ElevenLabs Pro Cloning baseline is 30 min ideal 3 hrs. We have 12 hrs — plenty.

**Hybrid training for exposure bias (arXiv:2509.17021):** Paper only, no code. Don't wait. **Self-Forcing** (arXiv:2506.08009, self-forcing.github.io) is the closest related work *with code* — same KV-cache rollout pattern, applied to autoregressive video diffusion. Portable to TTS as a 1-2 week implementation effort. Escape hatch only.

**GST (Global Style Tokens):** Not superseded but no longer SOTA on its own. Modern equivalent is the factorized codec / prompt-encoder approach in NaturalSpeech 3 and MiniMax-Speech. **Skip GST as a primary lever.**

**30+ min consistency:** Honest answer — **nobody has fully solved this in open source.** All published long-form demos are <5 minutes. BASE TTS (closed) shows emergent prosody is a *scale phenomenon* (10k+ hrs, 500M+ params). The dominant constraint is exposure bias in AR models, not model choice per se.

### Decision matrix (used in PLAN.md)

| Best zero-shot result | Action |
|---|---|
| ≥1 model passes all gates on 60-min stress | Commit, skip LoRA |
| Best model 0.60-0.75 voice_sim or manageable drift | LoRA fine-tune that model |
| All models <0.60 on transitions or 60-min | Scope recalibration: narrow target speaker OR port Self-Forcing (last resort) |

### What's now closed (don't reopen unless new evidence)
- Fish S2 chunked generation as a path to long-form
- MiniMax-Speech as a benchmark target (free-models-only)
- F5-TTS as a production candidate (CC-BY-NC, 15s ceiling)
- Tortoise, Kokoro, OpenVoice, Seed-TTS, VEVO, MARS5 as primary candidates

---

## Kaggle Operational Notes

### P100 vs T4 allocation

Kaggle GPU notebooks sometimes get a Tesla P100 (sm_60, Pascal) instead of a T4 (sm_75, Turing). PyTorch cu121/cu128 **does not support sm_60** — CUDA ops will fail silently or raise errors.

**Fix (two-part):**

1. **CLI flag on push** — pass `--accelerator NvidiaTeslaT4` to `kaggle kernels push`. The metadata `"accelerator"` field is **ignored** by Kaggle:
   ```bash
   kaggle kernels push --accelerator NvidiaTeslaT4
   ```

2. **Script preflight** — fail fast if wrong GPU assigned (Kaggle doesn't always honour the accelerator request):
   ```python
   _cc = torch.cuda.get_device_capability(0)
   assert _cc[0] >= 7, f"GPU sm_{_cc[0]}{_cc[1]} too old — need sm_70+. Re-run kernel."
   ```

3. **Retry script** (`scripts/kaggle/cosyvoice3_retry.sh`) — loops up to 10 times, detects P100 abort from log, re-pushes automatically.

**Dataset mount path:** Kaggle mounts datasets at `/kaggle/input/datasets/<owner>/<dataset-slug>/` (not the shorthand `/kaggle/input/<slug>/`). Confirmed on 2026-04-07. Always use the full path.

## Gemini Report Analysis (2026-04-13)

External research report from Gemini: `/home/ff235/Downloads/Dan Carlin Style TTS Project.pdf`

### What it validates
- Static speaker embeddings average out Carlin's style variance — matches our emotion2vec finding (0 clusters)
- MSE/cross-entropy loss penalizes the dramatic outliers that ARE Carlin's signature — explains our "loss improves but quality degrades" observation
- Mode collapse on single-speaker data is expected with SFT — confirms our 16-experiment conclusion

### What it gets wrong about us
1. Recommends discrete style clustering for conditioning tokens — we proved 0 clusters exist (HDBSCAN, emotion2vec)
2. Recommends ElevenLabs PVC — ruled out by free-models-only constraint
3. Recommends CSP-FT (layer-selective fine-tuning, arXiv:2501.14273) — assumes discrete emotion categories in training data, which Carlin doesn't have

### Key new insight: SFT vs GRPO is the critical distinction
Gemini's central argument: **SFT only teaches imitation of the training data mean. GRPO (reinforcement learning) teaches the model to prefer expressiveness, pushing toward the dramatic tails of the distribution.** This directly addresses our root cause — all 16 experiments used SFT/LoRA objectives, which minimize reconstruction loss and collapse to the mean.

Fish Audio S2-Pro (4.4B) is GRPO-aligned during pretraining. Its instruction tags (`[dramatic]`, `[gravelly]`, `[intense]`, etc.) are trained with a reward model scoring semantic accuracy + timbre similarity + "acoustic preference." This is fundamentally different from our experiment #2 (text-prefix tags on SFT'd model), which failed because SFT overwrote the GRPO alignment.

### Critical gap: we never tested base S2-Pro tags for style variation
Our Fish S2 experiments (#1-9) all used models we SFT'd on Carlin data. Experiment #2 specifically tested style tags but on the SFT'd model — which likely destroyed GRPO alignment. The base S2-Pro model's built-in tag response (English TAR 88-93%) was never evaluated against our Bronze Age passages.

**Hypothesis:** Base S2-Pro with GRPO tags + Carlin reference clip (zero-shot) may produce style variation that our 16 SFT/LoRA experiments couldn't achieve. The tags tap into the model's RL-aligned expressiveness, not the collapsed SFT mean.

### S2S voice conversion (previously investigated)
Gemini recommends Speech-to-Speech (pilot narration → voice conversion to Carlin timbre). We investigated this earlier (2026-04-07):
- **OpenVoice V2** (MIT): Strips emotion/accents by design — disqualified
- **Seed-VC, kNN-VC**: Not evaluated — older methods, no evidence of prosody preservation
- **Conclusion at the time:** Voice conversion separates prosody from timbre; Carlin needs both together

The S2S concept is valid if a model can preserve pilot prosody while converting timbre. Newer models (Seed-VC, RVC) may warrant a second look, but lower priority than the S2-Pro GRPO tag test.

### Sesame CSM-1B
- Apache 2.0, 1.1B, 12GB VRAM, Llama backbone + Mimi tokenizer
- "Voice presence" = long-range consistency via narrative history
- Optimizes for **consistency** (same style throughout), not **variation** (style shifts)
- Wrong problem for us — we want dynamic range, not stability
- **Verdict: skip**

### Models mentioned but not actionable
- **GPT-SoVITS V3** (350M, 8GB VRAM): CSP-FT approach, but requires discrete emotion labels we can't produce
- **F5-TTS** (200M, 2-12GB VRAM): Already in our Plan C. Non-AR flow matching, ConvNeXt style conditioning. Worth probing if S2-Pro tags fail.

## Compute Options (2026-04-13, expanded)

| Resource | VRAM / Memory | Cost | Best for |
|---|---|---|---|
| Intel Arc XPU (local) | 28.5 GB shared | Free | S2-Pro int8 inference (10 GB, tested), data prep, eval, small models |
| Kaggle T4 x2 | 16 GB per card | Free (15 hrs/wk) | Zero-shot probes, small model inference |
| Kaggle TPU v3-8 | 128 GB HBM | Free (30 hrs/wk) | **Still no JAX TTS models — not useful** |
| Modal (intellicommtech) | A10G 24GB / A100-80GB | ~$13.68 remaining free | CosyVoice2 LoRA inference, known pipelines |
| **GCP $300 free credits (NEW)** | A100-40GB spot (~$1.20/hr), L4 spot (~$0.24/hr), T4 spot (~$0.11/hr) | $300 budget | **S2-Pro fine-tuning if needed, large-scale eval, production runs** |

**GCP changes the calculus:** A100-40GB spot at $1.20/hr means 250 hours of A100 time within the $300 budget. Even full SFT of S2-Pro (4.4B) becomes feasible: ~8 hrs training = ~$10.

**Note on S2-Pro fine-tuning risk:** GRPO alignment may be destroyed by SFT (same as what happened with our earlier experiments). If tags work on base model, prefer NOT to fine-tune — use zero-shot voice cloning instead. Only fine-tune if voice quality insufficient.

## Custom Per-Speaker Chunk-Conditioned TTS — Research Report (2026-06-06)

Full report (deep-research run, 30 claims adversarially verified, all titles fetched):
`/home/ff235/dev/podcast_ai/notes/research/per_speaker_chunk_conditioned_tts_2026-06-06.md` (+ `.pdf`, 17 pp).

One-paragraph digest — details, math, and citations live in the report:

- **Chunk-conditioning (prev-audio → next chunk) is sound, published prior art** (ICASSP 2023 audiobook context conditioning; VALL-E continuation; infilling objectives in Voicebox/E2/F5), but the naive version re-creates our chained-ICL drift: train/inference context mismatch (exposure bias) is the confirmed mechanism. Fix = hybrid teacher-forced/free-running training (L_total = L_TF + Σ w_n·L_FR), transplanted to chunk granularity (report §6, Algorithm A).
- **Style collapse is the objective, not the data**: GRPO-on-CER gives best intelligibility, worst human preference, measurably reduced F0 variance (ICASSP 2026); iterative DPO with ~200 preference pairs/round restored it. Never SFT an RL-aligned base and expect tags to survive (report §7).
- **VibeVoice-1.5B/7B** (MIT, 7.5 Hz continuous tokens, 90-min single pass, community LoRA at 16/48 GB) = new top base candidate — abolishes chunking instead of managing it. CosyVoice2 chunk-conditioned + hybrid-FR + DPO = the custom-training path on proven infra (report §11 Paths A/B).
- **Drifting**: zero TTS applications exist; DriftSE (speech enhancement, Interspeech 2026 sub) resolves the n+=1 degeneracy via frame-population positives in frozen WavLM space — transplantable; Path D research track.
- **From scratch at 73 h: no** (OZSpeech's own F5 500-h retrain collapsed, WER>0.95). Fine-tune.
- **DGX Spark**: sufficient for every path (128 GB unified its real niche), never necessary — whole program ≈ <\$200 of the \$300 GCP A100 credits; Spark ≈ 5-8× slower than one A100 for training (derived, no public training benchmarks exist).
