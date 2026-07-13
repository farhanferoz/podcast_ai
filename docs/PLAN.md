# PLAN.md — Podcast AI Implementation Plan

**Created:** 2026-04-07
**Status:** Active. Starts after Phase 0 kickoff approval.
**Supersedes:** Previous Fish S2 chunked-generation iteration (see `RESEARCH.md` for that work).

---

## 1. Objective and definition of done

**Goal:** Generate ~1 hour single-narrator podcast episodes in Dan Carlin's voice and style — including his prosodic range (whisper → shout), dramatic pacing, and within-sentence style shifts — from research input to finished audio file, end to end.

**Definition of done (one shipped episode):**
- ~9,000 words of fact-checked, source-cited script in Carlin style
- ~60 min of synthesized audio with stable voice identity throughout
- Voice similarity ≥ 0.75 vs reference, measured on randomly sampled 30s windows from across the full episode (not just the start)
- No audible amplitude decay, robotic-second-half, or speaker drift on subjective listen-through
- Post-produced: intro/outro, chapter markers, normalization, optional bed music
- Reproducible: same seed + script → same output

**Non-goals (descope explicitly):**
- Multi-speaker dialogue
- Real-time / streaming generation
- Multilingual
- Web UI
- Commercial / vendor TTS APIs (free models only — see §2)

**Dev topic (until first production episode):** *Darkness Buries the Bronze Age* (Bronze Age Collapse, ~1200 BCE). Reference clip already on disk at `data/dan_carlin_ref/candidate_3_09-darkness-buries-the-bronze-age_809s.wav`. Used only for development/evaluation, not redistribution.

---

## 2. Constraints

- **Free models only.** No commercial TTS APIs (MiniMax-Speech, ElevenLabs, etc.). Open weights only. This drops MiniMax-Speech from the bake-off and avoids vendor lock-in.
- **Open licenses preferred** but research/eval-only licenses (e.g. F5-TTS CC-BY-NC) are allowed for benchmarking, not for shipping production episodes.
- **Modal credit budget: ~$28 remaining** of original $30. Hard wall at $20 of additional spend before reassessing scope.
- **Compute is tiered** — see §3 — and we only use the cheapest tier that does the job.

---

## 3. Compute matrix

| Resource | Strengths | Limits | Best used for |
|---|---|---|---|
| **Local CPU + Intel Arc XPU** (28.5 GB shared) | Free, always available, full filesystem access | Arc shared-memory crashes on >3B AR models (proven w/ Fish S2). PyTorch XPU support patchy. | Data prep, dataset curation, audio analysis, evaluation harness, script generation (Claude API only), audio post-production (pydub/librosa/ffmpeg), small-model smoke tests |
| **Kaggle GPU** (T4 ×2 or P100, 15 hrs/wk) | Free, 16 GB VRAM/card | 9-hour session limit, no persistent state, slow weight uploads, T4 is older silicon | Cheap model probes ("does this run + produce reasonable output before I commit Modal credits?"). Quick zero-shot inference of <3B models. |
| **Kaggle TPU v3-8** (128 GB HBM, 30 hrs/wk) | Free, huge memory | None of our candidate TTS models have JAX/Flax ports. PyTorch-XLA support brittle. **Porting effort > value.** | **Standby — not in critical path.** Reconsider only if we discover a JAX-native TTS model or hit a measurable bottleneck the others can't solve. |
| **Modal A10G** (22 GB dedicated, ~$28 left) | Proven pipeline, persistent volume with Carlin reference + 12 hr corpus already uploaded, fail-fast preflight infra exists | $1.10/hr | Ground-truth runs that need reproducibility, fine-tuning runs, anything that needs the data already on the volume, production episode generation |

**Compute decision rule:**
1. If it's Python/audio-only → local
2. If it needs a GPU once to check feasibility → Kaggle GPU
3. If it needs reproducible/controlled GPU runs or already-uploaded data → Modal
4. TPU → ignore unless a measured bottleneck forces reconsideration

---

## 4. Parallel work tracks

We've been serializing on TTS R&D and shipping nothing else. Three tracks run in parallel:

| Track | Compute | Depends on | Blocked by |
|---|---|---|---|
| **A. TTS model bake-off** | Kaggle GPU + Modal | Carlin reference clip (have it) | Phase 0 harness |
| **B. Script generation pipeline** | Local (Claude API) | Source materials, style profile | Nothing — start now |
| **C. Audio production pipeline** | Local (CPU) | Any audio output (placeholder OK) | Nothing — start now |

Tracks B and C reach a working end-to-end skeleton **before** Track A ships its final model. The day Track A picks a winner, we plug it in and have a complete episode the same day.

---

## 5. Phase-by-phase plan with decision gates

### Phase 0 — Evaluation harness (Track A, 1-2 days, local, $0)

**Why:** Without an objective harness we keep iterating in circles on subjective audio quality. This is the highest-leverage thing to build first.

**Build:**
- `tests/eval_corpus/` — frozen test corpus, committed to repo
- `src/podcast_ai/evaluation/harness.py` — `evaluate(model_name, generated_wav, reference_wav, transcript) -> EvalResult`
- `src/podcast_ai/evaluation/metrics.py` — voice similarity, windowed RMS slope, F0 std-dev, WER (Whisper-small)
- HTML/markdown report writer

**Test corpus** (curated once, reused everywhere):

| Passage | Length | Content | Tests for |
|---|---|---|---|
| `p01_calm` | ~30s | Conversational Carlin opening | Baseline timbre |
| `p02_dramatic` | ~30s | Intense battle description | High-energy timbre |
| `p03_transition` | ~30s | Calm→intense within sentence | Within-passage style shift |
| `p04_mixed` | ~2 min | Paragraph mixing all styles | Moderate-length consistency |
| `p05_section` | ~5 min | Full Carlin-style section | First exposure-bias stress test |
| `p06_episode` | ~60 min | Full episode-length script | The real test — Modal only, Phase 2 |

All passages derived from the Bronze Age Collapse reference episode so we have ground-truth audio for similarity scoring.

**Metrics with hard thresholds:**

| Metric | Threshold | How |
|---|---|---|
| `voice_similarity` | ≥ 0.75 (≥ 0.65 for 30s probes) | Speaker embedding cosine vs reference |
| `amplitude_drift_db_per_sec` | ≤ 1.0 dB/sec on `p05`, `p06` | RMS in 1s windows, linear regression slope |
| `f0_std_ratio` | within 0.8-1.2× of reference | librosa pyin |
| `wer` | ≤ 0.10 | Whisper-small transcription vs source text |
| `subjective_pass` | yes/no | You listen, no surrogate |

**Gate G0:** Run harness on existing Fish S2 chunked output. It must score it as failing (≥1 dB/sec decay on chunks >5s). If yes → Phase 1. If no → harness is broken, fix before any GPU spend.

### Phase 1 — Zero-shot probes (Track A, 2-3 days, free/$0.15)

**Compute: split by VRAM requirement:**
- **CosyVoice 3 (0.5B, ~3 GB VRAM)** → Kaggle T4 (free). Script: `scripts/kaggle/phase1_cosyvoice3.py`
- **Higgs Audio v2.5 (3B, 24 GB VRAM min)** → Modal A10G directly ($0.10-0.15). Script: `scripts/modal/phase1_higgs_probe.py`
- **F5-TTS** (non-AR control, CC-BY-NC eval only) → Kaggle T4 after CosyVoice probe

**Why the split:** Higgs requires 24 GB dedicated VRAM — T4 has 16 GB, insufficient. CosyVoice 3's 0.5B variant comfortably fits T4. Confirmed by VRAM analysis.

**Pre-flight: transcribe reference clip (local, once):**
```bash
cd /home/ff235/dev/podcast_ai
uv run python -c "
import whisper
m = whisper.load_model('small')
r = m.transcribe('data/dan_carlin_ref/clip_56_200s_15s.wav', language='en')
print(repr(r['text']))
"
```
Paste output into `REF_TRANSCRIPTION` at top of both probe scripts.

**Upload reference to Kaggle (one-time):**
- Create private Kaggle dataset `dan-carlin-ref`
- Upload `data/dan_carlin_ref/clip_56_200s_15s.wav`
- Add as input to the notebook

**Upload reference to Modal volume (one-time):**
```bash
modal volume put podcast-ai-data \
    data/dan_carlin_ref/clip_56_200s_15s.wav \
    data/dan_carlin_ref/clip_56_200s_15s.wav
```

**Models to probe** (free/open only):
1. **CosyVoice 3** (Apache 2.0, 0.5B) — hybrid AR+DiT decoder, Kaggle T4
2. **Chatterbox-Turbo** (ResembleAI, MIT, ~4.5 GB VRAM) — proven 18-hr audiobook generation, Modal A10G
   - *Replaces Higgs Audio v2.5: dead-end. HF model uses `higgs_audio_v2`/`HiggsAudioV2ForConditionalGeneration` architecture but the open-source code only registers `higgs_audio`. Architecture mismatch → `Padding_idx must be within num_embeddings`. No released fix. No v2.5 weights on HF at all.*
3. **F5-TTS** as non-AR control — CC-BY-NC weights, eval-only, Kaggle T4 after above

**Per model:** generates p01/p02/p03 only (short passages). Inline eval (voice_sim, amplitude_decay, WER) written into each script — no audio_commons dependency on cloud. Full harness runs locally after download.

We do **not** run long passages in Phase 1. Cloud sessions are flaky and we don't lose 10-min generations halfway through.

**Gate G1:** At least one model achieves voice_similarity ≥ 0.65 on the 30s passages. If yes → Phase 2 with passing models. If no → reassess: is reference clip / metrics broken? Audit before spending more Modal.

#### Phase 1 actual result (2026-04-07)

| Model | voice_sim | decay (dB/s) | Quant G1 | Subjective | Verdict |
|---|---|---|---|---|---|
| Chatterbox-Turbo | 0.878–0.922 | 0.047–0.242 | PASS | **Becomes unintelligible** after 21-30s on p01/p02; p03 fully unintelligible | **ELIMINATED** — exposure-bias drift, matches arXiv:2509.17021 |
| CosyVoice2-0.5B | 0.894–0.914 | 0.008–0.054 | PASS | Stays intelligible throughout. Voice IS Carlin. **But style is flat** — p01/p02/p03 sound nearly identical despite content differences | **Advances** with style-flatness caveat |

**Key finding:** Quantitative G1 is necessary but not sufficient. Both models passed it; one fails the ear test. The user's listening was the decisive gate.

**Implications for next phase:**
- Chatterbox is dead — no point running it through Phase 2
- CosyVoice style flatness might be (a) fixable with passage-specific instruction prompting, or (b) a zero-shot ceiling that needs LoRA. We don't know yet. Phase 1.5 answers this for free before committing to Phase 2 compute.

### Phase 1.5 — Style probe (free, ~1 hr Kaggle, no Modal)

**Goal:** Find out if CosyVoice2's style flatness can be fixed with per-passage instruction prompts before committing to Phase 2 (long-form $) or Phase 3 (LoRA training $$).

**Compute:** Kaggle T4 (free). Reuse `scripts/kaggle/phase1_cosyvoice3.py` with passage-specific `VOICE_INSTRUCTION` per passage instead of one generic instruction.

**Method:**
- p01_calm instruction: `"Calm, deliberate, analytical narration with measured pacing"`
- p02_dramatic instruction: `"Urgent, dramatic delivery, short punchy sentences, heavy pauses on em-dashes"`
- p03_transition instruction: `"Reflective opening shifting to building intensity in the second half"`

Same reference clip, same passages, only the instruction strings differ. One Kaggle run, ~30 min.

**Gate G1.5 (human, blind A/B):**
- v1.5 outputs vs Phase 1 outputs in random order
- Pass criterion: p01 vs p02 must sound noticeably different in the v1.5 outputs (unlike Phase 1 where they sounded identical)

**Decision tree:**
- Style differentiation visible → instruction prompting is a usable lever; Phase 2 runs with passage-specific prompts; Phase 3 LoRA may shrink or be unnecessary
- No differentiation → zero-shot ceiling confirmed; Phase 3 LoRA is required and Phase 2 still runs to validate long-form survival of zero-shot

### Phase 2 — Modal head-to-head on real workloads (Track A, 2-3 days, ~$5)

**Compute:** Modal A10G. Reuse `scripts/modal/longform.py` skeleton, swap model.

**For each model that passed G1:**
1. Generate the 2-min, 5-min, **and 60-min stress passages**
2. Use whatever native long-form mechanism the model ships with (Higgs has explicit chunking; CosyVoice has long-form helpers; F5-TTS sliding window)
3. Run harness on every chunk window across the 60-min output (not just boundaries)
4. Subjective listen pass — you, on speakers, with blind labels

**Gate G2 — the big one:**

| Best result | Decision |
|---|---|
| voice_sim ≥ 0.75 across 90% of windows in 60-min, decay ≤ 1 dB/sec, no robotic-second-half | **Commit, skip Phase 3** |
| voice_sim 0.60-0.75 OR audible-but-not-fatal drift | **Phase 3 (LoRA) on best marginal model** |
| All models <0.60 on 60-min | **Escalation gate, see §7** |

### Phase 3 — LoRA fine-tune CosyVoice2-0.5B on Dan Carlin (conditional, 4-7 days, $15-30 hard wall)

**Conditional on:** Phase 1.5 gate G1.5 fails OR Phase 2 gate G2 indicates style flatness over long-form.

**Goal:** A LoRA adapter that makes CosyVoice2-0.5B produce audibly distinct prosody for analytical vs dramatic passages while preserving the existing voice timbre and avoiding long-form drift.

**Base model:** CosyVoice2-0.5B (G1 winner). Apache 2.0. The LM backbone is Qwen2 → standard PEFT/HuggingFace LoRA tooling applies cleanly.

**Method (defaults — change only after a gate fails):**
- LoRA on the Qwen2 LM only in v1 (decoder + vocoder frozen)
- Rank 32, alpha 64, dropout 0.05
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj` + MLP `gate_proj`/`up_proj`/`down_proj` of every Qwen2 attention block
- LR 2e-6 cosine warmup (validated in `research_vendor_bugs.md`)
- bf16, effective batch size 32
- Standard SFT loss in v1 (hybrid teacher forcing only added in v2 if drift gate fails)

**Compute:** Modal A10G for training (fast, predictable). Kaggle T4 only for cheap inference probes.

**Source data:** `/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS/` — 65 episodes, ~100+ hrs raw, ~1.8 GB compressed. Filter aggressively to 20-30 hrs of clean Carlin-only segments.

#### Phase 3.1 — Data preparation (~1 day, free, local CPU/GPU)

**Pipeline (`scripts/data/build_carlin_corpus.py`):**
1. Convert opus → 24 kHz mono wav (ffmpeg, parallelizable)
2. Diarize with `pyannote/speaker-diarization-3.1` (free, HF) — Hardcore History contains non-Carlin audio (re-enacted speeches, archival clips, music beds); we MUST filter
3. Identify Carlin's speaker label automatically by enrolling against the existing reference clip `clip_56_200s_15s.wav`
4. Extract Carlin-only segments ≥ 3s
5. Transcribe with Whisper-large-v3 (segment-level word timestamps)
6. Re-segment by sentence boundaries → target chunks **15-30 seconds containing complete sentences**
7. Quality filter: SNR ≥ 20 dB, NISQA ≥ threshold, Demucs vocals ratio ≥ 0.85, Whisper avg-logprob > -0.5, speech rate 120-200 wpm
8. Output JSONL: `{audio_path, text, duration, source_episode, start_s, end_s, speaker_id}`. Train/val 95/5 split **by episode, not by chunk** (prevents leakage)

**Why 15-30s sentence-aligned:** training-distribution match for CosyVoice2 + style transitions only appear in chunks ≥ 15s + sentence-boundary cuts prevent bad pause patterns. **Critical:** 5s chunks would never expose the model to a calm→dramatic transition; the model can't learn what it never sees.

**Fail-early checks (run BEFORE processing all 65 episodes):**

| Check | How | Cost | Catches |
|---|---|---|---|
| 1-episode dry run end-to-end | Process episode 09 (34 min) through full pipeline | ~10 min | Pipeline bugs, encoding issues |
| Diarization sanity | On dry-run episode, count distinct speakers | seconds | Carlin not dominant → wrong target |
| Whisper alignment spot-check | 3 random chunks with transcript open | 5 min | Text/audio mismatch (the v3 monotone disaster — `project_data_mismatch.md`) |
| Yield projection | `(chunks_after_filter / chunks_raw) × 100hrs` | seconds | Over-aggressive filter → not enough data |

Stop and debug if any fail. Do NOT process the other 64 episodes until dry-run is clean.

**Quantitative gates (after full corpus build):**

| Metric | Threshold | If fails |
|---|---|---|
| Total clean hours | ≥ 20 hrs (target 30-40) | Lower SNR threshold from 20 to 15 dB |
| Mean chunk duration | 15-30s | Re-tune sentence-boundary detector |
| Chunk duration std | < 10s | Outliers — re-check Whisper word timestamps |
| Mean speech rate | 130-180 wpm | Out-of-range = bad alignment, drop those chunks |
| % chunks passing NISQA | ≥ 90% | Source is too noisy — try Demucs vocals stem |
| % single-speaker (Carlin only) | 100% | Diarization failing — manual speaker enrollment |

**Human gate (the make-or-break check):**

Sample 10 random chunks from final JSONL. For each, listen with transcript open and judge:
1. Is it 100% Carlin's voice (no co-host, no clip, no music)?
2. Does the audio match the transcript word-for-word?
3. Does it start and end on a natural sentence boundary?
4. Is the audio clean enough to be acceptable training data?

**Pass criterion: 10/10 chunks must pass all 4 questions.** The single most common cause of TTS fine-tune failure is text/audio mismatch (`feedback_verify_data.md`).

#### Phase 3.2 — Training v1 (~1 day, ~$5-10 Modal)

**Goal:** A LoRA adapter that produces audibly different prosody for p01_calm vs p02_dramatic.

**Fail-early checks (run BEFORE the full training run):**

| Check | How | Cost | Catches |
|---|---|---|---|
| Smoke test: 10 steps on tiny subset | Train 32 chunks for 10 steps; verify loss decreases | 2 min | Broken data loader, broken loss, broken adapter wiring |
| Gradient sanity | Print grad norms after step 5; LoRA params must have non-zero grads, base model must have zero | seconds | LoRA not actually attached |
| VRAM headroom check | Peak VRAM < 80% of GPU capacity at full batch | seconds | OOM mid-training |
| Generate-before-training | Save baseline output for p01-p03 from base model | 5 min | Needed for the A/B at the end |
| 100-step loss trajectory | Run 100 steps, plot loss curve | 10 min | Loss not decreasing → wrong LR/data/LoRA config |

**Stop and debug if loss does not drop from ~8 to ~5 over the first 100 steps** (threshold from `research_vendor_bugs.md` Issue #179).

**Quantitative gates (during training):**
- Train loss must decrease monotonically over first 500 steps (5% noise allowed)
- Val loss tracked every 500 steps; lowest val loss = best checkpoint
- **Early stop trigger:** val loss > train loss for 2000+ consecutive steps → overfitting, use earlier checkpoint
- **Plateau trigger:** train loss flat (Δ < 0.5%) for 2000+ steps before step 2000 → undertrained, kill and retry with higher LR or rank

**Quantitative gates (post-training, re-run Phase 1 harness):**

| Metric | Threshold | If fails |
|---|---|---|
| voice_sim on p01-p03 | ≥ 0.85 (zero-shot baseline 0.89-0.91) | LoRA too aggressive — reduce rank to 16 |
| amplitude_decay | ≤ 0.5 dB/s | Exposure bias — escalate to v2 with hybrid TF |
| WER (Whisper-large-v3) | ≤ 0.15 | Alignment broken or model collapsed |
| Generation success on all 3 | 3/3 | Catastrophic failure |

**Human gate (THE critical gate for this phase):**

Blind A/B with 6 wavs in random order:
- v1 LoRA × {p01, p02, p03}
- Phase 1 zero-shot baseline × {p01, p02, p03}

You judge each:
1. Is it Carlin? (0 / partial / yes)
2. Does p02 sound more urgent than p01? (yes / no / equivalent)
3. Does p03 have a register shift halfway through? (yes / no)
4. Compared to the other version of the same passage, which sounds more like Dan Carlin doing his job? (A / B / equivalent)

**Pass criteria:**
- v1 must equal or beat baseline on Q1 (didn't lose timbre)
- v1 must beat baseline on Q2 for 2 of 3 passages (got prosodic differentiation — the whole point)
- v1 must beat baseline on Q4 for 2 of 3 passages

If pass → Phase 3.3.
If Q2 fails → v2 with decoder LoRA added.
If Q1 fails → reduce LoRA rank, retrain.
If Q4 fails universally → data quality issue, return to Phase 3.1.

#### Phase 3.3 — Long-form validation (~half day, ~$0.50-1.00 Modal)

**Goal:** Verify the LoRA'd model survives 60-min generation without drift.

**Fail-early checks (5-min before 60-min — key cost discipline):**

| Check | How | Cost | Catches |
|---|---|---|---|
| 5-min passage first | Generate p04 (5 min) before p07 (60 min) | ~$0.05 | Drift visible at 5 min → fix training, don't waste $1 on 60-min |
| Sliding window harness on 5-min | Windowed eval, check if any window fails | seconds | Localized degradation invisible in averages |
| Spot-listen | Listen to 0-30s and 240-270s | 1 min | Audible failure modes the metrics miss |

**Only proceed to 60-min if 5-min has voice_sim ≥ 0.75 in EVERY 30s window AND no audible degradation in spot-listen.**

**Quantitative gates (60-min, sliding 30s windows):**

| Metric | Threshold | What it tests |
|---|---|---|
| voice_sim | ≥ 0.75 in ≥ 90% of windows | Maintained character |
| amplitude_decay | ≤ 1.0 dB/s averaged | No global volume drift |
| Per-window decay | No window > 2.0 dB/s | No localized blowup |
| WER per 1-min segment | None > 0.20 | Catches drift-into-noise (Chatterbox failure mode) |
| Speech rate variance | < 30 wpm across windows | Catches v5 "slow speech" failure |
| Generation completes | yes | Sanity |

**Human gate:**

Listen to three 90-second windows from the 60-min output, blind to position:
- Window A: minutes 0-1.5
- Window B: minutes 28.5-30
- Window C: minutes 58.5-60

You don't know which is which. Rank by quality and Carlin-likeness.

**Pass criterion:** You cannot reliably identify Window C as the worst. If you can → drift, escalate to v2.

#### Phase 3.4 — Iteration matrix (v2, v3 if needed)

If v1 fails a gate, change ONE variable at a time (we have research evidence for what each does):

| Failure observed | Cause | Fix in v2 | Reference |
|---|---|---|---|
| voice_sim drops | LoRA too aggressive | Reduce rank 32 → 16 | Standard PEFT guidance |
| Style still flat | Decoder frozen | Add LoRA to flow-matching decoder | `research_frozen_code_predictor.md` |
| Drift mid-passage in 5-min | Exposure bias | Add hybrid TF (p=0.2) | RESEARCH.md §4 |
| Drift only in 60-min | Severe exposure bias | Hybrid TF p=0.3 + reduce max chunk to 20s | arXiv:2509.17021 |
| Slow speech (wpm < 120) | Chunks too long | Lower max chunk to 25s | RESEARCH.md v5 lesson |
| Sounds nothing like Carlin | Data alignment broken | Re-run Phase 3.1 sanity | `project_data_mismatch.md` |
| Repetition/loops | EOS prediction broken | Hybrid TF includes EOS protection | arXiv:2509.17021 §3.2 |
| Noisy/distorted | Noisy training data | Raise NISQA threshold, re-filter | RESEARCH.md §3 |

**Hard stop after v3.** If three iterations don't get past gates, the problem is structural. Escalate to:
- Try full SFT instead of LoRA
- Try a different base model (F5-TTS / IndexTTS / MaskGCT shortlist)
- Reassess scope

#### Phase 3 cost discipline

| Sub-phase | Compute cost | Cumulative |
|---|---|---|
| 3.1 Data prep | $0 (local) | $0 |
| 3.2 Training v1 | $5-10 | $5-10 |
| 3.3 5-min validation | ~$0.05 | $5-10 |
| 3.3 60-min validation (only if 5-min passes) | ~$0.50-1.00 | $6-11 |
| 3.4 v2 (if needed) | $5-10 | $11-21 |
| 3.4 v3 (if needed) | $5-10 | $16-31 |

**Hard wall at $30 of Modal spend on Phase 3.** If we're not past gates by then, stop and reassess architecture choice rather than burning more credits on parameter tweaks.

#### Phase 3 reference points (commercial / academic SOTA)

| Practice | ElevenLabs PVC | Muyan-TTS | Our plan | Why diverge |
|---|---|---|---|---|
| Min training data | 30 min | n/a | 30 min | — |
| Optimal | 2-3 hrs | 100K hrs total corpus | **20-40 hrs of Carlin** | We have 100+ hrs raw, can exceed PVC ceiling |
| Style mixing | "keep animated OR subdued, don't mix" | Not specified | **Deliberately mixed** | Carlin's value IS the variation |
| Chunk size | 30-min uploads, model splits internally | 1-min uniform | 15-30s sentence-aligned | Match CosyVoice2 training distribution |
| Quality filter | "replicates ALL unwanted audio" → must be clean | NISQA | NISQA + SNR + Demucs vocals ratio | — |
| Exposure bias mitigation | Closed-source, unknown | Not addressed | Hybrid TF in v2 if v1 drifts | RESEARCH.md §4 |

The structural advantage over ElevenLabs PVC: they cap at 3 hrs because that's the commercial sweet spot for paying customers. We have 100+ hrs of Carlin. arXiv:2603.10904 shows high-variability speakers like Carlin gain DNS-MOS +0.42 from more data. **More data + deliberate style mixing is our biggest lever vs commercial baselines.**

**Gate G3 (entry to Phase 4):** Phase 3.3 passes both quantitative and human gates with v1, v2, or v3 (whichever succeeds first).

### Phase 4 — StyleTTS2 path (style controllability, conditional, 1-2 weeks) — **CLOSED: ALL GATES FAILED**

**FINAL VERDICT (2026-04-12):** Voice-level style variation is a dead end. 9 total experiments across CosyVoice2 (8) and StyleTTS2 (1 finetune). None produced audible style differentiation that passes the human gate. Root cause confirmed: Carlin's prosody is a continuous single-speaker manifold with no discrete modes. emotion2vec HDBSCAN finds 0 clusters (100% noise). Cross-chunk energy std only 3.4 dB. No voice architecture can produce discrete style modes from a continuous distribution.

**Production decision:** CosyVoice2 LoRA (Phase 3.2 v2, voice_sim = 0.906) is the production voice model. Style variation moves to the script layer (Track B) — pacing, sentence length, question density, etc., not voice-level prosody manipulation.

**Why this existed:** Phase 3 confirmed CosyVoice2 cannot produce style variation regardless of approach. 8 voice-level approaches failed (LoRA at 2 LRs, instruct mode, CFG sweep, etc.). emotion2vec embeddings of Carlin form ONE continuous manifold (HDBSCAN finds zero discrete clusters), so discrete style labeling is also a non-starter. We needed a different architecture.

**Architectural rationale:** CosyVoice2's prosody is implicit in its LM and collapses to the mean. StyleTTS2 has explicit, named, continuous style controls (`embedding_scale` CFG knob, `beta` prosody mix, `alpha` timbre lock, stochastic diffusion sampler). It is architecturally designed to resist mode collapse — the opposite of CosyVoice2's failure mode.

**Trade-off (moot):** StyleTTS2 voice quality is comparable to CosyVoice2 (MOS ~4.3 on LJSpeech), but the LoRA we built for Carlin's voice does NOT transfer. We would need to retrain from scratch — not pursued because the architecture also failed gate.

#### Phase 4A — Zero-training probe (Kaggle T4, 1 day, $0) — **GATE G4A: FAIL**

**Goal:** Verify StyleTTS2's continuous style controls actually produce audibly distinct deliveries on a Carlin reference clip BEFORE committing training compute.

**Method:**
1. Clone yl4579/StyleTTS2 on Kaggle T4
2. Download LibriTTS pretrained checkpoint
3. Use existing reference clip `data/dan_carlin_ref/clip_56_200s_15s.wav` as `ref_s`
4. Generate p01/p02/p03 (Bronze Age passages from Phase 0 corpus) with parameter sweep:
   - `embedding_scale` ∈ {0.5, 1.0, 1.5, 2.0}
   - `beta` ∈ {0.3, 0.5, 0.7, 0.9}
   - `alpha` fixed low (0.3) to preserve voice
   - 5 diffusion steps
5. Listen for variation across the 16 combinations

**Gate G4A (human, blind):** Do dramatic and analytical settings produce *audibly distinct* deliveries while still sounding like the reference speaker? If yes → Phase 4B. If no → Architecture is also flat for our use case → consider F5-TTS as Plan C.

**Success criterion:** Same text generated at low embedding_scale + low beta vs high embedding_scale + high beta must sound noticeably different in pacing, intensity, or pitch range.

**Actual result:** FAIL. Style flat and formulaic, voice below CosyVoice2 LoRA quality. Proceeded to 4B anyway to test whether finetune on Carlin data would unlock the diffusion controls.

#### Phase 4B — Finetune on Carlin (Modal A100-80GB, ~$16, 1-2 days) — **GATE G4B: FAIL**

**Conditional on:** Phase 4A passes G4A.

**Compute:** Modal A10G (need new account, $30 free credits). T4 marginal for training due to memory constraints with `max_len=400`.

**Method:**
1. Port phoneme transcripts: Carlin chunks → espeak phonemes (local, 1 hour)
2. Build train/val lists in StyleTTS2 format (`path|phonemes|speaker_id`)
3. Init from LibriTTS pretrained checkpoint (NOT scratch — preserves expressive prior)
4. Run `train_finetune_accelerate.py`:
   - SLM discriminator ON (critical — prevents collapse to flat)
   - LR 1e-5 (conservative to avoid catastrophic forgetting)
   - 5-10 epochs
   - `max_len=400` for memory
   - bf16
5. Validate every epoch with G4A passages

**Quantitative gates (per epoch):**
- Voice similarity vs Carlin reference ≥ 0.75
- Output at high embedding_scale must measurably differ from low (frame-energy std ratio > 1.3)
- SLM discriminator loss non-zero (collapse early-warning)

**Human gate G4B:** Same as G4A but with finetuned model. Plus: voice must be recognizably Carlin in addition to being controllable.

**Actual result (2026-04-12):** Training completed (2 epochs, 6448 steps, A100-80GB, ~$16.32 total). Quantitative spread confirmed (duration variance 45% across sweep). Human listen: FAIL. Style variation present in duration metrics but not audible as Carlin prosodic range. Confirms root cause is the continuous-manifold problem, not architecture. Closing Phase 4.

**Failure modes (early warning signs):**
- Output identical regardless of embedding_scale → SLM discriminator not engaging or LR too high
- Voice drifts off Carlin at high beta → expected, cap beta in production
- Punctuation pauses sound wrong → espeak phonemization issue, fix transcripts
- Style variance collapses by epoch 5 → freeze style encoder, only finetune duration/decoder

#### Phase 4C — Style manifold calibration — **CANCELLED (G4B failed)**

**Goal:** Map our existing emotion2vec scores → StyleTTS2 inference parameters. Turns the continuous manifold we already extracted into a per-sentence intensity knob.

**Method:**
1. For 500 held-out Carlin chunks: compute emotion2vec embedding → fit into PCA space
2. For each chunk, compute StyleTTS2 style vector via reference encoder
3. Fit a regressor: `intensity_score → (embedding_scale, beta)`
4. Validate: pick a fresh sentence, run regressor, generate, listen

**Output:** A function `text → (StyleTTS2 params)` we can call from the script generator.

#### Phase 4D — Long-form integration — **CANCELLED (G4B failed)**

**Method:**
1. Use `LFinference()` for sentence-by-sentence generation with `s_prev` carried across sentences
2. Reset `s_prev=None` at paragraph breaks
3. Per-sentence intensity comes from script generator (or rule-based for first iteration)
4. Test on 5-min and then 60-min stress passages

**Gates G4D:** Same as Phase 3.3 long-form gates (voice_sim ≥0.75 across windows, no audible drift).

**Phase 4 cost discipline (REVISED 2026-04-11 after blowout):**

| Sub-phase | Original est | Revised | Actual |
|---|---|---|---|
| 4A Probe | $0 (Kaggle) | $0 | $0 |
| 4B Finetune | $5 | $11–15 | TBD |
| 4C Calibration | $0 (local) | $0 | — |
| 4D Long-form | $1 | $2 | — |

**Lessons from 4B (must NOT repeat):**

1. **GPU spec mistakes burned ~$5** in failed launches:
   - `gpu="A100"` defaults to **A100-80GB at $4/hr** — always be explicit (`A100-40GB`, `L40S`, etc.)
   - `cpu=8, memory=32768` adds **~$1.85/hr OVERHEAD** on top of GPU. Default to `cpu=4, memory=16384` unless measured otherwise.
   - **L40S (48 GB, $1.95/hr)** is the right choice for medium TTS finetune jobs.
   - Total realistic 4B rate: **$2.95/hr** on L40S (not $3.10 A100-40 not $5.85 A100-80)

2. **Always run a smoke test BEFORE the full job** to measure actual step time and OOM behaviour. The $5 we burned was 5 failed launches discovering: PLBERT 512 token limit, OOM at batch=8 on A10G, OOM at batch=8 on A100-40, then OOM at batch=8 on A100-80. A 5-step smoke would have caught all of these in $0.50.

3. **Workspace spend cap:** new Modal workspaces have a default $5-10 spend cap. Hit this on 2026-04-11 and had to add a payment method to unblock. Always check the cap before starting a multi-hour job.

**Hard wall at $20** of new Modal credits. If 4B fails after one retry, fall back to F5-TTS (Plan C).

**Plan C (if StyleTTS2 also fails):** F5-TTS (MIT, flow-matching, more expressive prior than CosyVoice2). NOT FastSpeech2 (voice quality too low).

### Phase 4.5 — S2-Pro GRPO tag probe (NEW, 2026-04-13) — **ACTIVE**

**Why this exists:** External research (Gemini report, 2026-04-13) identified a critical gap: all 16 style experiments used SFT/LoRA objectives, which collapse to the training data mean. Fish Audio S2-Pro (4.4B) uses GRPO (reinforcement learning) during pretraining, which teaches the model to *prefer expressiveness* rather than imitate the average. Its inline tags (`[dramatic]`, `[intense]`, `[gravelly]`) are RL-aligned with 88-93% English adherence rate.

**Critical insight:** Our experiment #2 (text-prefix tags) failed because it was tested on our SFT'd model — SFT likely destroyed the GRPO alignment. The base S2-Pro model's tag response was never tested for Carlin style variation.

**We already have S2-Pro int8 running locally** at `/home/ff235/dev/fish-speech/` (10 GB, tested 2026-04-06). The probe is free and immediate.

#### Phase 4.5A — Zero-shot tag probe (local XPU, free, ~2 hours)

**Method:**
1. Run base S2-Pro int8 (NO fine-tuning, NO SFT) with Carlin reference clip for zero-shot voice cloning
2. Generate p01/p02/p03 Bronze Age passages with per-passage inline tags:
   - p01: `[calm, measured, analytical narration]`
   - p02: `[intense, dramatic, gravelly, urgent delivery]`
   - p03: `[reflective opening, building to intensity]`
3. Generate same passages WITHOUT tags (baseline)
4. Measure voice_sim vs Carlin reference
5. **Human blind A/B: do tagged outputs sound audibly different from each other AND from baseline?**

**Gate G4.5A (human, blind):**
- Tags produce audibly distinct deliveries across p01/p02/p03? (YES/NO)
- Voice quality acceptable (voice_sim ≥ 0.65 for zero-shot)? (YES/NO)

**Decision tree:**

| Tags work? | Voice good (≥0.75)? | Action |
|---|---|---|
| YES | YES | S2-Pro replaces CosyVoice2 LoRA as production model. Skip to Phase 5. |
| YES | Marginal (0.65-0.75) | Phase 4.5B: light fine-tune on GCP to improve voice without destroying GRPO |
| YES | Bad (<0.65) | Phase 4.5B: fine-tune on GCP, risk destroying GRPO — test carefully |
| NO | — | Tags don't help. Stay with CosyVoice2 LoRA + script-layer style (Phase 5). |

#### Phase 4.5B — S2-Pro fine-tune preserving GRPO (conditional, GCP A100 spot, ~$10-20)

**Only if G4.5A passes on tags but fails on voice quality.**

**Compute:** GCP $300 free credits → A100-40GB spot (~$1.20/hr). 250 GPU-hours available.

**Key risk:** SFT may destroy GRPO alignment (exactly what happened to our 1.7B experiments). Mitigations:
- LoRA only (rank 16-32), NOT full SFT — limits parameter drift
- Very low LR (1e-6 for 4.4B)
- Validate tag response at each checkpoint — if tags stop working, stop training
- Short training (1-2 epochs) — voice adaptation, not style retraining

**S2-Pro license note:** Fish Audio Research License — non-commercial free. OK for eval/research. Production use requires paid license OR we use the approach to prove the concept and then apply the same GRPO technique to an Apache-licensed base model.

#### Compute matrix (updated 2026-04-13)

| Resource | VRAM | Cost | Phase 4.5 role |
|---|---|---|---|
| Intel Arc XPU (local) | 28.5 GB shared | Free | **Phase 4.5A: S2-Pro int8 inference (10 GB, already working)** |
| Kaggle T4 | 16 GB | Free | Backup inference if XPU issues |
| Kaggle TPU v3-8 | 128 GB HBM | Free | Still no JAX TTS models |
| Modal (intellicommtech) | A10G-A100 | ~$13.68 left | CosyVoice2 LoRA if we stay on current path |
| **GCP $300 free credits** | A100-40GB spot | ~$1.20/hr | **Phase 4.5B: S2-Pro fine-tune if needed (~$10-20)** |

### Phase 5 — Production pipeline integration (3-5 days, ~$3) — **PENDING Phase 4.5 result**

**Production architecture (depends on Phase 4.5 outcome):**

**Option A (if Phase 4.5 succeeds):** S2-Pro with GRPO tags
- Voice: S2-Pro zero-shot clone (or lightly fine-tuned) with Carlin reference
- Style: inline tags per sentence, driven by script annotations
- Advantage: voice + style in one model

**Option B (if Phase 4.5 fails / tags don't work):** CosyVoice2 LoRA + script-layer style
- Voice: CosyVoice2-0.5B LoRA (Phase 3.2 v2) — voice_sim 0.906, human gate PASS
  - Checkpoint: Modal volume `output/phase3_lora/checkpoints/best_adapter` (step 1500)
  - Inference: zero-shot voice clone with `data/dan_carlin_ref/clip_56_200s_15s.wav` as reference
- Style variation: Script layer only — sentence length, pacing, rhetorical questions, paragraph structure
  - Voice model generates exactly what the script says with consistent Carlin timbre
  - No voice-level prosody manipulation (9 experiments confirm it's not achievable with current OSS)

By this point Tracks B and C should have working skeletons. Phase 5 glues everything with the winning voice backend (S2-Pro or CosyVoice2 LoRA, decided by Phase 4.5).

**Build:**
- `src/podcast_ai/voice/synthesizer.py` — abstract interface
- `src/podcast_ai/voice/backends/{higgs,cosyvoice,...}.py` — swappable concrete backends
- `src/podcast_ai/voice/production.py` — handles `[PAUSE]`, `[EMPHASIS]`, `[MUSIC]` markers, chunking, crossfading, LUFS norm

**Gate G5 — definition of done check:**
Generate one full episode end-to-end. The episode is the integration test. All §1 success criteria must hold. Any failure triages to TTS / script / post-prod and only the failing track gets fixed.

### Phase 6 — Series production (steady state)

Per-episode cost: ~$2-3 Modal + ~$5-10 Claude API (script). At this point we are a content pipeline, not an R&D project.

---

## 6. Track B (Script generation) — start immediately, parallel

**Compute:** Local + Claude API. No GPU.

**Build:**
1. `src/podcast_ai/research/engine.py` — ingest Bronze Age Collapse sources, build structured knowledge base (timeline, figures, key events, citations)
2. `src/podcast_ai/script/outline.py` — series outline → episode outline → section list
3. `src/podcast_ai/script/section.py` — section generator with the context window from CLAUDE.md (series outline, episode outline, prev section's last 2 paragraphs, section research notes, style guide, production annotations)
4. `src/podcast_ai/script/agents.py` — researcher → writer → fact-checker → editor agents, sequential
5. `styles/dan_carlin.yaml` — style profile with few-shot examples extracted from training corpus

**Source materials for dev (Bronze Age Collapse, public domain or local):**
- Existing Carlin transcripts in `data/dan_carlin_training/` (style examples only — never reproduce verbatim)
- I will pull public-domain primary sources via WebFetch as needed: Homer's *Iliad* (relevant to date), Egyptian Medinet Habu inscriptions (translations), Hittite tablets (translations available on archive.org)
- Modern syntheses are mostly copyrighted — script generator works from primary sources + whatever I synthesize myself

**Test:** Generate one section (~600 words) on a known sub-topic. Manually verify: every claim cited, style matches, production markers present, no hallucinated facts.

**Definition of done:** One command produces a full ~9,000 word episode script with all claims source-tagged.

---

## 7. Track C (Audio production) — start immediately, parallel

**Compute:** Local CPU + ffmpeg/pydub/librosa.

**Build:**
1. `src/podcast_ai/audio/concat.py` — chunk concatenation with crossfading (lift logic from current Modal script)
2. `src/podcast_ai/audio/normalize.py` — LUFS normalization (target -16 LUFS for podcasts)
3. `src/podcast_ai/audio/markers.py` — chapter markers from script outline
4. `src/podcast_ai/audio/produce.py` — intro music fade-in, narration, optional bed music ducked under speech, outro
5. Test fixtures: synthetic sine waves + existing Fish S2 output as stand-in input

**Test:** Feed 60s of placeholder TTS output, get back a fully produced audio file with chapter markers in MP3 metadata. Open in a podcast player and verify chapters work.

**Definition of done:** Takes raw chunks + script outline → ships finished MP3 with metadata.

---

## 8. Failure modes, contingencies, and the hard wall

| Failure | Probability | Cost to detect | Response |
|---|---|---|---|
| All 3 models fail G1 short-passage probes | Low | Free (Kaggle) | Audit metrics + reference clip; bug is probably ours |
| Best model fails G2 60-min stress | Medium | ~$2 Modal | LoRA Phase 3 on best candidate |
| LoRA at G3 still doesn't fix it | Medium | ~$10 Modal | Hard scope decision (see below) |
| Modal credits run out before shipping | Low | $0 | Stop, reassess scope. **No commercial fallback** under free-models-only constraint. |
| Script gen produces hallucinated facts | Medium | Free | Stricter fact-checker agent + smaller section size |

**Escalation at G2/G3 failure** — two honest options:

- **Option A — Narrow target speaker.** Pivot from "full Carlin range" to "expressive audiobook narrator." Re-run Phase 1 with relaxed expectations. Realistic if 2026 OSS isn't there yet. **My default recommendation.**
- **Option B — Implement hybrid training.** Port Self-Forcing (arXiv:2506.08009) onto best base model. 1-2 weeks unbudgeted. Unproven for TTS. Higher reward, much higher risk. Don't do this without explicit user buy-in.

**Hard wall:** If we burn $20 of Modal credits across Phases 2 and 3 without a model passing G2 or G3, **stop and reassess scope.** No further iteration.

---

## 9. Time and cost budget

| Phase | Duration | Compute | Cost |
|---|---|---|---|
| Phase 0 (harness) | 1-2 days | Local | $0 ✓ DONE |
| Phase 1 (Kaggle probes) | 2-3 days | Kaggle GPU | $0 ✓ DONE |
| Phase 2 (Modal bake-off) | 2-3 days | Modal A10G | ~$3-5 ✓ DONE |
| Phase 3 (LoRA on CosyVoice2) | 3-5 days | Modal A10G | ~$5-10 ✓ DONE — voice PASS, style FAIL |
| Phase 4 (StyleTTS2, conditional) | completed | Kaggle T4 + Modal A100-80 | ~$16.32 — CLOSED, all gates failed |
| Phase 4.5 (S2-Pro GRPO tags) | 1-3 days | Local XPU + GCP spot | $0-20 (probe free, fine-tune if needed) |
| Phase 5 (integration) | 3-5 days | Modal or GCP | ~$3 |
| Track B (script) | parallel | Local + Claude API | ~$5-10 (dev) |
| Track C (audio prod) | parallel | Local | $0 |
| **Total before first dev episode** | **~2-3 weeks elapsed** | | **~$11-23** of $28 |
| Per-episode steady-state | — | Modal + Claude | ~$8-13 |

Modal credit safety margin: ~$5-17 left after first episode. Comfortable.

---

## 10. Open questions / decisions

- **Phase 0 + Track B + Track C kickoff approval** — all three are local/free, can start in parallel today
- **Scope of dev test corpus** — is one episode (~60 min) on Bronze Age Collapse enough for v1, or do we want a 2-3 episode mini-series before declaring victory?

---

## Appendix: What was abandoned and why

- **Fish S2 chunked generation** — confirmed dead end via 4 independent research findings (see `RESEARCH.md` synthesis section). Issue #597 closed unfixed; Fish's own marketing admits 90s drift wall on open weights; nobody in OSS community runs it >2 min. Keep `scripts/modal/longform.py` in git history for reference, do not iterate further.
- **Hybrid training paper (arXiv:2509.17021) waiting** — confirmed no public code. Don't wait. Self-Forcing port available as escape hatch only.
- **MiniMax-Speech as commercial benchmark** — dropped per free-models-only constraint.
- **Tactical chunking parameter sweeps** — proven to converge on the same exposure-bias floor regardless of configuration.
