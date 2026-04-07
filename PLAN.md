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

### Phase 3 — LoRA fine-tuning (Track A, conditional, 3-5 days, ~$5-10)

**Compute:** Modal A10G for training. Kaggle GPU as backup if Modal credits run low and the recipe fits in 9 hrs.

**Curate dataset locally first** (no GPU):
- From the 12 hr Carlin corpus (`data/dan_carlin_training/`), select 3-5 hrs deliberately oversampled for prosodic variance — whispers, shouts, dramatic pauses, calm-to-intense transitions
- Hold out 2 hrs for evaluation (must include passages model has never seen)
- Sanity-check 5 random samples manually before training (per `feedback_verify_data.md`)

**Train:**
- LoRA r=16, α=16 (LoRP-TTS empirical finding)
- One run, vanilla recipe from the model author. **No invented training tricks.**
- ~$5-10 on Modal
- Save adapter weights to volume

**Gate G3:** Re-run Phase 0 harness on fine-tuned model.
- Pass all gates → Phase 4
- Still marginal → §7 escalation. **Do not train a second LoRA without changing something concrete about the data or recipe.**

### Phase 4 — Production pipeline integration (3-5 days, ~$3)

By this point Tracks B and C should have working skeletons. Phase 4 glues everything with the winning TTS model.

**Build:**
- `src/podcast_ai/voice/synthesizer.py` — abstract interface
- `src/podcast_ai/voice/backends/{higgs,cosyvoice,...}.py` — swappable concrete backends
- `src/podcast_ai/voice/production.py` — handles `[PAUSE]`, `[EMPHASIS]`, `[MUSIC]` markers, chunking, crossfading, LUFS norm

**Gate G4 — definition of done check:**
Generate one full episode end-to-end. The episode is the integration test. All §1 success criteria must hold. Any failure triages to TTS / script / post-prod and only the failing track gets fixed.

### Phase 5 — Series production (steady state)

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
| Phase 0 (harness) | 1-2 days | Local | $0 |
| Phase 1 (Kaggle probes) | 2-3 days | Kaggle GPU | $0 |
| Phase 2 (Modal bake-off) | 2-3 days | Modal A10G | ~$3-5 |
| Phase 3 (LoRA, conditional) | 3-5 days | Modal A10G | ~$5-10 |
| Phase 4 (integration) | 3-5 days | Modal | ~$3 |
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
