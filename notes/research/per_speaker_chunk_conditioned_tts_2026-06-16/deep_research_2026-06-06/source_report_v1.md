# Training a Custom Per-Speaker, Chunk-Conditioned TTS Model — Architectures, Objectives, and Hardware Feasibility

**Date:** 2026-06-06 · **Version:** v1.
**Scope:** Whether to train our own per-speaker TTS for long-form (45–60 min) single-narrator podcast audio in Dan Carlin's voice and style; how such a model should be conditioned and trained; whether diffusion / flow matching / Drifting can be the backbone; from-scratch vs fine-tune at ~73 h of data; and whether a DGX Spark-class machine suffices.

## 0. Scope and method

### Research question

> For generating long-form (45–60 min) single-narrator podcast audio that reproduces a specific speaker's voice AND prosodic style (concrete case: Dan Carlin, ~73 h clean audio with transcripts), is training a custom per-speaker, chunk-conditioned TTS model the right approach, and how should it be built? Sub-questions: (1) soundness and prior art of chunk-conditioned training (input = current chunk's text, optionally + previous chunk's text; conditioning = previous chunk's audio; output = current chunk's audio); (2) which model families implement this conditioning natively, with exact training objectives; (3) whether diffusion, flow matching, or one-step generators (specifically Drifting, arXiv 2602.04770) can serve as the training backbone; (4) why SFT/LoRA collapses prosodic variance and which objectives preserve expressiveness; (5) from-scratch vs fine-tuning at ~73 h; (6) hardware feasibility on a DGX Spark vs cloud A100. Constraint: free/open-weights models only (CC-BY-NC acceptable for evaluation, not production).

### How claims were verified

Central claims went through an adversarial verification pipeline: three independent votes per claim (each vote re-fetches the source and counter-searches for contradicting evidence) with a three-way verdict — *confirmed* / *unvalidated* (source genuinely says it, but quality or independence is insufficient) / *refuted*. Refuted primary-source claims received one appeal re-examination. Tallies are written a✓/b?/c✗ (confirm/unvalidated/refute). This run: 6 search angles, 20 sources fetched, 72 claims extracted, 30 verified → **15 confirmed, 13 unvalidated, 2 refuted; 5 appeals, all 5 overturned the initial verdict**.

Every claim in this report carries an evidence class:

- **[V a✓/b?/c✗]** — verified through the three-vote pipeline; the tally is shown.
- **[L]** — unvalidated lead: the source genuinely makes the claim, but independence, replication, or peer review fell short. Follow-up material, not load-bearing.
- **[E]** — extracted directly from the primary source by us (single targeted fetch, quoted verbatim where possible, *not* adversarially verified).
- **[P]** — project-local empirical result from our own experiments in this repository (*/home/ff235/dev/podcast_ai/*, documented in *docs/HANDOVER.md* and *docs/RESEARCH.md*).

Search angles: chunk-conditioned prior art · flow-matching/diffusion TTS · exposure-bias fixes · anti-collapse objectives · per-speaker data scaling · DGX Spark feasibility. Caps: maxFetch 20, 30 verified claims × 3 votes, 5 Opus appeals. Supplementary targeted extraction (~18 fetches) covered what the fan-out missed: the Drifting-for-audio ecosystem, DGX Spark specs and benchmarks, VibeVoice, Higgs v2, E2 TTS, MaskGCT, Fish S2, CosyVoice 3, StyleTTS2 community fine-tuning threads, and SFT-vs-alignment literature. All 30 paper titles in §15 were fetched from the arXiv/Semantic Scholar APIs, not reproduced from memory.

## 1. Executive summary

1. **The proposed chunk-conditioned setup is sound and has direct prior art, but the naive version re-creates a failure we already measured.** Conditioning the current chunk's synthesis on the previous chunk's audio is exactly how an ICASSP audiobook system produces context-dependent prosody **[V 3✓/0?/0✗]**, how the VALL-E family does zero-shot continuation **[V 3✓/0?/0✗]**, and how Higgs Audio and ElevenLabs production systems stitch long audio **[E/P]**. The catch: if the model is *trained* with ground-truth previous chunks but *run* on its own outputs, the train/inference mismatch (exposure bias) compounds across chunks — the documented cause of long-form degradation in LM-based TTS **[V 3✓/0?/0✗]** and the precise mechanism behind our own chained-ICL drift at 30+ min **[P]**.
2. **The fix exists and is cheap to adopt: hybrid teacher-forcing/free-running training.** A published objective $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{TF}} + \sum_n w_n \mathcal{L}_{\text{FR}}^{(n)}$ trains the model partly on its *own* generated prefixes with a prompt-protection trick, reporting WER 6.23→4.21 and speaker-sim 0.74→0.78 on CosyVoice2 with larger gains on longer audio (objective form confirmed **[V 3✓/0?/0✗]**; at-scale efficacy is single-preprint **[L]**). Transplanted to chunk granularity, this is the single most important design element for the proposed model (§6).
3. **Style collapse is an objective problem, not a data or capacity problem — and now we have external quantified proof.** Optimizing TTS with GRPO on a transcription-accuracy reward produces the *best* intelligibility (CER 2.20%) and the *worst* human preference (ELO 753.7) with measurably reduced pitch variability **[V 3✓/0?/0✗]**; naively adding a speaker-similarity reward destabilizes training (CER → 42.63%) **[V 3✓/0?/0✗]**. Endpoint-only preference optimization is too sparse for gradually varying prosody **[V 2✓/1?/0✗]**. What restored expressiveness in that system was *iterative human preference* (~200 pairs/round, ELO 1190) **[L]** — small enough for us to replicate per-speaker (§7).
4. **Flow matching is a confirmed, well-matched backbone for the audio decoder** — the F5-TTS objective is verbatim the OT-CFM regression we already train in autocast **[V 3✓/0?/0✗]**, and the infilling formulation (generate masked audio given surrounding audio + text) *is* chunk-conditioning, natively (§5.2, §8.1). One-step variants exist (OZSpeech: NFE=1, RTF 0.05 at 145M params **[V 2✓/0?/1✗]**), though one-step speed is a streaming concern, not ours.
5. **Drifting has reached speech, but not TTS.** Zero TTS applications exist as of 2026-06. DriftSE (Interspeech 2026 submission) does one-step speech *enhancement* with a conditional drifting generator, computing the drift frame-wise in a frozen WavLM/HuBERT feature space — which converts the $n_+=1$ single-ground-truth degeneracy we know from autocast into an $n_+\approx$ hundreds-of-frames population **[E]**. That trick transfers. A per-speaker Drifting-TTS would be novel research, not an engineering path (§8.3).
6. **Do not train from scratch at 73 h; fine-tune.** The clearest negative datapoint: OZSpeech's authors retrained F5-TTS on 500 h and it collapsed (WER>0.95, excluded from their own tables) **[L — from the paper's own reporting]**; 73 h is well below that. Meanwhile transfer learning matches from-scratch quality with as little as 30 min for *timbre* — but that study never measured prosodic range **[L]**, and our 16 experiments show timbre transfers cheaply while style does not **[P]**. The leverage is in the objective and conditioning, not in data volume (§9).
7. **VibeVoice changes the landscape for this exact use case.** A 1.5B Qwen2.5-based open model (MIT) generates **up to 90 minutes in a single pass** using 7.5 Hz continuous acoustic/semantic tokens with a next-token-diffusion head **[E]** — it removes the chunking problem rather than solving it. Microsoft pulled the TTS code in Sept 2025; community forks preserve 1.5B and 7B weights and maintain LoRA fine-tuning (16 GB / 48 GB VRAM respectively) **[E]**. Per-speaker LoRA on our 73 h is the highest-expected-value experiment in this report (§9.3, §11).
8. **SFT after RL is documented to destroy alignment in LLMs generally** (safety-alignment forgetting literature) **[E]**, Fish's docs warn against fine-tuning after RL **[P]**, and our experiment #2 showed SFT erasing tag-following **[P]**. If a base's expressiveness comes from RL post-training (Fish S2-Pro, CosyVoice 3's reward-model stage), per-speaker SFT must be expected to erode it; plan to re-apply a preference stage after any SFT (§7.4, §9).
9. **A DGX Spark is sufficient for every training path in this report, but never necessary, and it is the slow option.** Verified: 128 GB unified LPDDR5x at 273 GB/s, 1 PFLOP *sparse FP4* (≈125 TFLOPS dense BF16 by the standard ladder — derived, not official), \$3,999 launch → \$4,699 street (Feb 2026) **[E]**. No public training-throughput benchmark exists; from specs and one community GEMM measurement (~11–12 TFLOPS), sustained training throughput is ~5–8× below one A100. Every fine-tune in §10 costs **hours on an A100 and well under \$100 of the \$300 GCP credit**; the Spark's genuine niches are 70–128 GB-resident jobs (7B-class full SFT/LoRA with headroom) and unlimited local iteration (§10).
10. **Recommended sequence (§11):** G0 — listen to the already-generated S2-Pro tag probe (zero cost). Path A — VibeVoice-1.5B/7B zero-shot eval, then per-speaker LoRA on 73 h. Path B — chunk-conditioned fine-tune of CosyVoice2 with the hybrid TF/FR objective plus a small iterative-DPO expressiveness stage (the full custom-training answer to the research question, on infrastructure we already have). Path C (research) — from-scratch per-speaker FM-DiT only if A and B both fail their gates. Path D (publishable research) — Drifting-TTS with frame-population positives in WavLM space.

## 2. What our own experiments already establish [P]

Sixteen style experiments plus two analytical studies (2026-03→04, *docs/HANDOVER.md* §4–5) fix the boundary conditions any new design must respect.

| # | What we tried | Result |
|---|---|---|
| 1–9 | Fish S2 1.7B: full SFT (v3/v4 data), frozen vs unfrozen code predictor, temperature, long chunks, text-prefix tags, multi-ref switching, sampling sweeps | Best voice_sim 0.915; style flat in all variants; tags spoken aloud; long training chunks taught 20 wpm pathology |
| 10–14 | CosyVoice2-0.5B: zero-shot, LoRA v1/v2, instruct mode, CFG sweep | LoRA v2 = production model (voice_sim 0.906, human PASS); style flat; CFG moves speaker-sim, not prosody |
| 15–16 | StyleTTS2: zero-shot probe, full fine-tune (12,899 chunks, A100-80) | 45% duration spread — measurable variation, *inaudible* as style; human FAIL |
| 17 | emotion2vec + HDBSCAN/GMM on 1,944 chunks | **0 clusters, 100% noise**; best GMM K=2 silhouette 0.17 |
| 18 | Cross-chunk frame-energy analysis | 3.4 dB std vs >13 dB needed for discrete style conditioning per [27] |

**Constraints for any new model.**

1. **C1 — Timbre is solved.** WavLM cosine 0.906–0.915 zero-shot/LoRA across three architectures. A new model must not regress this, and nothing about the research question requires improving it.
2. **C2 — Carlin's prosody is a continuous manifold.** There are no discrete style modes to classify, tag, or condition on (experiment 17). Designs assuming categorical emotion labels (GST-style token banks, CSP-FT) are mis-specified for this speaker.
3. **C3 — Style variation lives within and across chunks but averages out at chunk scale** (experiment 18). Conditioning that only sees a chunk-mean statistic will reproduce a chunk-mean prosody.
4. **C4 — Inference-time chaining drifts.** Fish chained ICL at ~20-word chunks degraded by minute 30 **[P]**; the mechanism is now externally confirmed as exposure bias (§6) **[V]**.
5. **C5 — SFT/LoRA objectives collapsed style 16 of 16 times** at 0.25–73 h scales, three architectures. More of the same objective on more data is not a plan.

## 3. The proposed setup, formalized

### 3.1 Notation and the factorization

An episode is a sequence of chunks: texts $y_{1:T}$ and waveforms (or acoustic latents) $a_{1:T}$, with $T \approx 180{-}270$ for a 45–60 min episode at our 10–20 s chunk lengths. The exact joint factorizes autoregressively at chunk level:

$$
p(a_{1:T} \mid y_{1:T}) \;=\; \prod_{t=1}^{T} p\bigl(a_t \,\big|\, a_{<t},\, y_{1:T}\bigr).
$$

The proposed model is the first-order Markov truncation with a bilateral text window and a fixed speaker anchor $r$ (a reference clip):

$$
p_\theta\bigl(a_t \,\big|\, y_t,\, y_{t-1},\, a_{t-1},\, r\bigr),
$$

generated at inference as $\hat a_t \sim p_\theta(\cdot \mid y_t, y_{t-1}, \hat a_{t-1}, r)$ with $\hat a_0 := r$. Conditioning on $a_{t-1}$ supplies the *prosodic state* — pitch register, energy envelope, speaking rate, spectral tilt at the chunk boundary — which is precisely the information whose loss makes independently generated chunks sound stitched. This is structurally identical to latent rollout in our forecasting work: chunk-chaining is an EPD rollout where the processor consumes its own previous output, and the failure modes map one-to-one (§3.3).

### 3.2 Three places this setup already exists

The formulation is not exotic; it is independently load-bearing in three literatures.

1. **AR continuation.** VALL-E casts TTS as conditional language modelling over neural-codec tokens with an acoustic prompt; generation *is* continuation of the prompt's token stream **[V 3✓/0?/0✗]** [9]. Every chained-inference scheme (ours included) exploits this.
2. **Infilling.** Voicebox/E2/F5 train "predict the masked span of audio given the unmasked surroundings and the full text" **[V 3✓/0?/0✗]** [11,12,13]. Set the mask to "everything after the prompt" and infilling *is* chunk-conditioned generation: the previous chunk is the unmasked context. No architectural change is needed — only the right masking distribution at training time.
3. **Context-aware prosody.** The ICASSP audiobook system of Mitsui et al. conditions prosody prediction on an *acoustic context encoder* over the preceding utterance's audio plus a bilateral *textual context encoder*, "which enables the model to predict context-dependent prosody" **[V 3✓/0?/0✗]** [8]; Audiobook-CC extends paragraph-level contextual consistency for multicast audiobooks **[L]** [16], and Interspeech 2025 work adds context-aware memory for long-context synthesis [17]. This is the user-proposed architecture, published.

### 3.3 Chunk-level exposure bias, stated precisely

Training pairs $(y_t, y_{t-1}, a_{t-1}^{\text{gt}}) \mapsto a_t^{\text{gt}}$ teach the conditional under the *data* distribution of contexts. At inference the context is $\hat a_{t-1} \sim q_\theta$, the model's own output distribution. Let $\varepsilon$ bound the one-step conditional error (in, say, $W_2$ on a prosody-feature embedding) when the context is on-distribution, and let $L$ be the sensitivity of the learned conditional to perturbations of the audio context. Then the context-marginal error after $t$ chunks obeys the familiar rollout bound

$$
W_2\bigl(q_t,\, p_t\bigr) \;\lesssim\; \varepsilon \sum_{k=0}^{t-1} L^{k} \;=\;
\begin{cases}
\varepsilon\, t, & L = 1,\\[2pt]
\varepsilon\, \dfrac{L^{t}-1}{L-1}, & L \neq 1,
\end{cases}
$$

exponential when the conditional *amplifies* context perturbations ($L>1$), bounded by $\varepsilon/(1-L)$ when it *contracts* ($L<1$). The design goal is therefore twofold: reduce $\varepsilon$ under self-generated contexts (hybrid training, §6), and make the map contractive by construction — keep the fixed speaker anchor $r$ in every chunk's conditioning so the conditional is always pulled back toward the speaker manifold rather than toward whatever the last output drifted to. The anchor is the chunk-level analogue of the "prompt protection" trick in [4] and of ElevenLabs keeping the voice ID in every stitched request **[P]**. (This analysis is ours; the bound is the standard imitation-learning/rollout argument.)

Two empirically documented manifestations: LM-based TTS degrades on long generations via exposure bias **[V 3✓/0?/0✗]** [4]; and "speaker drift" — gradual within-utterance identity shift — is real enough that ICASSP 2026 work builds an automatic detector for it (the "especially in diffusion models" attribution there over-reaches; the phenomenon occurs with fixed speaker embeddings too) **[L]** [18]. Exposure bias is not exclusive to AR token models: ReflexFlow documents it for flow matching as well **[E]** [19].

## 4. Prior art for chunk/context-conditioned long-form TTS

### 4.1 Verified and extracted systems

**Mitsui et al., ICASSP 2023** [8] — multi-speaker Japanese audiobook TTS; acoustic context encoder over preceding audio + bilateral text context → context-dependent prosody **[V 3✓/0?/0✗]**. Closest published instantiation of the proposed scheme. Two caveats: it conditions a *prosody predictor* (FastSpeech-style acoustic model) rather than doing full waveform continuation, and no 45–60 min multi-chunk stability evaluation was part of the verified evidence; the claimed superiority over single-context baselines is **[L]** (full result tables were not retrievable).

**VALL-E family** [9] — "we train a neural codec language model … and regard TTS as a conditional language modeling task," cloning from a 3 s acoustic prompt **[V 3✓/0?/0✗]**. Continuation conditioning is native. The often-repeated claim that the prompt's *emotion* carries through is **[L]** and actively contradicted by follow-ups: VALL-E R reports VALL-E cannot independently control prosody beyond the prompt and degrades most with emotional speakers [20]; EMO-Codec shows codec resynthesis itself degrades emotion [21]. For us: AR continuation preserves *local* continuity, not expressive range.

**ElevenLabs request stitching [P]** (from our 2026-04 research, *docs/RESEARCH.md*): server-side `previous_text`/`next_text` plus up to 3 `previous_request_ids` — cached server-side state conditioning the next request, plus human-in-the-loop regeneration in Studio. The production-grade answer to exposure bias is conditioning *plus selective regeneration*, not a model-level guarantee.

**Higgs Audio v2 [E/P]** — Llama-3.2-3B backbone with a 2.2B audio DualFFN, 25 fps tokenizer, trained on 10M h ("AudioVerse"); EmergentTTS-Eval *Emotions* win rate 75.7% vs gpt-4o-mini-tts; Seed-TTS-eval WER 2.44 / SIM 67.70 **[E]**. Ships auto-conditioned chunking for long-form in its generation examples **[P, 2026-04]**. License caution: v2 weights are marked "License: other" on the model card, and v3 has moved to an explicit research/non-commercial license with paid production licensing **[E]** — treat Higgs as evaluation-only under our constraint until the v2 LICENSE file is read closely.

**VibeVoice [E]** — the outlier that reframes the question. "Next-token diffusion framework" over *continuous* acoustic+semantic tokens at "an ultra-low frame rate of 7.5 Hz"; Qwen2.5-1.5B backbone; **"90 minutes in a single pass"** for the TTS model; up to 4 speakers; MIT license. A 45-min episode is only ~20k audio tokens at 7.5 Hz — long-form becomes an ordinary context-length problem, with the LM attending to the *entire episode history* instead of one previous chunk. Microsoft removed the TTS code on 2025-09-05 over misuse concerns; the weights (1.5B and 7B) were preserved and fine-tuning is maintained by community forks (LoRA: ≥16 GB VRAM for 1.5B, ≥48 GB for 7B; a Streaming-0.5B variant was added 2025-12) **[E]**. Maturity and support risk is real; capability fit is exceptional.

### 4.2 Takeaways

1. Previous-audio conditioning is standard practice at every scale from prosody predictors to production APIs. The research question's premise is validated.
2. Nobody in the open literature demonstrates a *verified* 45–60 min stability benchmark for any architecture — the workflow found none **[open question]**. Long-form claims are vendor claims (VibeVoice's 90 min included) until we measure them with our own G2-style gates.
3. The two viable strategies are **conditioning across chunks done properly** (train-time self-conditioning, §6) or **abolishing chunks** (ultra-low frame rate + long context, VibeVoice). We should run one of each (§11).

## 5. Model families and their training objectives

### 5.1 AR codec LMs (VALL-E, Fish DualAR, Higgs, CosyVoice LM stage)

Audio is tokenized by a residual-VQ codec into $c_{1:L}$ ($Q$ codebooks at 25–86 Hz). The LM objective is cross-entropy next-token prediction conditioned on text and acoustic prompt:

$$
\mathcal{L}_{\text{AR}}(\theta) \;=\; -\sum_{l=1}^{L} \log p_\theta\bigl(c_l \,\big|\, c_{<l},\, y,\, c^{\text{prompt}}\bigr),
$$

with architecture-specific factorizations over codebooks (VALL-E: AR over the first quantizer + NAR over the rest [9]; Fish: dual-AR with a sub-talker head over fine codebooks **[P]**). Conditioning on previous audio is native (it is just prompt tokens). Weaknesses for our case: exposure bias on long generations **[V]** [4]; sampling-temperature sensitivity; prosody ceiling tied to discrete codec fidelity [21].

### 5.2 Flow-matching / diffusion infilling (Voicebox, E2, F5, OZSpeech)

The confirmed F5-TTS objective **[V 3✓/0?/0✗]** [13] is conditional flow matching with the optimal-transport path:

$$
\mathcal{L}_{\text{CFM}}(\theta) \;=\; \mathbb{E}_{t,\, q(x_1),\, p(x_0)} \bigl\lVert\, v_t\bigl((1-t)\,x_0 + t\,x_1\bigr) \;-\; (x_1 - x_0) \,\bigr\rVert^2,
$$

where $x_1$ is the target mel/latent, $x_0 \sim \mathcal{N}(0, I)$, and $v_t$ is the learned vector field — the standard OT-path conditional flow matching of Lipman et al. [3], i.e. exactly the regression we train in autocast, with audio-specific conditioning. Training task: **speech infilling** — predict the masked region of $x_1$ given the unmasked remainder and the full text (Voicebox [11]; E2 simplifies the text side to "a character sequence with filler tokens," no duration model, no phonemizer, no alignment search **[E]** [12]; F5 adds ConvNeXt text preprocessing and sway sampling [13]). E2 reports parity-or-better vs Voicebox and NaturalSpeech 3 with this embarrassingly simple recipe **[E]**.

Key facts for us: (i) the infilling mask *is* the chunk-conditioning mechanism — train with masks that expose a preceding-audio window and you have trained the proposed model; (ii) as published, F5 has **no** long-form or chunk-conditioned inference and no fine-tuning recipe — duration comes from a character-count ratio; the repo later added a fine-tuning UI and a naive split-and-stitch utility, which is not trained chunk conditioning **[V 0✓/0?/3✗ → appeal-confirmed]** [13]; (iii) F5's pretrained weights are CC-BY-NC (evaluation only for us); (iv) exposure bias re-enters whenever chunks are chained at inference, even for FM models [19].

### 5.3 Masked-token models (SoundStorm, MaskGCT)

MaskGCT **[E]** [14]: two stages — text → semantic tokens (from a speech SSL model), then semantic → acoustic tokens — each trained mask-and-predict ("learns to predict masked semantic or acoustic tokens based on given conditions and prompts"), decoded by iterative parallel unmasking, "eliminat[ing] the need for explicit alignment information … as well as phone-level duration prediction"; 100k h training. Prompt audio conditions both stages, so previous-chunk conditioning is native here too. Long-form behaviour over many chained chunks: undocumented. Weights exist in Amphion; license terms need checking before production use.

### 5.4 Hybrids (CosyVoice 2/3, VibeVoice)

CosyVoice splits the problem: an AR text→speech-token LM (CE objective) followed by a **chunk-aware flow-matching** decoder producing mel given tokens + speaker embedding **[E]** [15] — i.e., the family already contains a per-chunk FM decoder designed for streaming continuity. CosyVoice 3 scales to 1M h / 0.5→1.5B and adds a *differentiable reward model* post-training stage applicable "not only to CosyVoice 3 but also to other LLM-based speech synthesis models" **[E]** [15] — directly relevant to §7. Our entire Phase-3 LoRA infrastructure runs on CosyVoice2 **[P]**.

VibeVoice's "next-token diffusion": the LM emits a hidden state per 7.5 Hz frame; a small diffusion head generates the continuous acoustic latent conditioned on that state **[E]** [22]. Distributional decoding at frame level (a diffusion head, not an L2 regression head) is precisely the anti-mean-collapse property we want in a decoder (§7.5).

### 5.5 Family comparison

| Family | Exemplar (size) | Prev-audio conditioning | Long-form evidence | Expressiveness evidence | Weights / license | Fine-tune path |
|---|---|---|---|---|---|---|
| AR codec LM | VALL-E-class; Fish S2-Pro (4.4B); Higgs v2 (3.6B+2.2B) | Native (prompt continuation) | Drifts via exposure bias [V]; Higgs ships chunking [E/P] | Higgs Emotions 75.7% win [E]; tags via RL (Fish) [P] | Fish: open + fine-tune code [E]; Higgs v2 "other", v3 non-commercial [E] | SFT/LoRA mature; RL-alignment fragile (§7.4) |
| FM/diffusion infilling | F5-TTS (336M); Voicebox; E2 | Native (infilling mask) | None as published [V appeal]; stitch utilities only | High naturalness; zero-shot prosody mirrors prompt [E] | F5 code MIT, weights CC-BY-NC [P] | Repo fine-tune UI; community per-speaker tunes common [E] |
| Masked-token | MaskGCT (~1B two-stage) | Native (prompt + mask) | Undocumented | SOTA-claimed zero-shot sim/quality [E] | Amphion release; license to check | Possible; less community tooling |
| Hybrid LM→FM | CosyVoice2 (0.5B) / 3 (0.5–1.5B) | Prompt at LM; chunk-aware FM decoder [E] | Our G2 PASS at 998 s [P] | Flat per-speaker style in our tests [P]; CV3 adds reward post-training [E] | CV2 Apache-2.0 [P]; CV3 to verify | **Proven by us (LoRA v2)** [P] |
| LM + continuous diffusion head | VibeVoice 1.5B / 7B | Whole-episode context at 7.5 Hz | "90 minutes in a single pass" (vendor claim) [E] | Diffusion head decoder; podcast-targeted [E] | MIT; weights via community forks [E] | Community LoRA: 16 GB (1.5B) / 48 GB (7B) [E] |

## 6. Exposure bias and the training-time fix

### 6.1 The confirmed mechanism

"In training, TTS models use ground-truth tokens as prefixes to predict the next token, while in inference these tokens are not available" — the train/inference mismatch documented as the dominant long-form degradation mechanism in LM-based TTS **[V 3✓/0?/0✗]** [4], with a measured token-accuracy gap that widens with sequence length, and the standard ML lineage running back to scheduled sampling (Bengio et al., NeurIPS 2015) [23]. This is constraint C4 given a mechanism: our 20-word chained ICL *was* free-running inference from a model trained purely teacher-forced.

### 6.2 The hybrid objective

The proposed mitigation **[V 3✓/0?/0✗ on the objective form]** [4]:

$$
\mathcal{L}_{\text{total}} \;=\; \mathcal{L}_{\text{TF}} \;+\; \sum_{n=1}^{N} w_n\, \mathcal{L}_{\text{FR}}^{(n)},
\qquad
\mathcal{L}_{\text{FR}}^{(n)} \;=\; -\textstyle\sum_t \log p_\theta\bigl(y_t \,\big|\, y^{\text{gt}}_{i<T_1},\, y^{\text{pred}}_{T_1\le i<t},\, X\bigr),
$$

free-running passes condition on the model's *own* sampled prefix beyond a protected ground-truth prompt of length $T_1$ ("prompt protection" — later iterations randomly re-inject ground-truth starting tokens for stability). Reported efficacy on CosyVoice2 — WER 6.23→4.21, speaker-sim 0.74→0.78, gains growing with length — is single-preprint, unreplicated **[L]** [4]. Self-Forcing applies the same KV-cache rollout-training pattern to autoregressive video diffusion, *with code* [24] **[P, 2026-04]**; ReflexFlow extends exposure-bias treatment to flow matching [19].

### 6.3 Algorithm A — chunk-conditioned fine-tuning with scheduled self-context (our transplant)

**Inputs.** Adjacent-chunk pairs $\{(y_{t-1}, y_t, a_{t-1}, a_t)\}$ from the 73 h corpus (adjacency bookkeeping from episode segmentation); speaker anchor $r$; base model $p_\theta$; self-context probability schedule $\pi: \text{epoch} \mapsto [0, 0.5]$.

1. **Stage 1 (teacher-forced).** Fine-tune $p_\theta(a_t \mid y_t, y_{t-1}, a_{t-1}, r)$ with ground-truth $a_{t-1}$ for $E_1$ epochs — the plain conditional.
2. **Cache rollouts.** Periodically generate $\hat a_{t-1} \sim p_\theta(\cdot \mid y_{t-1}, y_{t-2}, a_{t-2}, r)$ for a sampled subset of contexts (one forward generation per pair; refresh each epoch as $\theta$ moves).
3. **Stage 2 (hybrid).** For each batch element, with probability $\pi(e)$ replace the ground-truth context $a_{t-1}$ with the cached self-generated $\hat a_{t-1}$ (and, for $n$-step variants, chain $n$ self-contexts); always retain $r$ in conditioning (prompt protection at chunk scale).
4. **Loss.** The base model's own objective (CE for LM stages, $\mathcal{L}_{\text{CFM}}$ for FM decoders) computed against ground-truth $a_t$ in both branches; total $= \mathcal{L}_{\text{TF}} + \sum_n w_n \mathcal{L}_{\text{FR}}^{(n)}$ with $w_n$ per [4].
5. **Gate.** Track a drift curve — WavLM similarity and prosody statistics (log-F0 IQR, energy std, rate) of $\hat a_t$ vs $t$ over a held-out synthetic 45-min episode — after each epoch; stop when the curve is flat to $T=200$ chunks.

Cost: the rollout generations add roughly forward-pass-only overhead, ~30–60% wall-clock on the fine-tune (§10.4).

## 7. Why SFT collapses style, and what preserves it

### 7.1 The collapse mechanisms, mathematically

Three distinct mechanisms produce the same observed flatness:

1. **Regression averaging.** Any deterministic predictor trained with $\mathbb{E}\lVert a - f(y)\rVert^2$ has optimum $f^*(y) = \mathbb{E}[a \mid y]$ — the *mean* prosody for that text. All variance not predictable from the conditioning is averaged away, by construction. This is the autocast heteroscedastic-NLL lesson in TTS clothing.
2. **Conditional sharpening under single-sample conditionals.** Likelihood objectives (CE, CFM) model the full conditional and do not inherently collapse — but our fine-tune corpus has exactly **one** realization $a_t$ per context $(y_t, a_{t-1})$: the empirical conditional is a Dirac. With capacity and epochs, the model contracts toward those Diracs; generalization smooths *across* texts, i.e., toward the **global speaker mean** — and a low-rank update (LoRA rank 32) can barely do anything else but shift global statistics. This is consistent with all 16 results **[P]** and with "When Fine-Tuning Fails" tying collapse-vs-generalization to data diversity and mixed training [27].
3. **Decoding-time sharpening.** Sampling at temperature $\tau$ rescales $p^{1/\tau}$; $\tau<1$ plus repetition penalties shrink prosodic spread regardless of training. (Our experiments 4 and 8 showed the converse: raising $\tau$ adds roughness, not style **[P]**.)

The external quantitative anchor: **GRPO on a CER reward** — reward what is measurable (intelligibility), collapse what is not — yields CER 2.20% with ELO 753.7 (worst of all systems compared) and reduced log-F0 spread **[V 3✓/0?/0✗]** [5]; the paper's title is the thesis: *No Verifiable Reward for Prosody*. Adding a speaker-similarity reward naively destabilized training outright (CER 42.63%, runaway lengths without EOS) **[V 3✓/0?/0✗]** [5] — implementation-specific (a companion multi-reward GRPO avoids it **[L]** [6]), but a warning that reward design here is genuinely hard. SFT-only baselines for single-codebook TTS LLMs show unstable prosody and speaker drift that RL stages then fix (MOS 3.68→4.25 ZH; SIM 0.684→0.758) **[V 0✓/1?/2✗ → appeal-confirmed, medium confidence]** [6].

### 7.2 What restores expressiveness — the evidence ranking

1. **Iterative human preference at small scale [L, strongest practical lead].** ~200 human-labeled preference pairs per round of iterative DPO restored prosodic variation to the *highest* human preference (ELO 1190.1 at round 2, CER 3.60%) in the same system whose CER-GRPO collapsed [5]. Caveats: Korean call-center domain, 50-sample eval, non-monotone across rounds (round 3 regressed). The actionable size — *hundreds*, not tens of thousands, of pairs — is replicable per-speaker by one person in days.
2. **Trajectory-dense (not endpoint-only) preference signals [V 2✓/1?/0✗ on the limitation].** "Attaching preference only at the endpoint yields sparse supervision for gradually varying cues" [7] — EASPO's motivation, confirmed as a limitation statement; its own superiority numbers were refuted **[refuted, §12]**. Apply preference at multiple diffusion steps / time points if we go this route.
3. **Multi-reward GRPO menus [L].** Intelligibility + speaker-sim + duration-consistency + decoding-stability (entropy) + prosody-alignment via an external LLM predicting pause structure [6] — a menu to mine, not established efficacy.
4. **Differentiable reward post-training [E].** CosyVoice 3's reward-model stage [15] — the open-stack implementation closest to Seed-TTS-style RL.
5. **GRPO on flow-matching backbones [L].** F5R-TTS reports WER −29.5% relative and SIM +4.6% relative over F5 with GRPO on an FM model [25] — unreplicated, but evidence the RL toolset extends beyond AR-token models.

### 7.3 Algorithm B — per-speaker expressiveness stage (iterative DPO, transplanted)

**Inputs.** Fine-tuned chunk-conditioned model from Algorithm A; ~30 held-out episode passages spanning calm/dramatic/reflective registers **[P: our p01–p03 triad generalized]**; annotator = the project owner.

1. **Sample.** For each passage and context, draw $K=4{-}6$ generations at mixed temperatures ($\tau \in \{0.8, 1.0, 1.2\}$), holding the speaker anchor fixed.
2. **Rank.** Blind pairwise comparisons on *expressive fidelity to Carlin* (not intelligibility — that is what collapsed [5]); ~200 pairs per round [5].
3. **Optimize.** One DPO epoch on the preference pairs (β per standard DPO; trajectory-dense variant if the backbone is diffusion/FM [7]).
4. **Gate and iterate.** Re-measure the §6.3 drift curve plus prosody-variance metrics vs real Carlin (log-F0 IQR ratio, energy std ratio, emotion2vec spread); stop after 2–3 rounds or on regression (rounds are non-monotone [5]).

### 7.4 Do not SFT away an RL alignment

General LLM literature: fine-tuning an RLHF-aligned model degrades its alignment even on benign data (safety-forgetting line: Lisa, NeurIPS 2024 [26]; alignment-tax and rehearsal mitigations; "RL fine-tuning heals OOD forgetting in SFT" [28]) **[E]**. Speech-specific: Fish's own docs warn against fine-tuning after RL **[P, 2026-04]**, and our experiment #6 — style tags on an SFT'd Fish model — destroyed the GRPO-trained tag response that the base model exhibits **[P]**. Consequence for §9: if we adopt an RL-aligned base for its expressiveness (S2-Pro tags, CosyVoice 3 post-trained), the per-speaker step should be **(a)** prompt/LoRA-light, **(b)** followed by re-applying a preference stage (Algorithm B), or **(c)** done on the pre-RL checkpoint with RL re-run after — never plain full SFT with the expectation that the alignment survives.

### 7.5 Distributional decoders and the σ trade-off

A genuinely generative decoder (CFM, diffusion head) keeps the *form* of a conditional distribution, but §7.1-mechanism-2 still applies through the data. DriftSE makes the trade-off explicit in the conditional-drifting setting: training with no noise prior ($\sigma=0$) "enforces a deterministic mapping with higher fidelity (PESQ 3.15), whereas injecting Gaussian noise smooths the acoustic distribution to improve reference-free perceptual quality" **[E]** [2]. For style, we sit on the σ>0 side: keep the noise source meaningful (do not let the conditioning fully determine the output), audit the decoder's conditional entropy on held-out contexts, and prefer architectures whose decoder is a sampler (VibeVoice's diffusion head; CosyVoice's FM decoder) over deterministic regression heads.

## 8. Diffusion, flow matching, and Drifting as the backbone

### 8.1 The EPD mapping

The autocast mental model transfers directly:

| autocast (forecasting) | TTS equivalent |
|---|---|
| Encoder (frozen AE) → latent | Neural codec / mel / σ-VAE tokenizer (frozen) |
| Processor (FM / diffusion / drifting) on latents | Acoustic generator: FM-DiT (F5/CosyVoice decoder), AR LM, diffusion head |
| Decoder (frozen AE) → ambient | Vocoder (Vocos/HiFi-GAN) or codec decoder |
| Rollout over time steps | Chunk chaining over an episode |
| Rollout drift / compounding error | Exposure-bias drift (§3.3, §6) |
| Heteroscedastic-NLL "mean vs distribution" lesson | Style collapse under regression objectives (§7.1) |
| *train_in_latent_space* + *freeze_encoder_decoder* | Voicebox/NS2/CosyVoice latent-space training with frozen codec |

Training a per-speaker FM decoder on Carlin mels with a frozen vocoder *is* processor-only training on cached latents — the workflow we already run daily, with audio-shaped data.

### 8.2 Flow matching and one-step generation

The CFM-OT objective is confirmed as the workhorse [13] (§5.2). On step count: OZSpeech reformulates OT-CFM with a **learned prior** in place of the Gaussian, reaching **NFE=1 at RTF 0.05 with 145M params** (vs F5's NFE=32, RTF 0.70 at 336M) **[V 2✓/0?/1✗]** [10]; consistency distillation (CoMoSpeech, ACM MM 2023) gets one-step but ranks below its multi-step teacher on MOS **[L]** [29]. The strategic point for us: **one-step inference solves a streaming/latency problem we do not have.** Podcast production is offline; NFE 16–32 at RTF≪1 on any modern GPU is free. One-step backbones (including Drifting) are therefore *research interest*, not production requirements.

### 8.3 Drifting: status, mapping, and an honest assessment

**Status.** No TTS application exists as of 2026-06-06 — the verification pass surfaced zero sources, and a dedicated search confirms the gap. What does exist **[E]**: the original ImageNet paper [1]; **DriftSE** — one-step speech *enhancement* via conditional drifting (submitted to Interspeech 2026) [2]; and a small theory ecosystem — Kernel-Gradient Drifting (kernel-induced displacement directions) [30], Sinkhorn-Drifting [31], Gradient-Flow Drifting (Wasserstein gradient flows of KDE-approximated divergences) [32].

**What DriftSE establishes [E]** [2]: conditional generator $\hat x = f_\theta(\varepsilon, y)$ (noisy spectrogram $y$), NCSN++V2 backbone minus time embedding; the drift field is computed **frame-wise in a frozen SSL feature space** (HuBERT/WavLM): positives = clean reference frames $\Phi(x)$, negatives = generated frames $\Phi(\hat x)$, multi-temperature kernel with fixed $\tau \in \{0.1, 0.5, 1.0\}$. One-step results beat 30-step SGMSE+ on PESQ (3.15 vs 2.90) and DNSMOS, trained on ~10.8k utterances on a single RTX A6000.

**Why this matters to us specifically.** Our autocast port hit the $n_+=1$ degeneracy: one ground truth per condition makes the positive side collapse to MSE and voids the equilibrium guarantee — and we measured the cohort-spread collapse on AD64. Chunk-conditioned TTS has *exactly* the same structure: one ground-truth $a_t$ per $(y_t, a_{t-1})$. DriftSE's frame-wise construction dissolves it: a 14 s chunk at WavLM's 50 Hz is **~700 positive frames** — a population, restoring real work to the kernel. The second transplantable choice is computing the drift in a *perceptual* frozen feature space (WavLM) rather than raw spectrogram space — the paper's own "we could not make it work without a feature encoder" lesson, pre-solved for speech.

**Open design questions (ours).** Frame-wise drift treats frames as an exchangeable population — adequate for enhancement (a local mapping), unproven for TTS where long-range prosodic *structure* is the target; candidate intermediate granularities are pooled multi-window statistics or patch-level summaries (the paper's per-layer patch means/stds). And our AD64 diagnostics (cohort spread, kernel ESS, cross-scale alignment) should be wired in from day one — DriftSE's fixed-τ choice plus the σ=0/σ>0 trade-off (§7.5) says the collapse risk is managed there, not absent.

**Verdict.** Drifting-TTS is a publishable research project with a real head start (our implementation + diagnostics + DriftSE's recipe), not the path to a production Carlin model this quarter. Budget it as Path D (§11).

## 9. From scratch vs fine-tune at 73 h

### 9.1 What the evidence says about data scale

- **Transfer matches scratch for naturalness/timbre at tiny data:** "fine-tuning a single-speaker TTS model on as little as 30 minutes of data can match training from scratch on 27+ hours" — but "comparable performance" is defined *only* on MOS and voice similarity; prosodic range was never measured **[L]** [33]. Read with our C1/C5: timbre transfers cheaply; style is the open dimension, and it did not yield to data volume in our 0.25–73 h sweeps **[P]**.
- **From-scratch fragility at sub-1000 h for modern FM models:** OZSpeech's authors retrained F5-TTS on their 500 h corpus and it collapsed (WER>0.95; they excluded it from comparison) **[L — the paper's own report]** [10]. OZSpeech itself succeeds at 500 h only with a smaller model (145M) plus a learned prior. 73 h is 7× below even that.
- **Community single-speaker fine-tunes (StyleTTS2 threads) [E]:** ~30 min datasets reach "very good" inference quality with "excellent vocal quality and prosody" (single speaker, A100-80); a 5 h 50 min Mass-Effect-character corpus fine-tuned well *with 30 emotion labels encoded as speaker IDs* — a practical trick for style conditioning when labels exist (they do not for Carlin, C2); reported fine-tune wall-times: 30 min data ≈ 1.5 days, 1 h ≈ 3.5–4 days on an A6000 (StyleTTS2's joint training is heavy); A6000s rent for ~\$0.20–0.30/h on community marketplaces [34, 35].
- **LoRA for TTS:** LoRP-TTS reports speaker-similarity gains up to 30 pp from LoRA even with single noisy recordings (r=16, α=16) [36] **[P, 2026-04 notes]**.

### 9.2 The from-scratch case, run honestly

A per-speaker model from scratch at 73 h is *compute-trivial* (§10.4d: an AR-codec LM at 300M is ~6 A100-hours per 100 epochs) but *data-precarious*: (i) the F5-at-500h collapse precedent [10]; (ii) a from-scratch model forfeits the 100k–1M h speech prior that makes zero-shot bases robust to unseen words, names, and phonetic contexts — with 0.66M words of transcript, rare-phone coverage will be thin; (iii) classical single-speaker systems (Tacotron/VITS-era) succeeded at 20–40 h *for naturalness*, but their expressiveness ceiling is exactly what we are trying to escape. From-scratch is defensible only for the **small specialist decoder** (a 100–300M FM-DiT infilling model on Carlin mels, with the text stack inherited or phonemized), and even there, initializing from E2/F5-class weights dominates: same architecture, same objective, free prior. **Recommendation: fine-tune; reserve from-scratch for Path C as a controlled experiment.**

### 9.3 Open-weight bases for per-speaker fine-tuning

| Base | Size | Weights / license | Long-form story | Fine-tune support | Risks |
|---|---|---|---|---|---|
| **VibeVoice-TTS** | 1.5B (90 min); 7B community-preserved (~45 min) | MIT; official TTS code removed 2025-09-05, community forks maintain [E] | Native single-pass (vendor claim) [E] | Community LoRA: ≥16 GB (1.5B), ≥48 GB (7B) [E] | Fork maturity; un-benchmarked long-form claim; 4-speaker format quirks |
| **CosyVoice2** | 0.5B | Apache-2.0 [P] | Our G2 PASS at 998 s chained [P] | **Proven in-house (LoRA v2 = production)** [P] | Style flat under SFT/LoRA (C5) — needs §6+§7 stages |
| **CosyVoice3** | 0.5B / 1.5B | To verify before use [E/P] | Chunk-aware FM decoder [E] | SFT recipes exist; DiffRO stage replicable [E] | License unclear; RL stage fragile under SFT (§7.4) |
| **F5-TTS** | 336M | Code MIT, weights CC-BY-NC [P] | None as published [V]; stitch utility only | Repo fine-tune UI; big community [E] | **Non-commercial weights — evaluation only**; 15–30 s per-pass ceiling |
| **Fish S2-Pro** | 4.4B (int8 local) | Open weights + fine-tune code released [E] | 90 s wall on open weights; GRPO mitigates drift [P] | SFT code exists | **SFT destroys GRPO alignment** ([P] + §7.4); prefer prompt-only |
| **Higgs Audio v2** | 3.6B + 2.2B DualFFN | "License: other"; v3 non-commercial [E] | Auto-conditioned chunking [E/P] | Training hooks in repo [E] | License gate for production |
| **StyleTTS2** | ~150M class | MIT | Sentence-level; external chunking | Done in-house; community-documented [34, 35] | Human FAIL on style for Carlin (exp 16) [P] |
| **MaskGCT** | ~1B (two-stage) | Amphion release; license to check [E] | Undocumented | Possible, less tooling | Two-stage complexity; unknown chaining behaviour |

### 9.4 Recommendation

Fine-tune. Two bases dominate the portfolio: **VibeVoice-1.5B/7B** (capability fit: native long-form, MIT, diffusion-head decoder) and **CosyVoice2-0.5B** (infrastructure fit: our proven LoRA stack, Apache, chunk-aware FM decoder) — Path A and Path B of §11. Keep F5-class models as evaluation baselines (license), and S2-Pro as the prompt-level expressiveness probe already in flight (G0).

## 10. Hardware: DGX Spark vs cloud A100

### 10.1 Verified platform facts

**DGX Spark (GB10 Grace Blackwell) — official [E, NVIDIA product page]:** 128 GB LPDDR5x *coherent unified* memory, 256-bit, **273 GB/s**; "up to 1 PFLOP FP4" (sparse); 20-core Arm (10× Cortex-X925 + 10× Cortex-A725); 4 TB NVMe; ConnectX-7 @ 200 Gbps (two units pairable); 240 W PSU / 140 W GB10 TDP; positioned for "fine-tuning models up to 70 billion parameters" and "inference with models up to 200 billion parameters." **Third-party [E, reviews/benchmarks]:** 6,144 CUDA cores / 192 tensor cores; ≈500 TFLOPS *dense* FP4; \$3,999 launch (2025-10) → \$4,699 street (2026-02); GPT-OSS-120B FP4 inference measured at 1,723 t/s prefill but **38.6 t/s decode** — the bandwidth wall in one number; ~2.5× software gains landed by 2026-01; one community GEMM benchmark reads ~11–12 TFLOPS (precision/config under-documented — treat as a floor) vs ~330 (4090) and ~1000 (H100).

**Derived (ours, flag: not official):** by the standard precision ladder, 1 PFLOP sparse FP4 → ~500 dense FP4 → ~250 FP8 → **~125 TFLOPS dense BF16 theoretical**. Training is memory-bandwidth-hungry; at 273 GB/s expect low MFU. We assume **12–25 TFLOPS sustained BF16** (central 15) for training estimates below, consistent with the community GEMM floor. **No public Spark training-throughput benchmark existed in any source we found — every Spark training number below is derived from specs, not measured.**

**Reference cloud part:** A100-40GB — 312 TFLOPS BF16 peak, 1,555 GB/s (5.7× Spark's bandwidth); assume 35% MFU → **~110 TFLOPS sustained**; GCP spot ≈ \$1.20/h **[P: our verified rate]**; our free credit: \$300 ≈ 250 A100-hours. For >40 GB jobs: A100-80 spot (regional pricing varies, roughly 1.5–2× the 40 GB rate — *unverified, check console*), or marketplace A6000-48GB at ~\$0.20–0.30/h **[E, community quote]**.

### 10.2 Memory arithmetic

Bytes per parameter for AdamW mixed-precision training ≈ 16 (bf16 weights 2 + grads 2 + fp32 master 4 + Adam m 4 + v 4); 8-bit optimizer ≈ 10; LoRA ≈ 2 (frozen base) + 16 on the adapter's ~1–2% + activations.

| Job | States | Fits Spark 128 GB? | Fits A100-40? |
|---|---|---|---|
| FM-DiT 330M full | ~5 GB + act. | Yes, trivially | Yes |
| CosyVoice2 0.5B full SFT | ~8 GB + act. | Yes | Yes (our Phase 3 ran on A10G-24) |
| VibeVoice-1.5B full SFT | ~24 GB + act. | Yes | Yes (checkpointing) |
| VibeVoice-7B LoRA | community floor 48 GB incl. act. [E] | Yes, with headroom | **No** → A100-80 / A6000-48 / L40S-48 |
| 7–8B full SFT | 112–128 GB (16 B/p) or ~70–80 GB (8-bit optim) | Borderline–yes (8-bit, small batch) | No → multi-GPU or 80 GB |

The 48–128 GB band is the Spark's genuine niche: single-box jobs too big for a 40/48 GB card, without renting an 80 GB part.

### 10.3 Compute model

Training FLOPs ≈ $6 N D$ ($N$ params, $D$ token/frame visits, forward+backward). Corpus: 73 h = 262,800 s → per-epoch token counts: mel @100 fps = 26.3M; CosyVoice2 tokens @25 Hz = 6.6M (+~0.9M text); VibeVoice @7.5 Hz = 2.0M (+0.9M text). Free-running/rollout passes add generation at ~$2ND$ forward-only.

### 10.4 Worked feasibility per path

| Path | $N$ | $D$ (visits) | FLOPs | Spark @15 TF | A100 @110 TF | A100 cost @\$1.20/h |
|---|---|---|---|---|---|---|
| (a) From-scratch FM-DiT, 300 epochs mel | 0.33B | 7.9e9 | 1.6e19 | **~12 days** | ~39 h | ~\$47 |
| (b) VibeVoice-7B LoRA, 8 epochs | 7B | 2.3e7 | 9.7e17 | ~18 h | ~2.4 h (80 GB part) | ~\$6–8¹ |
| (b′) VibeVoice-1.5B full SFT, 10 epochs | 1.5B | 2.9e7 | 2.6e17 | ~4.8 h | ~40 min | ~\$1 |
| (c) CosyVoice2-0.5B chunk-cond. SFT, 10 epochs | 0.5B | 7.5e7 | 2.3e17 | ~4.2 h | ~34 min | ~\$1 |
| (c+FR) hybrid stage overhead | — | — | +30–60% | +1.5–2.5 h | +15–20 min | ≪\$1 |
| (d) From-scratch AR codec LM, 100 epochs @50 Hz | 0.3B | 1.3e9 | 2.4e18 | ~1.8 days | ~6 h | ~\$7 |

¹ At an assumed A100-80 spot ≈ \$2.4/h (unverified).

Assumptions stated once: sustained throughputs from §10.1 (Spark's is *derived*, ±2× honest uncertainty); epoch counts are our engineering estimates (from-scratch 200–500 epochs brackets path (a) at 8–20 Spark-days / \$31–79 on A100); activation memory handled by gradient checkpointing at these scales. Inference for evaluation is comfortable on either platform (and S2-Pro int8 already runs on the local Arc **[P]**); the Spark's 38.6 t/s decode anecdote concerns 120B-class models, not 0.5–7B.

### 10.5 Verdict

**Sufficiency:** yes — a DGX Spark can run *every* path in this report, including 7B-LoRA (its best fit) and the from-scratch experiments (slowly). **Necessity:** no — the entire §11 program, run twice over, costs under \$200 of the \$300 GCP credit; nothing here needs >80 GB; and the Spark is ~5–8× slower per training hour than one A100. **Economics:** \$4,699 ≈ 3,900 spot-A100-hours — decades of this project's training demand. Buy it for what it actually is: an always-on 128 GB local box for unlimited iteration, big-LoRA experiments, evaluation farms, and privacy — not because the project requires it. If buying, note the street-price drift (\$3,999→\$4,699) and the Strix-Halo/M-series alternatives at lower price or higher bandwidth respectively for inference-only roles **[E]**.

## 11. Synthesis: ranked plan with decision gates

**G0 — already paid for.** Blind-listen to the 9 Phase-4.5A wavs (*/home/ff235/dev/podcast_ai/output/phase45a/*): does base S2-Pro's GRPO-aligned tag response produce audible Carlin-flavored style variation? Whatever the outcome, it calibrates how much expressiveness a *prompt-level* mechanism can buy before any training (§7.4 says: do not SFT this model).

**Path A — VibeVoice (highest expected value).** A1: zero-shot eval of 1.5B (and community 7B) on the Bronze-Age passages + a full 45-min script; measure voice_sim, our G2 drift gates, and prosody-variance stats vs real Carlin. A2: per-speaker LoRA on the 73 h corpus via the community fine-tuning stack (16 GB / 48 GB floors [E]) — \$5–20 cloud or hours on a Spark. A3: if style remains flat, Algorithm B (iterative DPO, ~200 pairs/round) on top. *Gates:* voice_sim ≥ 0.75; flat drift curve to 45 min; human A/B on style range vs the CosyVoice2 production model. *Why first:* it is the only open model whose design statement is our exact product (long-form podcast narration), MIT-licensed, with the anti-collapse decoder shape (§5.4) — and it abolishes the chunk-chaining problem instead of managing it.

**Path B — the chunk-conditioned custom model (the research question's design, done right).** Base: CosyVoice2-0.5B (proven infra). B1: build adjacent-pair dataset from the Phase-3 corpus (adjacency bookkeeping; bilateral text). B2: Algorithm A — teacher-forced stage then hybrid TF/FR with scheduled self-context and the speaker anchor always in conditioning. B3: Algorithm B expressiveness stage. B4: 45-min G2 stress test. Cost: ~\$5–15 total on A100 (§10.4c). *This is the full, literature-backed version of the user-proposed setup* — same conditioning, plus the two ingredients (train-time self-conditioning [4]; preference-based style restoration [5]) that the naive version lacks and that our C4/C5 constraints demand.

**Path C — from-scratch specialist (only if A and B fail gates).** 150–330M FM-DiT infilling model on Carlin mels (E2-style character+filler text), warm-started from F5/E2-class weights (cold-start carries the 500-h collapse precedent [10]; if run cold, it is a controlled experiment at \$31–79 A100, 8–20 days Spark). Honest expected value: lower than B — same objective family, less prior.

**Path D — Drifting-TTS (research track, publishable).** Conditional drifting generator for chunk-conditioned mel/latents with DriftSE's two transplants — frame-population positives and drift in frozen WavLM space — plus our autocast diagnostics (cohort spread, kernel ESS, cross-scale alignment) from step zero. Novelty claim is real (zero prior TTS applications as of 2026-06). Run small (AD16-scale analogue: single-speaker, 10 h subset) before any scale-up.

**Style policy across all paths:** script-layer prosody remains the primary style driver (the Phase-5 decision stands **[P]**); model-level work targets *delivering* script-indicated dynamics without collapse. Sampling at τ ≈ 1.0, no CER-style auto-rewards without a paired preference signal [5], conditional-entropy audits on the decoder (§7.5).

**Compute mapping:** all of A–B on GCP credits (≈\$25–50 total); C/D opportunistic (Spark if purchased, else spot). Modal's remaining \$13.68 covers evaluation inference farms. Local Arc covers S2-Pro probes and metric pipelines **[P]**.

## 12. Refuted claims (excluded from all reasoning above)

1. "The GRPO framework 'consistently enhances prosodic stability, speaker similarity, and overall speech naturalness' across varying data sizes and model scales" — 0✓/0?/3✗ (arXiv:2511.21270's broad self-claim; its narrow failure-mode characterization survived appeal separately).
2. "EASPO achieves emotion similarity 99.15 and prosody similarity 3.89, outperforming prior best (98.59 / 3.78), demonstrating stepwise preference optimization measurably improves expressive range" — 0✓/0?/3✗ (arXiv:2509.25416's headline numbers; only its endpoint-DPO-limitation statement is confirmed, §7.2).

## 13. Caveats and open questions

1. **Peer-review status is mixed.** Load-bearing confirmed findings rest on ICASSP/ACL-published work ([5], [7], [8], [10]); the exposure-bias objective paper [4], F5R [25], and multi-reward GRPO [6] are unreplicated preprints — their *proposals and objective forms* are used here, never their efficacy numbers as established fact.
2. **The GRPO collapse/destabilization numbers are one system, one (Korean call-center) dataset** [5]; the companion preprint [6] avoids the instability with multi-reward design. "Speaker-sim rewards destabilize GRPO" is *can happen*, not *must*.
3. **No verified 45–60 min stability benchmark exists for any architecture** — including VibeVoice's 90-min claim, which is a vendor statement we must test under our own G2 gates.
4. **Spark training numbers are derived, not measured** — no public training benchmark surfaced; our 12–25 TFLOPS sustained band carries honest ±2× uncertainty. A100-80 spot pricing and marketplace A6000 rates are unverified/community quotes respectively.
5. **DriftSE is a submission (Interspeech 2026), single-extracted [E]** — its numbers and the frame-population reading of its positive-set construction should be re-verified against the camera-ready before Path D scales.
6. **Fast-moving area:** most sources are 2025-09→2026-05; "first/no-prior-work" claims (F5R's GRPO-on-NAR novelty [L]) decay quickly. VibeVoice's community-fork licensing posture (MIT weights, removed official code) is stable today but worth re-checking at execution time.
7. **Open:** per-speaker prosody-variance data-scaling (nobody measures expressiveness vs hours); whether frame-population drift preserves long-range prosodic structure (Path D's core question); whether VibeVoice's 7.5 Hz tokenizer preserves Carlin's micro-prosody (breaths, sub-second intensity ramps) — the first thing A1 will reveal.

## 14. Run statistics and provenance

- Deep-research run (2026-06-06): 6 angles · 20 sources fetched · 72 claims extracted · 30 adversarially verified (×3 votes) → **15 confirmed / 13 unvalidated / 2 refuted** · 5 Opus appeals, 5 verdicts overturned · 122 agent invocations · ~1.39M subagent tokens · 733 tool calls · ~14 min wall. Supplementary in-session pass: ~18 targeted fetches (Drifting ecosystem, DGX Spark, VibeVoice, Higgs, E2, MaskGCT, Fish S2, CosyVoice 3, StyleTTS2 threads, alignment-forgetting) + batched title verification of all 30 references via the Semantic Scholar API. Total spend within the pre-approved cap.
- Raw run output: */tmp/claude-1000/-home-ff235-dev-podcast-ai/a0335c31-a4c4-4e39-b5a4-7d3db5f19100/tasks/w7vvhdend.output* (ephemeral); this document is the durable artifact.
- This report: */home/ff235/dev/podcast_ai/notes/research/per_speaker_chunk_conditioned_tts_2026-06-06.md* (+ *.pdf* alongside).
- Project evidence cited as [P]: */home/ff235/dev/podcast_ai/docs/HANDOVER.md*, */home/ff235/dev/podcast_ai/docs/RESEARCH.md*, */home/ff235/dev/podcast_ai/docs/ARCHIVE.md*; autocast drifting implementation and AD64 analysis: */home/ff235/dev/turing/autocast-private/notes/research/drifting_explained.md*.

## 15. References

Academic papers (titles fetched from arXiv/Semantic Scholar, 2026-06-06):

1. Deng, Li, Li, Du, He — *Generative Modeling via Drifting* — arXiv:2602.04770 (2026). [https://arxiv.org/abs/2602.04770](https://arxiv.org/abs/2602.04770)
2. Xu, Caviedes-Nozal, Kleijn, Yan, Olsson, Kongsgaard — *Speech Enhancement Based on Drifting Models* — arXiv:2604.24199 (2026, submitted to Interspeech). [https://arxiv.org/abs/2604.24199](https://arxiv.org/abs/2604.24199)
3. Lipman, Chen, Ben-Hamu, Nickel, Le — *Flow Matching for Generative Modeling* — ICLR 2023 — arXiv:2210.02747. [https://arxiv.org/abs/2210.02747](https://arxiv.org/abs/2210.02747)
4. *Bridging the gap between training and inference in LM-based TTS models* — arXiv:2509.17021 (2025, preprint). [https://arxiv.org/abs/2509.17021](https://arxiv.org/abs/2509.17021)
5. *No Verifiable Reward for Prosody: Toward Preference-Guided Prosody Learning in TTS* — ICASSP 2026 — arXiv:2509.18531. [https://arxiv.org/abs/2509.18531](https://arxiv.org/abs/2509.18531)
6. *Multi-Reward GRPO for Stable and Prosodic Single-Codebook TTS LLMs at Scale* — arXiv:2511.21270 (2025, preprint). [https://arxiv.org/abs/2511.21270](https://arxiv.org/abs/2511.21270)
7. *Emotion-Aligned Generation in Diffusion Text to Speech Models via Preference-Guided Optimization* (EASPO) — ICASSP 2026 — arXiv:2509.25416. [https://arxiv.org/abs/2509.25416](https://arxiv.org/abs/2509.25416)
8. Mitsui et al. — *Improving Speech Prosody of Audiobook Text-To-Speech Synthesis with Acoustic and Textual Contexts* — ICASSP 2023 — arXiv:2211.02336, IEEE Xplore 10096247. [https://arxiv.org/abs/2211.02336](https://arxiv.org/abs/2211.02336)
9. Wang et al. — *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* (VALL-E) — arXiv:2301.02111; IEEE TASLP. [https://arxiv.org/abs/2301.02111](https://arxiv.org/abs/2301.02111)
10. *OZSpeech: One-step Zero-shot Speech Synthesis with Learned-Prior-Conditioned Flow Matching* — ACL 2025 — arXiv:2505.12800, DOI 10.18653/v1/2025.acl-long.1043. [https://arxiv.org/abs/2505.12800](https://arxiv.org/abs/2505.12800)
11. Le et al. — *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale* — NeurIPS 2023 — arXiv:2306.15687. [https://arxiv.org/abs/2306.15687](https://arxiv.org/abs/2306.15687)
12. Eskimez et al. — *E2 TTS: Embarrassingly Easy Fully Non-Autoregressive Zero-Shot TTS* — IEEE SLT 2024 — arXiv:2406.18009. [https://arxiv.org/abs/2406.18009](https://arxiv.org/abs/2406.18009)
13. Chen et al. — *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* — arXiv:2410.06885 (ACL 2025 version exists). [https://arxiv.org/abs/2410.06885](https://arxiv.org/abs/2410.06885)
14. Wang et al. — *MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer* — ICLR — arXiv:2409.00750. [https://arxiv.org/abs/2409.00750](https://arxiv.org/abs/2409.00750)
15. Du, Gao, Wang et al. — *CosyVoice 3: Towards In-the-wild Speech Generation via Scaling-up and Post-training* — arXiv:2505.17589 (2025). [https://arxiv.org/abs/2505.17589](https://arxiv.org/abs/2505.17589)
16. *Audiobook-CC: Controllable Long-context Speech Generation for Multicast Audiobook* — arXiv:2509.17516 (2025, preprint). [https://arxiv.org/abs/2509.17516](https://arxiv.org/abs/2509.17516)
17. *Long-Context Speech Synthesis with Context-Aware Memory* — Interspeech 2025 — arXiv:2508.14713. [https://arxiv.org/abs/2508.14713](https://arxiv.org/abs/2508.14713)
18. *A Novel Automatic Framework for Speaker Drift Detection in Synthesized Speech* — ICASSP 2026 — arXiv:2604.06327. [https://arxiv.org/abs/2604.06327](https://arxiv.org/abs/2604.06327)
19. *ReflexFlow: Rethinking Learning Objective for Exposure Bias Alleviation in Flow Matching* — arXiv:2512.04904 (2025, preprint). [https://arxiv.org/abs/2512.04904](https://arxiv.org/abs/2512.04904)
20. *VALL-E R: Robust and Efficient Zero-Shot Text-to-Speech Synthesis via Monotonic Alignment* — arXiv:2406.07855 (2024). [https://arxiv.org/abs/2406.07855](https://arxiv.org/abs/2406.07855)
21. *EMO-Codec: An In-Depth Look at Emotion Preservation Capacity of Legacy and Neural Codec Models with Subjective and Objective Evaluations* — APSIPA ASC 2024 — arXiv:2407.15458. [https://arxiv.org/abs/2407.15458](https://arxiv.org/abs/2407.15458)
22. Microsoft — *VibeVoice* repository and model cards (next-token diffusion, 7.5 Hz tokenizers, 90-min single pass; MIT). [https://github.com/microsoft/VibeVoice](https://github.com/microsoft/VibeVoice); community fork + fine-tuning: [https://github.com/vibevoice-community/VibeVoice](https://github.com/vibevoice-community/VibeVoice)
23. Bengio, Vinyals, Jaitly, Shazeer — *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks* — NeurIPS 2015 — arXiv:1506.03099. [https://arxiv.org/abs/1506.03099](https://arxiv.org/abs/1506.03099)
24. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* — arXiv:2506.08009 (2025). [https://arxiv.org/abs/2506.08009](https://arxiv.org/abs/2506.08009)
25. *F5R-TTS: Improving Flow-Matching based Text-to-Speech with Group Relative Policy Optimization* — arXiv:2504.02407 (2025, preprint). [https://arxiv.org/abs/2504.02407](https://arxiv.org/abs/2504.02407)
26. Huang et al. — *Lisa: Lazy Safety Alignment for Large Language Models against Harmful Fine-tuning Attack* — NeurIPS 2024. [https://proceedings.neurips.cc/paper_files/paper/2024/file/bcfdaf04b54a69f47623c973c864ee8d-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2024/file/bcfdaf04b54a69f47623c973c864ee8d-Paper-Conference.pdf)
27. *When Fine-Tuning Fails and when it Generalises: Role of Data Diversity and Mixed Training in LLM-based TTS* — arXiv:2603.10904 (2026). [https://arxiv.org/abs/2603.10904](https://arxiv.org/abs/2603.10904)
28. *RL Fine-Tuning Heals OOD Forgetting in SFT* — arXiv:2509.12235 (2025, preprint). [https://arxiv.org/abs/2509.12235](https://arxiv.org/abs/2509.12235)
29. Ye et al. — *CoMoSpeech: One-Step Speech and Singing Voice Synthesis via Consistency Model* — ACM MM 2023 — DOI 10.1145/3581783.3612061. [https://dl.acm.org/doi/10.1145/3581783.3612061](https://dl.acm.org/doi/10.1145/3581783.3612061)
30. Esteban-Casadevall et al. — *Kernel-Gradient Drifting Models* — arXiv:2605.10727 (2026). [https://arxiv.org/abs/2605.10727](https://arxiv.org/abs/2605.10727)
31. *Sinkhorn-Drifting Generative Models* — arXiv:2603.12366 (2026). [https://arxiv.org/abs/2603.12366](https://arxiv.org/abs/2603.12366)
32. *Gradient Flow Drifting: Generative Modeling via Wasserstein Gradient Flows of KDE-Approximated Divergences* — arXiv:2603.10592 (2026). [https://arxiv.org/abs/2603.10592](https://arxiv.org/abs/2603.10592)
33. *Adapting TTS models For New Speakers using Transfer Learning* — arXiv:2110.05798 (2021, preprint). [https://arxiv.org/abs/2110.05798](https://arxiv.org/abs/2110.05798)
34. StyleTTS2 discussion #81 — single-speaker fine-tuning community results. [https://github.com/yl4579/StyleTTS2/discussions/81](https://github.com/yl4579/StyleTTS2/discussions/81)
35. StyleTTS2 discussion #128 — fine-tuning data/time/GPU reports. [https://github.com/yl4579/StyleTTS2/discussions/128](https://github.com/yl4579/StyleTTS2/discussions/128)
36. *LoRP-TTS: Low-Rank Personalized Text-To-Speech* — arXiv:2502.07562 (2025, preprint). [https://arxiv.org/abs/2502.07562](https://arxiv.org/abs/2502.07562)

Vendor / hardware documentation and reviews:

37. NVIDIA — DGX Spark product page (official specs). [https://www.nvidia.com/en-us/products/workstations/dgx-spark/](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
38. IntuitionLabs — *NVIDIA DGX Spark review* (measured inference, pricing history, comparisons). [https://intuitionlabs.ai/articles/nvidia-dgx-spark-review](https://intuitionlabs.ai/articles/nvidia-dgx-spark-review)
39. The Kaitchup — *DGX Spark: use it for fine-tuning* (positioning; no measured training numbers). [https://kaitchup.substack.com/p/dgx-spark-use-it-for-fine-tuning](https://kaitchup.substack.com/p/dgx-spark-use-it-for-fine-tuning)
40. Spark-DGX-Benchmark (community GEMM/bandwidth/inference suite). [https://github.com/rossingram/Spark-DGX-Benchmark](https://github.com/rossingram/Spark-DGX-Benchmark)
41. Higgs Audio v2 model card (architecture, AudioVerse, benchmarks, license field). [https://huggingface.co/bosonai/higgs-audio-v2-generation-3B-base](https://huggingface.co/bosonai/higgs-audio-v2-generation-3B-base)
42. Fish Audio S2 Technical Report — arXiv:2603.08823 (weights, fine-tune code, SGLang engine released). [https://arxiv.org/abs/2603.08823](https://arxiv.org/abs/2603.08823)
