% Training a Custom Per-Speaker, Chunk-Conditioned Text-to-Speech Model: Architectures, Objectives, and Hardware Feasibility
% Farhan Feroz
% June 2026

<!-- report-figures: ptts_ -->

This report asks whether we should train our own text-to-speech (TTS) model —
a model that turns written text into spoken audio — to narrate long-form
podcast episodes (45 to 60 minutes) in one specific person's voice *and*
speaking style. The concrete case is a single narrator with roughly 73 hours of
clean recordings paired with transcripts. The candidate design is what we call
**chunk-conditioned** synthesis: the script is cut into short pieces ("chunks"),
and each chunk's audio is generated from its own text, the neighbouring text,
and *the audio of the previous chunk*, so that delivery carries across the seam
between pieces. We work under one hard constraint: only freely available,
open-weight models may be used in production (a model released under a
non-commercial research licence is acceptable for evaluation, not for shipping).

The short answer is: **the design is sound and has direct published precedent,
but the naive version recreates a failure we have already measured, and two
specific ingredients fix it.** The first is *training the model on its own
outputs* (not only on ground-truth audio), which removes the slow drift that
otherwise accumulates across a long episode. The second is *a preference-based
training stage* that restores expressive range, because the ordinary
fine-tuning objective provably flattens it. Separately, one open model
(VibeVoice) generates up to 90 minutes in a single pass and so sidesteps the
chunking problem rather than solving it, which makes it the highest-value thing
to try first. No specialised local hardware is required: the whole programme
fits in a few hundred dollars of cloud compute.

The report is self-contained: every term, symbol, and result is defined where
it is first used, and the evidence behind each load-bearing claim is tagged
(the tag system is defined in Section 1). Eighteen prior internal experiments and
analyses, plus roughly thirty externally verified findings, sit behind the
recommendations.

## Summary of findings

1. **The chunk-conditioned setup is sound and has direct prior art, but the
   naive version re-creates a failure we already measured.** Conditioning a
   chunk's synthesis on the previous chunk's audio is how a published audiobook
   system produces context-dependent delivery [V 3/0/0], how the VALL-E
   family does zero-shot continuation [V 3/0/0], and how production systems
   stitch long audio [E/P]. The catch: if the model is *trained* on
   ground-truth previous chunks but *run* on its own outputs, the mismatch
   compounds across chunks — the documented cause of long-form degradation in
   language-model TTS [V 3/0/0] and the mechanism behind our own drift past
   30 minutes [P].

2. **The fix exists and is cheap: hybrid teacher-forced / free-running
   training.** A published objective trains the model partly on its *own*
   generated history, with a protected reference, and reports clear gains that
   grow with audio length (the objective is confirmed [V 3/0/0]; its
   at-scale efficacy rests on a single preprint [L]). Transplanted to chunk
   granularity, this is the single most important design element (Section 6).

3. **Style collapse is an objective problem, not a data or capacity problem —
   and there is now external quantified proof.** Training a TTS model to
   maximise a transcription-accuracy reward yields the *best* intelligibility
   and the *worst* human preference, with a measurably narrower pitch range
   [V 3/0/0]; naively adding a voice-similarity reward destabilises training
   outright [V 3/0/0]. What restored expressiveness was *iterative human
   preference* at small scale (a couple of hundred comparisons per round) [L] —
   small enough to replicate per speaker (Section 7).

4. **Flow matching is a confirmed, well-matched backbone** for the audio
   decoder, and its "fill in the masked audio given the surrounding audio and
   text" training task *is* chunk-conditioning, with no architectural change
   (Sections 5 and 8). One-step variants exist but solve a real-time-streaming
   problem we do not have.

5. **Drifting (a recent one-step generator) has reached speech, but not TTS.**
   No TTS application existed as of June 2026. A speech-*enhancement* system
   computes its training signal frame-by-frame in a fixed perceptual feature
   space, which converts the single-target degeneracy we know from our
   forecasting work into a population of hundreds of frames [E]. That trick
   transfers; a per-speaker drifting-TTS would be novel research, not an
   engineering path (Section 8).

6. **Do not train from scratch at 73 hours; fine-tune.** The clearest negative
   datapoint: a modern flow-matching TTS retrained from scratch on 500 hours
   collapsed and was excluded from its own authors' tables [L]; 73 hours is far
   below that. Timbre transfers cheaply; expressive range does not transfer with
   more data — it is an objective problem (Section 9).

7. **One open model reframes the problem.** VibeVoice (1.5-billion-parameter,
   permissively licensed) generates up to 90 minutes in a single pass using an
   ultra-low-rate token stream, removing the chunking problem instead of solving
   it [E]. Per-speaker low-rank fine-tuning on our 73 hours is the
   highest-expected-value experiment here (Sections 9 and 11).

8. **Fine-tuning can erase an alignment the base model was given.** General
   evidence shows fine-tuning a preference-aligned model degrades that alignment
   even on benign data [E]; one of our own probes destroyed a base model's
   tag-following behaviour the same way [P]. If a base's expressiveness comes
   from a reinforcement-learning stage, plan to re-apply a preference stage
   after any fine-tuning (Sections 7 and 9).

9. **A DGX Spark desktop is sufficient for every path here, but never
   necessary, and it is the slow option.** Each fine-tune costs hours on one
   cloud A100 and well under \$100 of free credit; the Spark is roughly five to
   eight times slower per training hour (Section 10).

10. **Recommended sequence (Section 11):** listen to the already-generated
    prompt-tag probe (zero cost); then evaluate VibeVoice and add a per-speaker
    low-rank fine-tune; in parallel, build the chunk-conditioned fine-tune done
    *properly* (with ingredients 2 and 3); keep from-scratch and drifting-TTS as
    research tracks only if the first two fail their gates.

## 1. Scope, method, and how to read the evidence tags

**The question, stated precisely.** For generating long-form (45 to 60 minute)
single-narrator podcast audio that reproduces a specific speaker's voice *and*
prosodic style — *prosody* being the melody and rhythm of speech: pitch,
loudness, pace, and emphasis — is training a custom per-speaker,
chunk-conditioned TTS model the right approach, and how should it be built? The
sub-questions: (i) is chunk-conditioned training sound, and does prior art
exist; (ii) which model families implement this conditioning, with what exact
training objectives; (iii) can diffusion, flow matching, or the new one-step
"drifting" generators serve as the backbone; (iv) why does ordinary fine-tuning
flatten expressive variation, and which objectives preserve it; (v) from scratch
or fine-tune at 73 hours; (vi) does a DGX Spark desktop suffice versus a cloud
A100.

**How claims were verified.** Central claims were put through an adversarial
checking pipeline: three independent votes per claim, each re-reading the source
and searching for contradicting evidence, producing a three-way verdict —
*confirmed*, *unproven* (the source genuinely says it, but its quality or
independence is too weak to rely on), or *refuted*. A refuted primary-source
claim earned one *appeal* — a fourth, deeper re-examination. This run examined 6
search angles, fetched 20 sources, extracted 72 candidate claims, and verified 30
of them; the final tally was 15 confirmed, 13 unproven, 2 refuted, after 5
appeals each reversed the claim's first verdict. About 18 further targeted reads
filled gaps the fan-out missed.

**The evidence tag on every load-bearing claim** records how strongly it is
supported:

- **[V a/b/c]** — verified through the three-vote pipeline; the three numbers
  count *confirmed / unproven / refuted* votes, in that order. For example,
  [V 3/0/0] means all three independent checks confirmed the claim and none
  refuted it.
- **[L]** — a *lead*: the source genuinely makes the claim, but independence,
  replication, or peer review is insufficient. Useful for follow-up, not
  load-bearing on its own.
- **[E]** — *extracted* by us directly from a primary source in a single
  targeted read (quoted where possible), not adversarially verified.
- **[P]** — a *project-local* empirical result from our own prior experiments,
  recorded in our internal research-and-development log.

Two tags may be combined ([E/P] means both extracted from a source and
corroborated by our own work), and a verified tally may carry an annotation:
"then appeal-confirmed" means an initial refutation was itself overturned on
appeal, and "on the limitation" means only a paper's stated limitation is
verified here, not its headline result.

**Notation.** A short list, each symbol also defined where it first appears.

| Symbol | Meaning |
|---|---|
| $y_t,\; a_t$ | the text and the audio of chunk number $t$ |
| $r$ | the speaker anchor: a fixed reference clip of the target voice |
| $\hat a_t$ | the model's *generated* audio for chunk $t$ (a hat marks a model output) |
| $p_\theta$ | the model's probability distribution, with trainable weights $\theta$ |
| $T$ | the number of chunks in an episode (here roughly 150 to 350) |
| $\mathbb{E}[\cdot]$ | an average (expected value) |
| $\lVert\cdot\rVert$ | vector length (Euclidean norm) |

**Recurring terms,** defined once here: *timbre* is voice identity (what makes a
voice recognisable, independent of what is said); *teacher forcing* is training a
sequence model on the true previous values; *free running* is letting it consume
its own previous outputs; *fine-tuning* is continuing to train a pre-trained
model on new data; *low-rank fine-tuning* (often called LoRA) updates only a
small, cheap set of added weights while freezing the base. *Supervised
fine-tuning* (SFT) is ordinary fine-tuning on example pairs. To align a model
with human taste, *reinforcement learning from human feedback* trains it against
a reward that stands in for that taste: *group relative policy optimization*
(GRPO) is one such method, comparing groups of sampled outputs against the
reward, and *direct preference optimization* (DPO) skips the separate reward
model and turns pairwise human preferences directly into a training loss (derived
in Appendix C). Measurement terms:
*speaker similarity* is the cosine similarity between speaker-identity vectors
that a self-supervised speech model (WavLM) extracts from two clips — 1.0 is
identical; *mean opinion score* (MOS) is an average human naturalness rating,
1 to 5; *word* and *character error rate* (WER, CER) measure how often an
automatic transcriber mishears the synthetic speech — lower is more
intelligible; *ELO* is a rating computed from many pairwise human preference
comparisons — higher is more preferred.

## 2. What our prior experiments already establish

Sixteen style experiments and two analytical studies (carried out over the two
months before this report) fix the boundary conditions any new design must
respect. The label in brackets is the evidence tag; all of these are [P].

| # | What we tried | Result |
|---|---|---|
| 1–9 | A 1.7-billion-parameter codec language model: full fine-tunes, frozen vs unfrozen sub-decoder, temperature and chunk-length sweeps, text-prefix style tags, multi-reference switching | Best speaker similarity 0.915; delivery flat in every variant; tags were spoken aloud; long training chunks taught a pathological slow pace |
| 10–14 | CosyVoice2 (0.5-billion-parameter): zero-shot, two low-rank fine-tunes, instruct mode, guidance-strength sweep | A low-rank fine-tune became our production model (speaker similarity 0.906, human pass); delivery still flat; guidance moved identity, not prosody |
| 15–16 | StyleTTS2: zero-shot, then a full fine-tune on roughly 13,000 chunks | Measured a 45% spread in syllable durations — real variation, but inaudible as style; human fail |
| 17 | Unsupervised clustering of learned emotion vectors over 1,944 chunks | Zero clusters, 100% labelled noise; the best two-cluster fit was barely above chance |
| 18 | Cross-chunk loudness-envelope analysis | A 3.4-decibel spread — far too small for loudness to serve as a discrete style signal across chunks |

These yield five constraints, referenced later as Constraint 1 through 5.

1. **Constraint 1 — timbre is solved.** Speaker similarity reaches 0.906 to
   0.915 across three different architectures, zero-shot or lightly fine-tuned.
   A new model must not regress this, and nothing in the question requires
   improving it.
2. **Constraint 2 — this speaker's prosody is a continuous range, not a set of
   modes.** Experiment 17 found no discrete style categories to label or
   condition on. Designs that assume a fixed menu of emotions are mis-specified
   for this speaker.
3. **Constraint 3 — style variation lives within and across chunks but averages
   out at chunk scale** (experiment 18). Conditioning that sees only a
   chunk-average statistic will reproduce a chunk-average, flat prosody.
4. **Constraint 4 — chaining chunks at inference drifts.** Our chained
   generation at roughly 20-word (about eight-second) chunks degraded by minute
   30 [P]; Section 6
   gives the now-externally-confirmed mechanism.
5. **Constraint 5 — ordinary fine-tuning flattened style in all sixteen
   attempts**, at data scales from 15 minutes to 73 hours and across three
   architectures. More of the same objective on more data is not a plan.

## 3. The proposed setup, formalized

**The exact target and the approximation.** An episode is a sequence of chunks:
texts $y_{1:T}$ and audio $a_{1:T}$, with $T$ roughly 150 to 350 for a 45-to-60
minute episode at 10-to-20-second chunks (at a typical narration rate near 150
words per minute, a 10-to-20-second chunk is roughly 25 to 50 words). The exact
joint probability of the
audio given the text factors one chunk at a time:

$$
p(a_{1:T} \mid y_{1:T}) \;=\; \prod_{t=1}^{T} p\bigl(a_t \mid a_{<t},\, y_{1:T}\bigr),
$$

where $a_{<t}$ means all audio before chunk $t$. The proposed model keeps only
the *previous* chunk's audio (a first-order approximation), a window of
neighbouring text, and a fixed speaker anchor $r$ — a short reference clip of the
target voice:

$$
p_\theta\bigl(a_t \mid y_t,\, y_{t-1},\, a_{t-1},\, r\bigr).
$$

At inference it runs forward, each chunk conditioned on the *generated* previous
chunk, written $\hat a_{t-1}$, starting from the anchor ($\hat a_0 := r$).
Conditioning on $a_{t-1}$ supplies the *prosodic state* at the seam — pitch
register, loudness envelope, speaking rate — which is exactly the information
whose loss makes independently generated chunks sound stitched together.
Figure 1 shows the design and the one feature that turns it dangerous: at
inference the model consumes its own output.

![**The proposed chunk-conditioned generator.** Each chunk's audio is generated from the current and previous text, the previous chunk's audio, and a fixed speaker anchor. The red dashed path is the inference-time loop: the model's own output becomes the next chunk's audio context, so any error it makes is fed back in. Keeping the anchor in every chunk's conditioning is the stabilising term derived in Section 3 and Appendix A.](figures/ptts_architecture.png)

**This setup already exists in three literatures**, so the premise is not
exotic.

1. *Autoregressive continuation.* The VALL-E family casts TTS as predicting
   audio tokens one after another given a short voice prompt; generation simply
   *continues* the prompt [V 3/0/0] [@wang2023valle]. Every chained scheme,
   ours included, uses this.
2. *Infilling.* The Voicebox / E2 / F5 family trains "predict the masked stretch
   of audio given the unmasked surroundings and the full text" [V 3/0/0]
   [@le2023voicebox; @eskimez2024e2; @chen2024f5]. Set the mask to "everything
   after the prompt" and infilling *is* chunk-conditioned generation — no
   architectural change, only the right masking pattern at training time.
3. *Context-aware prosody.* A published audiobook system conditions its prosody
   prediction on an *acoustic context encoder* over the preceding utterance's
   audio plus a two-sided text-context encoder, which "enables the model to
   predict context-dependent prosody" [V 3/0/0] [@mitsui2023audiobook];
   follow-on work adds paragraph-level consistency [@audiobookcc2025] and a
   context memory for long synthesis [@longcontext2025memory]. This is the
   proposed architecture, already published.

**Why the naive version drifts, stated precisely.** Training pairs feed the
model the *true* previous chunk; inference feeds it the model's *own* previous
chunk, drawn from a slightly different distribution. Let $\varepsilon$ measure
the model's one-step error when its audio context is on-distribution, and let
$\kappa$ measure how strongly the model *amplifies* a perturbation of that audio
context (its sensitivity, or context gain). Then the accumulated error after $t$
chunks, measured as a distance $W_2$ between the distribution $p_t$ of the
*ideal* prosody-state at chunk $t$ and the distribution $q_t$ the model actually
*generates* (the Wasserstein-2 distance — the minimum average movement needed to
turn one distribution into the other), obeys the standard chained-error bound

$$
W_2\bigl(q_t,\, p_t\bigr) \;\lesssim\; \varepsilon \sum_{k=0}^{t-1} \kappa^{k} \;=\;
\begin{cases}
\varepsilon\, t, & \kappa = 1,\\[4pt]
\varepsilon\, \dfrac{\kappa^{t}-1}{\kappa-1}, & \kappa \neq 1,
\end{cases}
$$

derived from scratch in Appendix A. The behaviour splits cleanly by the gain
$\kappa$, plotted in Figure 2: if the model amplifies context errors ($\kappa>1$)
the drift grows geometrically; if it neither amplifies nor damps ($\kappa=1$) it
grows linearly; if it *contracts* ($\kappa<1$) the drift saturates at a ceiling
$\varepsilon/(1-\kappa)$ and never runs away. The design goal follows directly:
make the map contractive by *keeping the fixed anchor $r$ in every chunk's
conditioning*, so each step is pulled back toward the speaker rather than toward
whatever the last output drifted to, and *reduce $\varepsilon$ under
self-generated contexts* by training on them (Section 6).

![**Chained generation and the stabilising anchor.** The accumulated prosody-state error against chunk index, from the closed-form bound of Appendix A, for the three regimes of the context gain $\kappa$ (illustrative values). With a fixed speaker anchor in every chunk's conditioning the map contracts ($\kappa<1$, green) and the drift saturates at $\varepsilon/(1-\kappa)$ instead of growing without bound. Vertical axis is in units of the one-step error $\varepsilon$.](figures/ptts_expbias_bound.png)

Two documented signs of this in the wild: language-model TTS degrades on long
generations through exactly this train/inference mismatch [V 3/0/0]
[@zhang2025bridging]; and gradual within-utterance identity shift ("speaker
drift") is real enough that recent work builds an automatic detector for it [L]
[@speakerdrift2026]. The phenomenon is not unique to token models — it has been
documented for flow matching too [E] [@reflexflow2025].

## 4. Prior art for chunk- and context-conditioned long-form TTS

**The audiobook context system** [@mitsui2023audiobook] is the closest published
instance of the proposed scheme: an acoustic encoder over the preceding audio
plus a two-sided text-context encoder produce context-dependent prosody
[V 3/0/0]. Two caveats: it conditions a *prosody predictor* rather than doing
full waveform continuation, and no 45-to-60 minute multi-chunk stability test
was part of the verified evidence; its claimed superiority over single-context
baselines is a lead [L] (the full result tables were not retrievable).

**The VALL-E family** [@wang2023valle] makes continuation native: "we regard TTS
as a conditional language modeling task," cloning from a three-second prompt
[V 3/0/0]. But the common belief that the prompt's *emotion* carries through
is a lead [L] and is actively contradicted by follow-ups — a robustness-focused
successor reports the base model cannot independently control prosody beyond the
prompt and degrades most with emotional speakers [@valler2024], and a codec
study shows the token representation itself loses emotion [@emocodec2024]. For
us: continuation preserves *local* continuity, not expressive range.

**Production request-stitching** [P] passes a previous-text / next-text window
and previous-request handles so each request is conditioned on cached prior
state, with a human regenerating bad takes. The production-grade answer to drift
is conditioning *plus selective regeneration*, not a model-level guarantee.

**Higgs Audio v2** [E/P] is a 3.6-billion-parameter codec language model
(reported strong emotion win-rates against a commercial baseline) that ships
auto-conditioned chunking for long-form. Its licence is marked "other" and its
successor moved to a non-commercial licence [@higgs2025v2], so we treat it as
evaluation-only under our constraint until the licence is read closely.

**VibeVoice** [E] [@vibevoice2025] is the outlier that reframes the question. It
is a "next-token diffusion" model over a *continuous* token stream at an
ultra-low rate of 7.5 tokens per second, on a 1.5-billion-parameter backbone,
generating "90 minutes in a single pass" under a permissive licence. A 45-minute
episode is only about 20,000 tokens at that rate, so long-form becomes an
ordinary context-length problem — the model attends to the *entire episode
history* instead of one previous chunk. The original maintainer withdrew the
TTS code in September 2025 over misuse concerns; the weights (1.5- and
7-billion-parameter) were preserved and fine-tuning is maintained by community
forks (low-rank tuning needs roughly 16 gigabytes of GPU memory for the smaller
model, 48 for the larger). Maturity and support risk is real; capability fit is
exceptional.

**Two takeaways.** First, previous-audio conditioning is standard practice at
every scale from prosody predictors to production systems — the premise is
validated. Second, nobody in the open literature demonstrates a *verified* 45-to
60-minute stability benchmark for any architecture (VibeVoice's 90-minute claim
included); these remain vendor claims until we measure them with our own gates.
The two viable strategies are therefore **conditioning across chunks done
properly** (Section 6) or **abolishing chunks** (the ultra-low-rate,
long-context route); we should run one of each.

## 5. Model families and their training objectives

**Autoregressive codec language models** (VALL-E-class; the separate
4.4-billion-parameter model we tested; and Higgs, a 3.6-billion-parameter model).
Audio is compressed into discrete tokens by a codec,
and a language model predicts the next token given text and the voice prompt.
Its training objective is to maximise the probability of the true next token —
equivalently, to minimise

$$
\mathcal{L}_{\text{AR}}(\theta) \;=\; -\sum_{l} \log p_\theta\bigl(c_l \mid c_{<l},\, y,\, c^{\text{prompt}}\bigr),
$$

where $c_l$ is the audio token at position $l$, $c_{<l}$ the tokens before it,
$y$ the text, and $c^{\text{prompt}}$ the voice-prompt tokens. Previous-audio
conditioning is native (it is just more prompt tokens). Weaknesses for us: the
long-generation drift of Section 6, sensitivity to sampling temperature, and a
prosody ceiling tied to how much the discrete codec preserves.

**Flow-matching and diffusion infilling** (Voicebox, E2, F5). These learn to
transport random noise into data along a smooth path. The confirmed F5 objective
[V 3/0/0] [@chen2024f5] is conditional flow matching along the
straight-line ("optimal-transport") path:

$$
\mathcal{L}_{\text{CFM}}(\theta) \;=\; \mathbb{E}_{t,\, x_1,\, x_0} \bigl\lVert\, v_\theta\bigl((1-t)\,x_0 + t\,x_1,\, t\bigr) \;-\; (x_1 - x_0) \,\bigr\rVert^2,
$$

where $x_1$ is the target audio representation, $x_0$ is Gaussian noise, $t$ in
$[0,1]$ indexes the path, and $v_\theta$ is the learned velocity field the model
must match to the straight-line direction $x_1 - x_0$ [@lipman2023fm]. Integrating
this learned field forward from a noise sample at $t=0$ to $t=1$ transports it to
a data sample, so matching the straight-line direction is exactly what trains a
generator. The training task is *speech infilling*: predict the masked region given the
unmasked remainder and the full text. Two facts matter for us: (i) the infilling
mask *is* the chunk-conditioning mechanism — train with masks that expose a
preceding-audio window and you have trained the proposed model; (ii) as
published, F5 has no long-form or chunk-conditioned inference and no fine-tuning
recipe — a naive split-and-stitch utility added later is not trained chunk
conditioning [V 0/0/3 then appeal-confirmed] [@chen2024f5] — and its
pretrained weights are non-commercial, so for us this family is evaluation-only.

**Masked-token models** (MaskGCT [@wang2024maskgct]) predict masked audio tokens
in parallel given text and a prompt, in two stages (first text to semantic
tokens, then semantic to acoustic tokens), with no explicit duration model. Previous-chunk conditioning is native; long-form behaviour over many
chained chunks is undocumented; the licence needs checking before production.

**Hybrids** (CosyVoice 2 and 3; VibeVoice). CosyVoice splits the work: a token
language model followed by a *chunk-aware flow-matching decoder* that produces
the audio representation given tokens and a speaker vector [E] [@du2025cosyvoice3]
— so the family already contains a per-chunk flow-matching decoder built for
streaming continuity. The third version adds a reward-model training stage
applicable to other systems too [E] [@du2025cosyvoice3]. Our production
fine-tune runs on the second version [P]. VibeVoice emits one hidden state per
low-rate frame and uses a small diffusion head to turn it into a continuous
audio token [E] [@vibevoice2025]; sampling at the frame level (rather than
regressing a single value) is exactly the anti-flattening property we want in a
decoder (Section 7).

The families line up as follows; "previous-audio conditioning" is whether the
design natively accepts the previous chunk's audio.

| Family | Example (size) | Previous-audio conditioning | Long-form evidence | Fine-tune path |
|---|---|---|---|---|
| Autoregressive codec LM | VALL-E-class; 4.4B; Higgs 3.6B | native (prompt continuation) | drifts (Section 6); Higgs ships chunking | mature; alignment fragile |
| Flow-matching infilling | F5 (336M); Voicebox; E2 | native (infilling mask) | none as published; stitch only | common; weights non-commercial |
| Masked-token | MaskGCT (~1B) | native (prompt + mask) | undocumented | possible; less tooling |
| Hybrid LM + flow decoder | CosyVoice2 (0.5B) | prompt + chunk-aware decoder | our stability gate passed [P] | proven in-house |
| LM + continuous diffusion head | VibeVoice (1.5B / 7B) | whole-episode context | "90 min single pass" (vendor) | community low-rank |

## 6. Exposure bias and the training-time fix

**The confirmed mechanism.** "In training, TTS models use ground-truth tokens as
prefixes to predict the next token, while in inference these tokens are not
available" — the train/inference mismatch documented as the dominant
long-generation degradation in language-model TTS [V 3/0/0]
[@zhang2025bridging], with a measured accuracy gap that widens with length. The
idea traces back to *scheduled sampling* [@bengio2015scheduled]. This is
Constraint 4 given a cause: our chained generation *was* free-running inference
from a model trained purely teacher-forced.

**The hybrid objective.** The published fix [V 3/0/0 on the objective form]
[@zhang2025bridging] adds, to the ordinary teacher-forced loss, extra
*free-running* passes in which the model conditions on its own sampled history
beyond a protected ground-truth prefix:

$$
\mathcal{L}_{\text{total}} \;=\; \mathcal{L}_{\text{TF}} \;+\; \sum_{n=1}^{N} w_n\, \mathcal{L}_{\text{FR}}^{(n)},
$$

where $\mathcal{L}_{\text{TF}}$ is the standard loss on ground-truth history,
each $\mathcal{L}_{\text{FR}}^{(n)}$ is the same loss but computed after letting
the model generate $n$ steps of its own prefix (with the prompt held to
ground truth — "prompt protection"), and $w_n$ are weights; in practice a single
free-running term ($N=1$) with a small weight already helps, and a larger $N$
chains more self-generated steps. Its reported gains grow with audio length, but rest on a single unreplicated preprint [L]. The same
self-conditioning pattern, with public code, stabilises autoregressive video
generation [@selfforcing2025], and the idea has been extended to flow matching
[@reflexflow2025].

**Our transplant to chunk granularity (Algorithm A).** We protect the *speaker
anchor* in place of a token prefix, and mix the model's own previous-chunk audio
into training on a schedule (Figure 3).

| Step | Action |
|---|---|
| Inputs | Adjacent-chunk groups (previous text, current text, previous audio, current audio) from the 73-hour corpus; the speaker anchor $r$; a base model; a self-context probability (written $\pi$ in Figure 3) rising on a schedule from 0 to about 0.5 |
| 1. Warm-up | Fine-tune on ground-truth previous chunks for a few epochs — the plain conditional |
| 2. Cache rollouts | Periodically generate the model's own previous-chunk audio for a sample of contexts; refresh as the weights move |
| 3. Hybrid stage | With the scheduled probability, replace the ground-truth previous chunk by the model's own; always keep the anchor $r$ in conditioning |
| 4. Loss | The base model's own objective against the true current chunk, in both branches |
| 5. Gate | Track a drift curve (speaker similarity and prosody spread of generated chunk vs chunk index) on a held-out synthetic 45-minute episode; stop when it is flat to about 200 chunks |

![**The hybrid training schedule.** The probability of feeding the model its own previous-chunk audio (rather than the ground-truth one) by training epoch. A teacher-forced warm-up is followed by a ramp into mixed self-conditioning, so the model learns to cope with its own outputs *before* it has to run on them at inference. The speaker anchor is never replaced — it is the protected reference that keeps the conditional contractive.](figures/ptts_tf_fr_schedule.png)

The extra cost is the periodic generation, roughly a 30-to-60% wall-clock
overhead on the fine-tune (Section 10).

## 7. Why fine-tuning collapses style, and what preserves it

### 7.1 The collapse mechanisms

Three distinct mechanisms produce the same flatness.

1. **Averaging.** Any model trained to minimise squared error
   $\mathbb{E}\lVert a - f(y)\rVert^2$ has, as its best possible answer, the
   *average* audio for that text, $f^*(y) = \mathbb{E}[a \mid y]$ (derived in
   Appendix B). All variation not predictable from the conditioning is averaged
   away by construction (Figure 4).
2. **Sharpening onto single examples.** Probability-based objectives do not
   inherently average — but our fine-tuning data has exactly *one* real audio
   per context, so the model is pulled toward those isolated points, and what it
   can generalise *between* texts is the global average voice. A low-rank update
   (few added weights) can barely do more than shift global statistics. This
   matches all sixteen of our results [P] and an external study tying
   collapse-versus-generalisation to data diversity [@tts2026finetunefails].
3. **Decoding-time sharpening.** Sampling below temperature 1 shrinks variety
   regardless of training; our sweeps showed raising the temperature adds
   roughness, not style [P].

![**Why fine-tuning flattens delivery.** For a single text there is a *range* of real prosodies (blue) — how the speaker might deliver that line. A squared-error objective returns one number, the mean (dotted), and fine-tuning contracts the model's output toward it (red). The expressive variation is not learned away because it is wrong; it is averaged away because it is not predictable from the text alone.](figures/ptts_collapse.png)

**The external quantitative anchor.** Training a TTS model with a reward equal to
transcription accuracy — reward what is measurable, ignore what is not — gives
the *best* intelligibility (CER 2.20%) and the *worst* human preference (ELO
753.7), with a pitch range the authors report as measurably narrower [V 3/0/0]
[@shin2026noreward];
the paper's title is the thesis: *No Verifiable Reward for Prosody*. Naively
adding a voice-similarity reward destabilised training outright (CER blew up to
42.63%) [V 3/0/0] [@shin2026noreward] — implementation-specific (a companion
multi-reward method avoids it [L] [@tts2025multireward]) but a warning that
reward design here is genuinely hard. Figure 5 places these against the cure.

![**Style collapse is an objective problem.** Intelligibility (horizontal, lower is better) versus human preference (vertical, higher is better), from the cited study. Optimising the measurable reward (red) reaches the best error rate and the worst preference; a round or two of iterative human-preference training (green) recovers the preference at a small intelligibility cost. Naively adding a voice-similarity reward diverged and is off-scale (amber note).](figures/ptts_prosody_pareto.png)

### 7.2 What restores expressiveness, ranked by strength of evidence

1. **Iterative human preference at small scale [L — strongest practical lead].**
   A couple of hundred human-labelled preference comparisons per round restored
   delivery to the *highest* human preference (ELO 1190.1) in the very system
   whose accuracy-reward training had collapsed [@shin2026noreward]. Caveats: one
   domain, a 50-sample evaluation, non-monotone across rounds. The actionable
   size — *hundreds*, not tens of thousands — is replicable per speaker by one
   person in days.
2. **Dense, not endpoint-only, preference signals [V 2/1/0 on the
   limitation].** Attaching a preference only to a finished clip gives sparse
   supervision for gradually varying delivery [@easpo2026]; apply preference at
   several points along the generation if we go this route. (That paper's own
   headline numbers were refuted — Section 12.)
3. **Multi-reward menus [L]** — intelligibility plus voice-similarity plus
   duration and stability terms [@tts2025multireward]: a menu to mine, not
   established efficacy.
4. **A reward-model stage [E]** — the third CosyVoice version's post-training
   [@du2025cosyvoice3], the closest open implementation.
5. **Preference training on flow-matching backbones [L]** — one report improves a
   flow-matching TTS this way [@f5r2025], evidence the toolset extends beyond
   token models.

### 7.3 The expressiveness stage (Algorithm B)

This is *direct preference optimization* (DPO): instead of training a separate
reward model and running reinforcement learning, it turns human preferences
directly into a simple classification loss on the model itself (derived in
Appendix C). The protocol, per speaker:

| Step | Action |
|---|---|
| Inputs | The fine-tuned chunk-conditioned model from Algorithm A; about 30 held-out passages spanning calm, dramatic, and reflective registers; the project owner as the judge |
| 1. Sample | For each passage, draw 4 to 6 generations at mixed temperatures, holding the anchor fixed |
| 2. Rank | Blind pairwise comparisons on *expressive fidelity to the target speaker* (not intelligibility — that is what collapsed); about 200 pairs per round |
| 3. Optimize | One pass of the preference objective (Appendix C) on those pairs |
| 4. Gate and iterate | Re-measure the drift curve and prosody-spread metrics against real recordings; stop after 2 to 3 rounds or on regression (rounds are non-monotone) |

### 7.4 Do not fine-tune away an alignment

Fine-tuning a preference-aligned model degrades that alignment even on benign
data — a documented effect in the general literature [E] [@huang2024lisa;
@rlheals2025]. We saw it ourselves: style tags on a fine-tuned model destroyed
the tag-following its base showed [P]. So if we adopt a base whose
expressiveness comes from a reinforcement-learning stage, the per-speaker step
must be (a) light (prompt or low-rank), (b) followed by re-applying a preference
stage (Algorithm B), or (c) done before the alignment stage with that stage
re-run after — never a plain full fine-tune in the hope the alignment survives.

### 7.5 Keep the decoder a sampler

A genuinely generative decoder (a flow-matching or diffusion head) keeps the
*shape* of a distribution rather than collapsing to a mean. The
speech-enhancement work of Section 8 makes the trade-off explicit: training with
no noise input "enforces a deterministic mapping with higher fidelity," whereas
keeping a noise source "smooths the acoustic distribution to improve
reference-free perceptual quality" [E] [@xu2026driftse]. For style we want the
second regime: keep the noise meaningful so the conditioning does not fully
determine the output, and prefer decoders that *sample* (VibeVoice's diffusion
head, CosyVoice's flow decoder) over ones that regress a single value.

## 8. Diffusion, flow matching, and drifting as the backbone

**The mapping from our forecasting work.** We already train models built as a
frozen encoder, a learned processor on compressed latents, and a frozen decoder
(an "encoder–processor–decoder" stack, EPD; *rollout* below means running such a
model forward over many steps, each step consuming its own previous output). The
audio problem is the same shape:

| Our forecasting stack | TTS equivalent |
|---|---|
| frozen encoder to latent | frozen neural audio codec |
| processor (flow / diffusion) on latents | acoustic generator |
| frozen decoder to output | vocoder / codec decoder |
| rollout over time steps | chunk chaining over an episode |
| rollout drift | exposure-bias drift (Sections 3, 6) |
| mean-vs-distribution lesson | style collapse (Section 7) |

Training a per-speaker flow-matching decoder on the target voice with a frozen
vocoder *is* processor-only training on cached latents — the workflow we already
run, with audio-shaped data.

**Flow matching and one-step generation.** The straight-line flow-matching
objective of Section 5 is the confirmed workhorse [@chen2024f5]. On the number of
sampling steps: one method reaches a *single* step by learning the starting
distribution instead of using plain noise [V 2/0/1] [@ozspeech2025]; another
distils a one-step model that ranks below its multi-step teacher [L]
[@ye2023comospeech]. The strategic point: **one-step generation solves a
real-time-streaming latency problem we do not have.** Podcast production is
offline, so a few dozen sampling steps are free, and one-step backbones
(drifting included) are *research interest*, not a production requirement.

**Drifting: status and an honest assessment.** *Drifting* is a recent
generative method that produces a sample in one step by following a learned
"drift" direction that pushes generated points toward the data distribution and
away from each other. As of June 2026 there is **no TTS application** — the
verification pass found none, and a dedicated search confirmed the gap. What
exists [E]: the original image paper [@deng2026drifting]; a speech-*enhancement*
system, DriftSE [@xu2026driftse]; and a small theory cluster
[@kgdrifting2026; @sinkhorndrifting2026; @gfdrifting2026].

What the enhancement system establishes [E] [@xu2026driftse]: it computes the
drift direction *frame-by-frame in a fixed self-supervised feature space*
(positives are clean reference frames, negatives are generated frames), and its
one-step output beats a 30-step diffusion baseline on standard quality metrics,
trained on about 11,000 utterances on a single workstation GPU.

Why this matters to us specifically (Figure 6). When we ported drifting to
forecasting we hit a degeneracy: with only *one* ground-truth target per
condition, the method's "push toward positives" collapses into plain squared
error and loses its special behaviour. Chunk-conditioned TTS has exactly that
structure — one true chunk per context. The enhancement system's frame-by-frame
construction dissolves it: a 14-second chunk at 50 frames per second is about
700 positive frames — a population, not a point — which restores real work to the
method. The second transplantable idea is computing the drift in a *perceptual*
feature space rather than on raw audio.

![**Dissolving the single-target degeneracy.** Left: with one ground-truth chunk per context the "positive set" a comparison-based method needs is a single point, and the method collapses to squared error. Right: scoring frame-by-frame in a perceptual feature space turns the same chunk into a population of hundreds of frames, restoring a real comparison signal. This is the trick the speech-enhancement system uses, and it transfers to chunk-conditioned synthesis.](figures/ptts_frame_population.png)

**Verdict.** A drifting-TTS is a publishable research project with a genuine head
start (our own implementation and diagnostics, plus the enhancement recipe), not
the path to a production model this quarter. It is Path D in Section 11.

## 9. From scratch versus fine-tuning at 73 hours

**What the evidence says about data scale.**

- *Transfer matches from-scratch for naturalness and timbre at tiny data:*
  fine-tuning a single-speaker model on as little as 30 minutes can match
  training from scratch on 27-plus hours — but "comparable" was measured only on
  naturalness and voice similarity; prosodic range was never measured [L]
  [@tts2021transfer]. Read with our Constraints 1 and 5: timbre transfers
  cheaply, style is the open dimension, and it did not yield to data volume in
  our sweeps [P].
- *From-scratch is fragile below about 1,000 hours for modern flow-matching
  models:* one paper's authors retrained a flow-matching TTS on their 500-hour
  corpus and it collapsed (it was excluded from their own tables) [L]
  [@ozspeech2025]; that system only succeeds at 500 hours with a smaller model
  plus a learned starting distribution. 73 hours is far below even that.
- *Community single-speaker fine-tunes* reach "very good" quality from roughly 30
  minutes to a few hours of one speaker, though one trick — encoding a handful of
  emotion labels as separate speaker identities — needs labels this speaker does
  not have (Constraint 2) [E] [@styletts2disc81; @styletts2disc128].
- *Low-rank fine-tuning for TTS* reports large speaker-similarity gains even from
  a single noisy recording [E] [@lorptts2025].

**The from-scratch case, run honestly.** A per-speaker model from scratch at 73
hours is *cheap to compute* (Section 10) but *data-precarious*: the 500-hour
collapse precedent; the loss of the broad-speech prior that makes pretrained
models robust to unseen words and names; and the fact that classic single-speaker
systems succeeded at 20 to 40 hours *for naturalness*, whose expressiveness
ceiling is exactly what we are trying to escape. From-scratch is defensible only
for a *small specialist decoder*, and even there, starting from existing
flow-matching weights dominates: same architecture, same objective, free prior.
**Recommendation: fine-tune; reserve from-scratch as a controlled experiment
(Path C).**

**Open-weight bases for per-speaker fine-tuning.** Two dominate the portfolio.

| Base | Size | Why it is a candidate | Main risk |
|---|---|---|---|
| VibeVoice | 1.5B / 7B | native long-form; permissive licence; sampling decoder | fork maturity; long-form claim unverified |
| CosyVoice2 | 0.5B | our proven low-rank stack; permissive; chunk-aware decoder | flat under fine-tuning — needs Sections 6 and 7 |
| CosyVoice3 | 0.5B / 1.5B | chunk-aware decoder; replicable reward stage | licence to verify; alignment fragile |
| F5 | 336M | simple, large community | non-commercial weights — evaluation only |
| 4.4B codec LM | 4.4B | open weights and tuning code | fine-tuning erased its alignment [P] |
| Higgs v2 | 3.6B | auto-conditioned chunking | licence gate for production |
| StyleTTS2 | ~150M | small; tuned in-house | failed our style bar [P] |

The recommendation: fine-tune, with VibeVoice (capability fit) and CosyVoice2
(infrastructure fit) as Path A and Path B in Section 11; keep F5 as an
evaluation baseline and the prompt-tag probe already generated as the
expressiveness pre-check.

## 10. Hardware: a DGX Spark versus a cloud A100

**Verified platform facts.** The DGX Spark desktop has 128 gigabytes of unified
memory at 273 gigabytes per second of bandwidth, a quoted "1 petaFLOP" of
sparse low-precision throughput, and a launch price near \$4,000 that drifted to
about \$4,700 by early 2026 [E] [@nvidia2025spark; @intuitionlabs2026spark]. No
public *training*-throughput benchmark exists; from the specifications and one
community measurement we assume 12 to 25 sustained trillion floating-point
operations per second (TFLOPS) for training, with honest two-fold uncertainty
[@sparkbench2026; @kaitchup2026spark]. The reference cloud part, an A100 (40
gigabytes), sustains roughly 110 TFLOPS in practice, has nearly six times the
memory bandwidth, and rents at a spot price near \$1.20 per hour [P]; our free
cloud credit (\$300) buys about 250 A100-hours.

**Memory arithmetic.** Ordinary fine-tuning needs roughly 16 bytes per parameter
(weights, gradients, and optimiser state); an 8-bit optimiser cuts that to about
10; low-rank fine-tuning needs only the frozen base plus a tiny adapter. As a
worked example, a 1.5-billion-parameter model at 16 bytes per parameter needs
about 24 gigabytes for a full fine-tune — the value in the table below. So even
a 7-billion-parameter low-rank tune fits the Spark's 128 gigabytes with room to
spare, while the same job does not fit one 40-gigabyte A100 and would need a
larger card.

| Job | Training memory | Fits Spark (128 GB)? | Fits A100 (40 GB)? |
|---|---|---|---|
| Small flow decoder, full | about 5 GB | yes | yes |
| CosyVoice2 (0.5B), full | about 8 GB | yes | yes |
| VibeVoice (1.5B), full | about 24 GB | yes | yes (with checkpointing) |
| VibeVoice (7B), low-rank | about 48 GB | yes | no — needs a larger card |
| 7-billion, full fine-tune | 70 to 128 GB | borderline (8-bit) | no |

**Worked feasibility.** Training cost is about $6ND$ floating-point operations
($N$ parameters, $D$ token-visits; the factor six counts one forward and roughly
two backward passes per parameter per token). Figure 7 turns the per-path numbers
into
wall-clock; the table keeps the exact figures.

| Path | Parameters | Spark (~15 TFLOPS) | A100 (~110 TFLOPS) | A100 cost |
|---|---|---|---|---|
| From-scratch flow decoder, 300 epochs | 0.33B | about 12 days | about 39 h | about \$47 |
| VibeVoice-7B low-rank, 8 epochs | 7B | about 18 h | about 2.4 h | about \$6–8 |
| VibeVoice-1.5B full, 10 epochs | 1.5B | about 4.8 h | about 40 min | about \$1 |
| CosyVoice2 chunk-conditioned, 10 epochs | 0.5B | about 4.2 h | about 34 min | about \$1 |
| From-scratch codec LM, 100 epochs | 0.3B | about 1.8 days | about 6 h | about \$7 |

![**Training cost per path.** Wall-clock on the DGX Spark (amber, derived from specifications with two-fold uncertainty) versus one cloud A100 (blue), on a logarithmic scale, with the A100 dollar cost annotated. Each *fine-tuning* path costs under \$10 of credit; the from-scratch experiments cost tens of dollars (\$7 to \$47); the whole programme stays under \$100. The Spark runs them all, roughly five to eight times slower per training hour.](figures/ptts_compute.png)

**Verdict.** *Sufficiency:* yes — the Spark can run every path here, including its
best fit (a large low-rank tune) and the from-scratch experiments (slowly).
*Necessity:* no — the entire programme below, run twice over, costs under \$200
of the \$300 free credit; nothing here needs a very large card; and the Spark is
five to eight times slower per training hour than one A100. Its honest niche is
an always-on local box for unlimited iteration and large-memory experiments, not
a project requirement.

## 11. Synthesis: a ranked plan with decision gates

Figure 8 is the plan as a gated tree; the text below specifies each path.

![**The ranked plan with decision gates.** A zero-cost listening check first; then VibeVoice (Path A) and the chunk-conditioned custom model (Path B) in parallel, each with its gate; iterative preference training if delivery is still flat; from-scratch and drifting-TTS as research tracks only if the first two fail. Across all paths, script-layer style remains the primary driver of variation.](figures/ptts_decision_tree.png)

**G0 — already paid for.** Blind-listen to the nine already-generated probe clips
that test whether the base model's prompt-level style tags produce audible
variation in the target voice. Whatever the outcome, it calibrates how much
expressiveness a *prompt-level* mechanism buys before any training (and
Section 7.4 says: do not fine-tune that particular model).

**Path A — VibeVoice (highest expected value).** Evaluate the 1.5- and
7-billion-parameter models zero-shot on our standard passages and a full
45-minute script, measuring speaker similarity, the drift gates, and prosody
spread against real recordings; then a per-speaker low-rank fine-tune on the 73
hours (a few dollars of cloud, or hours on a Spark); then, if delivery is still
flat, the preference stage (Algorithm B). *Gates:* speaker similarity at least
0.75; a flat drift curve to 45 minutes; a human preference test on expressive
range against our current production model. *Why first:* it is the only open
model whose stated purpose is our exact product, permissively licensed, with the
sampling-decoder shape of Section 7.5 — and it abolishes chunk-chaining instead
of managing it.

**Path B — the chunk-conditioned custom model (the question's design, done
right).** Base: CosyVoice2 (proven infrastructure). Build the adjacent-chunk
dataset; run Algorithm A (teacher-forced warm-up, then hybrid self-conditioning
with the anchor always present); run the Algorithm B preference stage; then a
45-minute stress test. Cost: a handful of dollars (Section 10). This is the full,
literature-backed version of the proposed setup — same conditioning, plus the two
ingredients (training on its own outputs; preference-based style restoration) the
naive version lacks and our Constraints 4 and 5 demand.

**Path C — from-scratch specialist (only if A and B fail their gates).** A small
flow-matching decoder on the target voice, warm-started from existing weights
(a cold start carries the 500-hour collapse precedent). Honest expected value:
below Path B — same objective family, less prior.

**Path D — drifting-TTS (research track, publishable).** A drifting generator for
chunk-conditioned audio with the two transplants of Section 8 — frame-population
positives and drift in a perceptual feature space — plus our own diagnostics from
day one. The novelty is real (no prior TTS application). Run small before any
scale-up.

**Style policy across all paths.** Script-layer prosody stays the primary driver
of variation (our standing decision [P]); the model-level work targets
*delivering* script-indicated dynamics without flattening. Sample at temperature
about 1.0; use no transcription-accuracy auto-reward without a paired preference
signal; audit the decoder's output variety on held-out contexts.

**Compute mapping.** All of Paths A and B fit in roughly \$25 to \$50 of free
cloud credit; C and D are opportunistic. Evaluation inference runs comfortably on
local hardware.

## 12. Refuted claims (excluded from all reasoning above)

1. "A reinforcement-learning framework consistently enhances prosodic stability,
   speaker similarity, and naturalness across data and model scales" — 0/0/3
   (a preprint's broad self-claim [@tts2025multireward]; its narrow failure-mode
   characterisation survived separately).
2. "A stepwise-preference method achieves emotion similarity 99.15 and prosody
   similarity 3.89, outperforming the prior best, demonstrating that it measurably
   improves expressive range" — 0/0/3 (the headline numbers [@easpo2026]; only
   its endpoint-preference *limitation* statement is confirmed and used, Section
   7.2).

## 13. Caveats and open questions

1. **Peer-review status is mixed.** Load-bearing confirmed findings rest on
   published work [@shin2026noreward; @easpo2026; @mitsui2023audiobook;
   @ozspeech2025]; the exposure-bias objective [@zhang2025bridging], the
   flow-matching preference result [@f5r2025], and the multi-reward menu
   [@tts2025multireward] are unreplicated preprints — their *proposals* are used
   here, never their efficacy numbers as established fact.
2. **The collapse and destabilisation numbers are one system, one domain**
   [@shin2026noreward]; "a voice-similarity reward destabilises training" is *can
   happen*, not *must*.
3. **No verified 45-to-60 minute stability benchmark exists for any
   architecture**, VibeVoice's 90-minute claim included; we must measure it with
   our own gates.
4. **The Spark training numbers are derived, not measured** — no public training
   benchmark surfaced; the 12-to-25 TFLOPS band carries two-fold uncertainty.
5. **The speech-enhancement drifting result is a single extracted source** [E]
   [@xu2026driftse]; its frame-population reading should be re-checked against the
   final version before Path D scales.
6. **Fast-moving area:** most sources are from late 2025 to mid 2026;
   "first/no-prior-work" claims decay quickly, and a community fork's licensing
   posture is stable today but worth re-checking at execution time.
7. **Genuinely open:** how expressive range scales with per-speaker hours
   (nobody measures it); whether frame-population drift preserves long-range
   prosodic structure (Path D's core question); and whether VibeVoice's
   low-rate token stream preserves this speaker's micro-prosody (breaths,
   sub-second intensity ramps) — the first thing Path A will reveal.

## 14. Provenance and run statistics

The deep-research run behind this report (June 2026) used 6 search angles,
fetched 20 sources, extracted 72 candidate claims, and adversarially verified
30 (three votes each) to 15 confirmed, 13 unproven, and 2 refuted, with 5 appeals
all overturning their initial verdict; about 18 further targeted reads covered
the drifting ecosystem, the DGX Spark, VibeVoice, and the alignment-forgetting
literature. All paper titles were fetched from public scholarly indexes rather
than recalled. Claims tagged [P] are our own prior experiments, recorded in our
internal research-and-development log; the two foundational additions in the
appendices (the preference objective and the paired-comparison model) were
re-verified against their sources while preparing this report.

## Appendix A. The chunk-level exposure-bias drift bound

We derive the bound used in Section 3. Treat one chunk's generation as a map that
takes an audio context and returns the next chunk. At training the context is the
*true* previous chunk, drawn from the data distribution $p_{t-1}$; at inference it
is the model's *own* previous chunk, drawn from $q_{t-1}$. Write $q_t$ and $p_t$
for the distributions of the generated and ideal prosody-state at chunk $t$,
and measure their gap by the Wasserstein-2 distance

$$
W_2(q_t, p_t) \;=\; \Bigl(\inf_{\gamma}\; \mathbb{E}_{(u,v)\sim\gamma}\,\lVert u - v\rVert^2\Bigr)^{1/2},
$$

the smallest average squared movement, over all couplings $\gamma$ that pair a
sample $u$ from $q_t$ with a sample $v$ from $p_t$. Let $G(\cdot)$ denote pushing
a context distribution through one application of the generation map. The
generated chain feeds the model its own previous output, so by construction
$q_t = G(q_{t-1})$; and both chains start from the same fixed anchor, so
$q_0 = p_0$ and hence $W_2(q_0, p_0) = 0$. Two properties of the map are assumed,
each measurable in principle:

- **One-step error $\varepsilon$.** Even given the *ideal* previous chunk, the
  map's output differs from the ideal current chunk by at most $\varepsilon$:
  $W_2\!\left(G(p_{t-1}),\, p_t\right) \le \varepsilon$. Here $p_t$ is the ideal
  target and is *not* assumed equal to $G(p_{t-1})$ — this bullet is exactly the
  gap between them, ordinary model imperfection.
- **Context sensitivity $\kappa$.** Perturbing the input context can change the
  output by at most a factor $\kappa$:
  $W_2\!\left(G(\mu), G(\nu)\right) \le \kappa\, W_2(\mu,\nu)$ for any two context
  distributions $\mu,\nu$. This $\kappa$ is the map's local gain (a Lipschitz
  constant — the largest factor by which it can stretch a distance).

Using $q_t = G(q_{t-1})$, insert the ideal one-step output $G(p_{t-1})$ as a
stepping stone and apply the triangle inequality for $W_2$:

$$
W_2(q_t, p_t)
\;=\; W_2\!\left(G(q_{t-1}),\, p_t\right)
\;\le\; \underbrace{W_2\!\left(G(q_{t-1}),\, G(p_{t-1})\right)}_{\le\, \kappa\, W_2(q_{t-1},\,p_{t-1})}
\;+\; \underbrace{W_2\!\left(G(p_{t-1}),\, p_t\right)}_{\le\, \varepsilon}.
$$

The first term is bounded by the context sensitivity (same map, two inputs), the
second by the one-step error, giving the recursion
$W_2(q_t,p_t) \le \kappa\, W_2(q_{t-1},p_{t-1}) + \varepsilon$. Unrolling from
$W_2(q_0,p_0)=0$ gives a geometric sum,

$$
W_2(q_t, p_t) \;\le\; \varepsilon \sum_{k=0}^{t-1} \kappa^{k} \;=\;
\begin{cases}
\varepsilon\, t, & \kappa = 1,\\[4pt]
\varepsilon\, \dfrac{\kappa^{t}-1}{\kappa-1}, & \kappa \neq 1,
\end{cases}
$$

the expression plotted in Figure 2. The three regimes follow from the geometric
sum: $\kappa>1$ makes it grow geometrically; $\kappa=1$ makes it the linear
$\varepsilon t$; and $\kappa<1$ makes it converge to the finite ceiling
$\sum_{k\ge0}\varepsilon \kappa^k = \varepsilon/(1-\kappa)$. *Why this is the
right thing to optimise:* the bound says drift is governed by two knobs, and we
hold both. The hybrid training of Section 6 lowers $\varepsilon$ for
self-generated contexts (it trains on them); keeping the fixed anchor in every
chunk's conditioning makes the map contract toward the speaker ($\kappa<1$),
turning unbounded drift into a bounded wobble. This is the same compounding-error
argument that governs *rollout* — running a model forward on its own outputs over
many steps — in our separate work on probabilistic forecasting, transferred to
audio chunks.

## Appendix B. Why squared-error objectives collapse prosodic variance

This derives the averaging claim of Section 7.1. Suppose the model is a
deterministic function $f$ that maps a text $y$ to an audio representation, trained
to minimise the expected squared error against the real audio $a$:

$$
\mathcal{J}(f) \;=\; \mathbb{E}_{y,a}\,\bigl\lVert a - f(y) \bigr\rVert^2 .
$$

Condition on a fixed text $y$ and expand around the conditional mean
$m(y) := \mathbb{E}[a \mid y]$:

$$
\mathbb{E}\bigl[\lVert a - f(y)\rVert^2 \,\big|\, y\bigr]
= \mathbb{E}\bigl[\lVert a - m(y)\rVert^2 \,\big|\, y\bigr]
+ \bigl\lVert m(y) - f(y) \bigr\rVert^2 ,
$$

because the cross term $2\,\mathbb{E}[(a - m(y)) \mid y]^\top (m(y) - f(y))$
vanishes — the first factor is zero by the definition of the mean. The first term
does not depend on $f$; the second is non-negative and is killed only by
$f(y) = m(y)$. So the best possible squared-error model is

$$
f^*(y) \;=\; \mathbb{E}[a \mid y],
$$

the *average* delivery for that text. Every way the speaker might have said the
same line — the whole expressive range — sits in the discarded first term,
$\mathbb{E}[\lVert a - m(y)\rVert^2 \mid y]$, the conditional variance, which the
objective treats as irreducible noise to be averaged out. That is the precise
sense in which a squared-error objective *cannot* keep style: style *is* the
conditional variance, and the objective's optimum throws it away (Figure 4).

Two riders explain why probability-based fine-tuning collapses in practice too.
First, our fine-tuning data has a *single* real audio per context, so the
empirical conditional distribution is one spike; a high-capacity model trained to
raise its likelihood contracts toward that spike, and whatever it must share
across different texts is the global mean voice. Second, a low-rank update — a
small number of added weights on a frozen base — has too few degrees of freedom
to represent a context-dependent distribution and can mostly shift global
statistics, which is the mean. Both push toward $f^*$. *The remedy this motivates*
(Section 7.5): keep the decoder a genuine sampler with a meaningful noise input,
so the object being learned is the conditional *distribution*, not its mean.

## Appendix C. The preference objective and why it restores variance

Section 7.3 uses direct preference optimization (DPO) [@rafailov2023dpo]. We
derive its loss and say why it does not collapse variance the way Appendix B's
objective does.

**Setup.** Start from a reference model $p_{\text{ref}}$ — here the fine-tuned
model from Algorithm A — and look for a new model $p_\theta$ that earns higher
human preference without drifting far from the reference. Encode "higher
preference" as an unknown reward $R(x,a)$ over an audio output $a$ for a context
$x$. The standard alignment objective maximises expected reward minus a penalty
for moving away from the reference, measured by the Kullback–Leibler divergence
$\mathrm{KL}$ (a standard measure of how much one distribution differs from
another):

$$
\max_{p_\theta}\; \mathbb{E}_{a\sim p_\theta(\cdot\mid x)}\bigl[R(x,a)\bigr] \;-\; \beta\, \mathrm{KL}\!\left(p_\theta(\cdot\mid x)\,\Vert\, p_{\text{ref}}(\cdot\mid x)\right),
$$

where $\beta>0$ sets how hard the penalty pulls. This has a known closed-form
solution: the best model simply re-weights the reference by the exponentiated
reward,

$$
p^*(a\mid x) \;=\; \frac{1}{Z(x)}\, p_{\text{ref}}(a\mid x)\,\exp\!\Bigl(\tfrac{1}{\beta} R(x,a)\Bigr),
$$

with $Z(x) = \sum_{a} p_{\text{ref}}(a\mid x)\exp\!\bigl(\tfrac{1}{\beta} R(x,a)\bigr)$
a normaliser that makes the probabilities sum to one. (This is the standard
minimiser of a reward minus a Kullback–Leibler penalty: form the objective for a
single context, add a Lagrange multiplier for the constraint that the
probabilities sum to one, differentiate with respect to each $p_\theta(a\mid x)$,
and set the result to zero — which yields the form above, namely the reference
distribution reweighted by the exponential of the reward.)
Rearranging makes the reward explicit in terms of the two models:

$$
R(x,a) \;=\; \beta\,\log\frac{p^*(a\mid x)}{p_{\text{ref}}(a\mid x)} \;+\; \beta\log Z(x).
$$

**Removing the reward and the normaliser.** We never observe $R$; we observe
*comparisons*. Model a preference between a winner $a_w$ and a loser $a_l$ by the
paired-comparison law of Bradley and Terry [@bradley1952rank]: the probability
that $a_w$ is preferred is the logistic function of the reward gap,
$\Pr(a_w \succ a_l) = \sigma\!\left(R(x,a_w) - R(x,a_l)\right)$, where
$\sigma(z) = 1/(1+e^{-z})$. Identifying the optimum $p^*$ with the model we
train, $p_\theta$, the reward becomes
$R(x,a) = \beta\log\frac{p_\theta(a\mid x)}{p_{\text{ref}}(a\mid x)} + \beta\log Z(x)$,
so the reward gap the preference law needs is

$$
R(x,a_w) - R(x,a_l) \;=\; \beta\log\frac{p_\theta(a_w\mid x)}{p_{\text{ref}}(a_w\mid x)} \;-\; \beta\log\frac{p_\theta(a_l\mid x)}{p_{\text{ref}}(a_l\mid x)},
$$

in which the two $\beta\log Z(x)$ terms — identical for the winner and the loser —
cancel, so the unknown normaliser never has to be computed. Maximising the
Bradley–Terry likelihood of the observed comparisons then gives the DPO loss

$$
\mathcal{L}_{\text{DPO}}(\theta) \;=\; -\,\mathbb{E}_{(x,\,a_w,\,a_l)}\left[\log \sigma\!\left(\beta \log\frac{p_\theta(a_w\mid x)}{p_{\text{ref}}(a_w\mid x)} \;-\; \beta \log\frac{p_\theta(a_l\mid x)}{p_{\text{ref}}(a_l\mid x)}\right)\right].
$$

*Why this is the right thing to optimise.* It needs only pairwise human
judgements — exactly what one annotator can produce a few hundred of per round —
and no separately trained reward model or reinforcement-learning loop. Crucially,
it does not collapse variance the way Appendix B's objective does: it never asks
the model to output the *average* delivery. It only pushes probability *toward*
preferred whole clips and *away* from dispreferred ones, relative to the
reference, so the spread of deliveries the annotator likes is preserved (or
widened) rather than averaged. This is why a preference stage *restores* the
expressive range that squared-error and accuracy-reward training remove
(Figure 5). The caution of Section 7.2 applies: a preference attached only to a
finished clip is a sparse signal for delivery that varies *within* the clip
[@easpo2026], which argues for collecting comparisons on shorter spans.

## Appendix D. Moment propagation of prosodic variance under chaining

Appendix A bounds how the *error* grows along an episode; here we track how the
*spread* of a single prosodic feature propagates, to show concretely how a
too-deterministic decoder erases style over a long chain. Let $s_t$ be one scalar
prosodic feature at chunk $t$ — say the pitch register — and model the
chunk-to-chunk map as the linearised, first-order autoregressive update

$$
s_t \;=\; \rho\, s_{t-1} \;+\; (1-\rho)\, c \;+\; \eta_t ,
$$

where $\rho$ in $[0,1)$ is how strongly the previous chunk's feature carries over,
$c$ is the speaker's baseline value supplied by the fixed anchor, and $\eta_t$ is
the fresh, chunk-specific variation the decoder injects, with mean zero and
variance $\sigma_\eta^2$. The term $(1-\rho)c$ is the pull-back toward the anchor
— the same contractive effect as in Appendix A. Taking the variance of both sides,
and using that $\eta_t$ is fresh each chunk (independent of the carried-over
state):

$$
\mathrm{Var}(s_t) \;=\; \rho^2\,\mathrm{Var}(s_{t-1}) \;+\; \sigma_\eta^2 .
$$

This recursion converges (since $\rho^2<1$) to the steady-state spread

$$
\mathrm{Var}(s_\infty) \;=\; \frac{\sigma_\eta^2}{1-\rho^2} .
$$

The lesson is in that formula. The long-run expressive spread is set entirely by
$\sigma_\eta^2$, the per-chunk variation the decoder actually injects. A decoder
trained to the squared-error optimum of Appendix B has $\sigma_\eta^2 \to 0$: it
adds no fresh variation, so $\mathrm{Var}(s_\infty)\to 0$ and every chunk relaxes
to the baseline $c$ — audibly, a monotone that returns to the same register
chunk after chunk, which is the flatness we measured (Constraint 5). A genuinely
generative decoder (Section 7.5) keeps $\sigma_\eta^2>0$, and the steady-state
formula says the audible style is then amplified by the carry-over factor
$1/(1-\rho^2)$ — which is exactly why conditioning on the previous chunk's audio
helps *only* when the decoder is still a sampler. This is the chunk-chain version
of the mean-versus-distribution lesson from our forecasting work: propagate a
mean and the spread decays to zero; propagate a distribution and it reaches a
stable, speaker-appropriate range.

## References
