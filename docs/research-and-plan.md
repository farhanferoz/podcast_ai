# Podcast AI — Research & Initial Plan

## Vision

Generate high-quality, factually accurate podcasts in the style of a specific podcaster (e.g., Dan Carlin's Hardcore History), given a topic, source materials, and target format (number of episodes × duration).

**Example use case:** "Create a 10-part series on the History of the City of London, each episode 45 minutes, in Dan Carlin's Hardcore History style."

## The Two Core Problems

### Problem 1: Script Generation
Research a topic thoroughly using books, papers, and reliable sources, then generate a podcast script that:
- Is factually accurate (paramount requirement)
- Matches the target podcaster's narrative style (Dan Carlin's rhetorical questions, "theater of the mind", humanization of historical figures)
- Follows proper episode structure (intro → narrative → climax → reflection)
- Spans the correct duration (~6,750 words per 45-min episode at 150 wpm)
- Maintains continuity across a multi-episode series

### Problem 2: Voice Synthesis
Generate audio from the script that:
- Sounds like the target podcaster's voice
- Has natural pacing, emphasis, pauses, and emotional delivery
- Maintains consistency across 7.5 hours of content (10 × 45 min)
- Includes appropriate production elements (music cues, sound effects markers)

---

## Technology Landscape (March 2026)

### Script Generation

| Approach | Tool | Strengths | Weaknesses |
|----------|------|-----------|------------|
| **LLM + RAG** | Claude Opus 4.6, GPT-5.2 | Best writing quality, can follow complex style instructions | Hallucination risk, needs fact-checking pipeline |
| **LLM + Web Search** | Perplexity, Claude with web | Can research topics in real-time | Less depth than curated sources |
| **LLM + Document Ingestion** | NotebookLM, Podcastfy | Grounded in uploaded sources | Limited to provided materials |
| **Multi-agent** | Claude agents, CrewAI | Researcher agent + writer agent + fact-checker agent | Complex orchestration |

**Recommendation:** Multi-agent approach with Claude:
1. **Researcher agent** — gathers facts from books/papers/web, builds a structured knowledge base
2. **Writer agent** — generates script in target style from the knowledge base
3. **Fact-checker agent** — verifies every claim against sources, flags unsupported statements
4. **Editor agent** — ensures narrative flow, pacing, style consistency across episodes

### Voice Synthesis

| Model | Type | Voice Cloning | Long-Form Quality | Cost | Best For |
|-------|------|:---:|:---:|------|---------|
| **[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)** | Open source | 3s reference → clone | Excellent (10+ min stable) | Free | **Top pick — audiobook-quality, fine-tunable** |
| **[Fish Speech v1.5](https://fish.audio)** | Open source | 10s reference | Good | Free | Multilingual, fast |
| **[Dia2](https://github.com/nari-labs/dia2)** | Open source | Audio conditioning | Good (2 min max per chunk) | Free | **Multi-speaker dialogue** |
| **[Chatterbox](https://github.com/resemble-ai/chatterbox)** | Open source | 5s reference | Good | Free | ElevenLabs-comparable |
| **[Coqui XTTS v2.5](https://github.com/coqui-ai/TTS)** | Open source | 6s reference | Good | Free | Battle-tested |
| **[ElevenLabs](https://elevenlabs.io)** | Commercial | 30 min for best quality | Excellent | $22-99/mo | Highest quality, expensive |
| **[Kokoro](https://github.com/hexgrad/kokoro)** | Open source | Limited | Good | Free | Lightweight (82M params) |

**Recommendation:** Test zero-shot cloning first (Qwen3-TTS, Fish Speech, VEVO). If quality is sufficient, no training needed. Fine-tune only if zero-shot falls short. ElevenLabs as commercial benchmark.

### Academic Research — Voice Cloning (2025-2026)

The state of the art has advanced rapidly. Key papers and models:

| Paper/Model | Venue | Key Innovation | Relevance |
|-------------|-------|---------------|-----------|
| **[VEVO](https://arxiv.org/abs/2502.07243)** | ICLR 2025 | Controllable zero-shot voice imitation — disentangles timbre, style, and content. Trained on 60K hours of audiobook data. | **Directly relevant** — separates timbre (voice) from style (delivery), so we can clone Dan Carlin's timbre while controlling narration style independently |
| **[CosyVoice 3](https://arxiv.org/abs/2505.17589)** | May 2025 | RL post-training for TTS. 1M hours training data, 1.5B params. SOTA on content consistency (0.81% CER). | Best open-source quality. Supports zero-shot cloning. |
| **[NaturalSpeech 3](https://arxiv.org/abs/2403.03100)** | 2024-2025 | Factorized diffusion — separates content, prosody, timbre, acoustic details. | Architectural insight for quality |
| **[Marco-Voice](https://arxiv.org/html/2508.02038)** | Aug 2025 | Unified voice cloning + emotion control. Outperforms existing systems. | Emotion control valuable for dramatic narration |
| **[VoiceCraft-X](https://arxiv.org/html/2511.12347v1)** | Nov 2025 | Unified multilingual cloning + speech editing across 11 languages | Could edit generated audio post-synthesis |
| **[DS-TTS](https://arxiv.org/html/2506.01020v1)** | Jun 2025 | Dynamic dual-style feature modulation for unseen speaker adaptation | Zero-shot style transfer |
| **[HierSpeech++](https://arxiv.org/abs/2311.12454)** | 2024-2025 | Hierarchical variational model — robust paragraph-length output | Long-form stability |
| **[LoRP-TTS](https://arxiv.org/abs/2405.00000)** | 2025 | LoRA-based personalization with limited data | Efficient fine-tuning if needed |
| **[Comprehensive Voice Cloning Survey](https://arxiv.org/abs/2505.00579)** | May 2025 | Covers all approaches: zero-shot, few-shot, fine-tuned | Good overview of the full landscape |

**Key insight from VEVO:** It separates **timbre** (what the voice sounds like) from **style** (how the person speaks — pacing, emphasis, prosody). This means we could:
1. Use Dan Carlin's audio to capture his **timbre** (voice quality)
2. Independently control **style** through the script annotations ([PAUSE], [EMPHASIS], [WHISPER])

This is more powerful than simple voice cloning which tries to replicate everything at once.

### Testing Strategy for Voice

Before committing to any model, test all three approaches on a 2-minute Dan Carlin passage:

1. **Zero-shot (no training):** Qwen3-TTS (3s reference), Fish Speech (10s), CosyVoice 3, VEVO
2. **Few-shot (5-10 min audio):** Qwen3-TTS fine-tune, LoRP-TTS
3. **Commercial benchmark:** ElevenLabs Professional (if zero-shot isn't enough)

If zero-shot with VEVO or CosyVoice 3 sounds good enough, we skip training entirely.

### Existing Open-Source Pipelines

| Project | What It Does | Limitations for Us |
|---------|-------------|-------------------|
| **[Podcastfy](https://github.com/souzatharsis/podcastfy)** | Content → conversational podcast script → audio | Designed for 2-host discussion format, not single-narrator historical epic |
| **[Mozilla Document-to-Podcast](https://blog.mozilla.ai/blueprint-deep-dive-turn-documents-into-podcasts-locally-with-open-source-ai/)** | Documents → podcast with OuteTTS | Short-form, no long-form narrative |
| **[NotebookLM](https://notebooklm.google)** | Sources → 2-host "deep dive" audio | Google's product, no customization, 2-host format only |
| **[Featherless PDF-to-Podcast](https://featherless.ai/blog/building-a-pdf-to-podcast-pipeline-with-open-source-ai-from-text-extraction-to-voice-synthesis)** | PDF → script → Kokoro TTS | Basic pipeline, no style control |

None of these do what we need: **long-form, single-narrator, historically researched, style-matched podcast generation.** We'd build on their patterns but need significant custom work.

---

## Dan Carlin Style Analysis

Key characteristics to replicate in the script generation:

1. **"Theater of the mind"** — vivid scene-setting, sensory descriptions ("imagine standing on the walls of Constantinople as the Ottoman cannons begin to fire...")
2. **Rhetorical questions** — constantly engaging the listener ("but here's the thing — what would YOU have done?")
3. **Modern analogies** — connecting historical events to things the listener understands
4. **Primary source quotes** — reading actual letters, diaries, accounts from historical figures
5. **Intensity building** — starting slow and meditative, building to crescendo
6. **"What if" scenarios** — counterfactual thinking to illustrate contingency
7. **Humanization** — historical figures presented as real people with flaws and struggles
8. **Self-deprecation** — "I'm not a historian, but..." (creates intimacy)
9. **Episode arc** — each episode has its own narrative arc within the larger series arc
10. **Sound effects/music cues** — [MUSIC: dramatic drums] markers in script for post-production

---

## Proposed Architecture

```
┌────────────────────────────────────────────────────┐
│                   Podcast AI                        │
│                                                    │
│  ┌──────────┐   ┌──────────┐   ┌──────────────┐  │
│  │ Research  │──▶│  Script  │──▶│    Voice     │  │
│  │  Engine   │   │ Generator│   │  Synthesizer │  │
│  │          │   │          │   │              │  │
│  └──────────┘   └──────────┘   └──────┬───────┘  │
│       │              │                │          │
│  ┌────▼────┐   ┌─────▼─────┐   ┌─────▼──────┐  │
│  │  Fact   │   │   Style   │   │   Audio    │  │
│  │ Checker │   │  Analyzer │   │  Producer  │  │
│  └─────────┘   └───────────┘   └────────────┘  │
└────────────────────────────────────────────────────┘
```

### Stage 1: Research Engine
- **Input:** Topic + scope (e.g., "History of London, from Roman Londinium to modern City of London")
- **Process:**
  - User provides source materials (books, PDFs, URLs)
  - System also searches for additional sources (web, academic papers)
  - Builds a structured knowledge base: timeline, key events, key figures, primary sources
  - Organizes into episode-sized chunks with narrative arcs
- **Output:** Structured research document with citations
- **Tech:** Claude API (long context) + web search + document ingestion
- **Fact-checking:** Every claim tagged with source. Unsupported claims flagged.

### Stage 2: Script Generator (Hierarchical — Outline First)

LLMs produce inconsistent quality on long-form content. The solution: generate hierarchically, small sections at a time, with full context at each level.

**Step 2a: Series Outline**
- Input: Research document + style profile
- Output: 10-episode breakdown (1 paragraph per episode describing scope, narrative arc, key events)
- Human reviews and adjusts episode boundaries

**Step 2b: Episode Outline**
- Input: Series outline + episode's research notes
- Output: 8-12 sections per episode (1-2 sentences each: what happens, what argument is made)
- Each section = ~500-800 words = ~3-5 minutes of audio

**Step 2c: Section-by-Section Generation**
- Input for each section:
  - Series outline (where this episode fits in the series arc)
  - Episode outline (where this section fits in the episode)
  - Previous section's last 2 paragraphs (for continuity/flow)
  - Research notes specific to this section (facts, quotes, sources)
  - Style guide (Dan Carlin techniques)
  - Production annotation guidelines ([PAUSE], [MUSIC], [EMPHASIS])
- Output: ~500-800 words with style elements and production markers
- Each claim tagged with [SOURCE: book/page] for fact-checking

**Step 2d: Assembly & Fact-Check**
- Concatenate all sections into full episode script
- Fact-checker agent verifies every [SOURCE] tag
- Flags any unsupported claims for human review
- Editor agent smooths transitions between sections

**Output:** Complete script (~6,750 words) with production annotations and source citations
**Tech:** Claude (directly in session — $0 cost) with style prompt engineering
**Quality gate:** Human reviews each episode script before synthesis

### Stage 3: Voice Synthesizer
- **Input:** Annotated script + voice reference audio (Dan Carlin clips)
- **Process:**
  - Chunks script into segments (respecting sentence/paragraph boundaries)
  - Generates audio for each segment with voice cloning
  - Handles production markers (pauses, emphasis, pacing changes)
  - Concatenates segments with crossfades
  - Adds background music and sound effects (from a library)
- **Output:** Final audio file per episode (WAV/MP3)
- **Tech:** Qwen3-TTS (voice cloning + long-form stability)

### Stage 4: Audio Production
- **Input:** Raw synthesized audio + music/SFX library
- **Process:**
  - Add intro/outro music
  - Insert background music at marked points
  - Normalize volume, add compression
  - Add chapter markers
- **Output:** Production-ready podcast episode
- **Tech:** pydub, librosa, ffmpeg

---

## Cost Estimates

### For a 10-episode × 45-minute series (7.5 hours total audio)

**Script Generation:**

| Item | Cost | Notes |
|------|------|-------|
| Script generation (Claude Code) | **$0** | Claude generates scripts directly in session — no API cost |
| Source materials | $0-50 | Books/papers — many free online for London history |
| Human review time | ~10-20 hours | Fact-checking and style review |

**Voice Synthesis:**

| Approach | Cost | Quality |
|----------|------|---------|
| **Qwen3-TTS / CosyVoice 3 / VEVO (local)** | $0 (electricity only) | Good-Excellent |
| **ElevenLabs** (if needed) | ~$22-99/mo | Highest quality benchmark |
| **Fish Speech (local)** | $0 | Good |

**Total estimated cost: $0-50** (source materials only, everything else is free/local)

### Time Estimates

| Phase | Time | Parallelizable |
|-------|------|:---:|
| Research & knowledge base | 2-3 days | Partially |
| Script generation (10 episodes) | 1-2 days | Yes |
| Human review & editing | 3-5 days | No |
| Voice synthesis setup & tuning | 1-2 days | No |
| Audio generation (7.5 hours) | 4-8 hours compute | Yes |
| Audio production & polish | 1-2 days | Partially |
| **Total** | **~2-3 weeks** | |

### Hardware Requirements

| Component | Our Hardware | Sufficient? |
|-----------|-------------|:---:|
| Script generation (Claude API) | Internet connection | Yes |
| Voice cloning (Qwen3-TTS) | Intel Arc 28.5GB | Yes — 1.7B model fits easily |
| Audio processing | CPU | Yes |
| Audio generation speed | ~150 wpm × 45 min = 6,750 words → ~45 min synthesis per episode on GPU | Yes |

---

## Training Requirements

### Voice Model Training

**For Dan Carlin voice clone:**
- **Data needed:** 5-30 minutes of clean Dan Carlin audio (no music/SFX overlay)
  - Source: Hardcore History episodes — extract clean narration segments
  - Use Demucs to separate voice from background music/SFX
- **Zero-shot (no training):** Qwen3-TTS can clone from 3-10 seconds of reference audio
- **Fine-tuned:** 5-10 minutes of clean audio for best quality
  - Qwen3-TTS supports single-speaker fine-tuning
  - ElevenLabs Professional Voice Clone: 30+ minutes for best results

### Style Model Training

**For script generation in Dan Carlin style:**
- **No model training needed** — use prompt engineering with Claude
- **Data needed:** 3-5 Hardcore History transcripts as style examples
  - Many fan transcripts available online
  - Feed to Claude as few-shot examples
- **Style prompt:** Detailed description of Dan Carlin's techniques (rhetorical questions, scene-setting, etc.)

---

## Key Risks

| Risk | Impact | Mitigation |
|------|--------|-----------|
| **Factual hallucination** | Critical — undermines the entire product | Multi-stage fact-checking: researcher → writer → fact-checker agents. Every claim must have a source citation. |
| **Style drift across episodes** | Medium — inconsistent listening experience | Style guide document, few-shot examples at every generation, human review |
| **Voice quality degradation over 45 min** | Medium — listener fatigue | Qwen3-TTS handles 10+ min stable. Chunk into 5-min segments with crossfades. |
| **Dan Carlin legal/ethical concerns** | High — voice cloning without consent | Use as personal/research project only. Option: create an "inspired by" voice that captures style without cloning |
| **Claude API cost spiral** | Low — predictable pricing | Budget cap per episode, use smaller models for initial drafts |

---

## Comparison with Existing Solutions

| Feature | NotebookLM | Podcastfy | **Our Project** |
|---------|-----------|-----------|----------------|
| Format | 2-host discussion | 2-host discussion | **Single narrator (or configurable)** |
| Duration | ~10 min | Variable | **45+ min per episode** |
| Style control | None | Basic prompt | **Specific podcaster style replication** |
| Research depth | Surface (from uploaded docs) | Surface | **Deep multi-source research** |
| Factual accuracy | No verification | No verification | **Multi-agent fact-checking** |
| Voice cloning | No | Basic TTS | **Specific voice clone** |
| Series support | No | No | **Multi-episode with continuity** |
| Open source | No | Yes | **Yes** |

---

## Implementation Phases

### Phase 1: Script Generation Pipeline (Week 1-2)
- Set up Claude API for research + writing
- Build research engine (document ingestion, web search, knowledge base)
- Build style analyzer (Dan Carlin style profile)
- Build script generator with fact-checking
- Test: generate 1 episode script, human review for accuracy and style

### Phase 2: Voice Synthesis Pipeline (Week 2-3)
- Set up Qwen3-TTS locally (Intel Arc GPU)
- Obtain Dan Carlin voice reference audio (Demucs separation from Hardcore History)
- Test voice cloning quality on short passages
- Build long-form synthesis pipeline (chunking, crossfading, consistency)
- Test: synthesize 1 episode from script

### Phase 3: Audio Production (Week 3-4)
- Build audio post-production pipeline (music, SFX, normalization)
- Source royalty-free music/SFX libraries for historical content
- Test: produce 1 complete episode end-to-end

### Phase 4: Full Series Generation (Week 4-6)
- Generate all 10 episode scripts
- Human review cycle (may need multiple passes)
- Synthesize all episodes
- Polish and produce final audio
- Quality gate: listen to all episodes, verify factual accuracy

---

## Tech Stack (Proposed)

| Component | Tool | Why |
|-----------|------|-----|
| **Language** | Python 3.12+, uv | Same as Suroor AI |
| **Script generation** | Claude Code (direct — $0) | Best writing quality, no API cost |
| **Research** | Claude Code + web search + document reading | Long context, factual, can read PDFs/books |
| **Fact-checking** | Claude Code multi-pass | Generate → verify sources → flag unsupported claims |
| **Voice synthesis** | Qwen3-TTS 1.7B | Best open-source long-form TTS with cloning |
| **Dialogue (if needed)** | Dia2 | Multi-speaker streaming TTS |
| **Audio processing** | pydub, librosa, ffmpeg | Proven audio tools |
| **Project management** | Same patterns as Suroor AI | TDD, CI, abstract interfaces |

---

## Next Steps

1. **User feedback on this plan** — refine scope, priorities, style preferences
2. **Brainstorm session** — detailed design using `/brainstorming` skill
3. **Prototype:** Generate 1 test episode script (London history, Dan Carlin style)
4. **Voice test:** Clone Dan Carlin voice with Qwen3-TTS, synthesize 2 minutes
5. **Evaluate:** Is the quality acceptable? What needs improvement?
