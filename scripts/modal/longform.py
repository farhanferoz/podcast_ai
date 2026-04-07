"""Fish S2 long-form test on Modal (A10G GPU, 24 GB dedicated VRAM).

v2: Sliding-window chunked generation to fix amplitude decay / prosodic flattening.
Changes from v1 (single-batch, chunk_length=5000):
  - chunk_length=200 (Fish S2 default, ~30-40 words per chunk)
  - Sliding window: keep only system + last 1 conversation turn (prevents context blow-up)
  - Per-chunk RMS normalization to -16 LUFS
  - 50ms Hann crossfade at chunk boundaries

Setup (one-time):
    pip install modal
    modal setup
    modal volume create fish-speech-data

Upload data:
    modal volume put fish-speech-data /home/ff235/dev/fish-speech/checkpoints/s2-pro-int8/ checkpoints/s2-pro-int8/
    modal volume put fish-speech-data /home/ff235/dev/podcast_ai/data/dan_carlin_ref/ data/dan_carlin_ref/
    modal volume put fish-speech-data /home/ff235/dev/podcast_ai/data/dan_carlin_training/train_icl.jsonl data/train_icl.jsonl
    modal volume put fish-speech-data /home/ff235/dev/podcast_ai/data/dan_carlin_training/style_labels.json data/style_labels.json

Run:
    cd /home/ff235/dev/podcast_ai
    modal run scripts/modal/longform.py                              # all 4 variants
    modal run scripts/modal/longform.py --variant calm_audio_tags    # single variant
    modal run --detach scripts/modal/longform.py                     # detached (survives terminal close)

Download results:
    modal volume get fish-speech-data output/chunked/ /home/ff235/dev/podcast_ai/output/longform_test_modal_chunked/
"""

from __future__ import annotations

import modal

# ---------------------------------------------------------------------------
# Volume: persistent storage for checkpoints, data, outputs
# ---------------------------------------------------------------------------
vol = modal.Volume.from_name("fish-speech-data", create_if_missing=True)

# ---------------------------------------------------------------------------
# Image: Fish Speech + dependencies
# ---------------------------------------------------------------------------
fish_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .apt_install("ffmpeg", "git", "build-essential", "sox")
    # Step 1: PyTorch (CUDA 12.8)
    .pip_install(
        "torch==2.8.0",
        "torchaudio==2.8.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    # Step 2: Core deps with pinned versions to avoid resolution hell
    .pip_install(
        "transformers==4.57.1",
        "hydra-core==1.3.2",
        "einops==0.8.1",
        "loguru==0.7.3",
        "pyrootutils==1.0.4",
        "soundfile==0.13.1",
        "numpy<2",
        "safetensors==0.5.3",
        "tiktoken==0.9.0",
        "einx[torch]==0.2.2",
        "loralib==0.1.2",
        "protobuf>=3.20.0,<6.0.0",
    )
    # Step 3: lightning + descript-audio-codec ecosystem
    .pip_install("lightning>=2.1.0", "pytorch_lightning")
    .pip_install("descript-audio-codec", "descript-audiotools", "argbind")
    # Step 4: Remaining Fish Speech runtime deps
    .pip_install(
        "click",
        "natsort",
        "resampy",
        "pydub",
        "ormsgpack",
        "cachetools",
        "zstandard",
        "rich",
    )
    # Step 5: Fish Speech from source (--no-deps to avoid re-resolving everything)
    .pip_install("git+https://github.com/fishaudio/fish-speech.git@main", extra_options="--no-deps")
    # pyrootutils needs a .project-root marker; place it at site-packages level
    .run_commands(
        "SITE=$(python -c 'import site; print(site.getsitepackages()[0])') && touch $SITE/.project-root"
    )
)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = modal.App("fish-speech-longform", image=fish_image)

# ---------------------------------------------------------------------------
# Constants (mirror test_longform.py but with Modal volume paths)
# ---------------------------------------------------------------------------
CHECKPOINT = "/vol/checkpoints/s2-pro-int8"
CODEC_PATH = f"{CHECKPOINT}/codec.pth"
OUTPUT_DIR = "/vol/output/chunked"

REFS = {
    "calm": {
        "path": "/vol/data/dan_carlin_ref/clip_56_200s_15s.wav",
        "text": (
            "all these sorts of little details help bring color to the story. "
            "They help us all relate to these people a little bit more. These are "
            "human touches that flesh out these historical figures. When you begin "
            "to get this sort of..."
        ),
    },
    "dramatic": {
        "path": "/vol/data/dan_carlin_ref/style_ref_dramatic.wav",
        "text": (
            "for it in a minute. He just couldn't do it. So I guess I'm saying "
            "that any of those guys, if you pluck them out of there time period, "
            "bring them in our time period and put them on trial, they're all Joseph."
        ),
    },
}

TRAIN_JSONL = "/vol/data/train_icl.jsonl"
STYLE_LABELS = "/vol/data/style_labels.json"
CHUNK_START, CHUNK_END = 105, 125

STYLE_TAG_MAP = {
    "NARRATIVE": "narrative",
    "DRAMATIC": "dramatic narration",
    "INTENSE": "intense, dramatic",
    "CALM": "calm, contemplative",
    "BUILDING": "building tension",
}

VARIANTS = [
    ("calm_audio_tags", "calm", "audio"),
    ("calm_text_tags", "calm", "text"),
    ("dramatic_audio_tags", "dramatic", "audio"),
    ("dramatic_text_tags", "dramatic", "text"),
]


def load_chunks() -> list[dict]:
    import json

    with open(TRAIN_JSONL) as f:
        all_lines = [json.loads(line) for line in f]
    with open(STYLE_LABELS) as f:
        styles = json.load(f)["labels"]
    chunks = []
    for idx in range(CHUNK_START, CHUNK_END + 1):
        item = all_lines[idx]
        key = f"podcast_ai/data/dan_carlin_training/chunks/chunk_{idx:04d}.wav"
        style = styles.get(key, {}).get("style", "NARRATIVE")
        chunks.append({"idx": idx, "text": item["text"], "style": style})
    return chunks


def build_tagged_text_audio(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        tag = STYLE_TAG_MAP.get(c["style"], "narrative")
        parts.append(f"[{tag}] {c['text']}")
    return " ".join(parts)


def build_tagged_text_text(chunks: list[dict]) -> str:
    """Text-based emotion tagging (pure Python, no GPU needed)."""
    # Inline the emotion tagger logic to avoid audio_commons dependency on Modal.
    # The EmotionTagger uses rule-based intensity scoring — no model needed.
    import re
    from dataclasses import dataclass

    INTENSITY_KEYWORDS = {
        "dramatic": [
            "war", "death", "kill", "destroy", "blood", "fire", "burn",
            "scream", "terror", "horror", "slaughter", "massacre", "battle",
            "storm", "thunder", "rage", "fury", "crash", "explode",
        ],
        "intense": [
            "fight", "struggle", "desperate", "chaos", "crisis", "collapse",
            "attack", "charge", "revolt", "rebellion", "siege", "conquer",
        ],
        "building": [
            "begin", "start", "approach", "gather", "prepare", "march",
            "advance", "rise", "grow", "mount", "tension", "waiting",
        ],
    }

    @dataclass
    class Segment:
        text: str
        tag: str

    def classify_sentence(sentence: str) -> str:
        lower = sentence.lower()
        # Check exclamation/question marks as intensity signals
        has_exclamation = "!" in sentence
        # Check keywords
        for tag in ["dramatic", "intense", "building"]:
            for kw in INTENSITY_KEYWORDS[tag]:
                if kw in lower:
                    return tag if not has_exclamation else "dramatic"
        if has_exclamation:
            return "intense"
        return "narrative"

    def split_sentences(text: str) -> list[str]:
        return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

    parts = []
    for c in chunks:
        sentences = split_sentences(c["text"])
        tagged_parts = []
        for sent in sentences:
            tag = classify_sentence(sent)
            tagged_parts.append(f"[{tag}] {sent}")
        parts.append(" ".join(tagged_parts))
    return " ".join(parts)


def generate_long_sliding(
    *,
    model,
    device,
    decode_one_token,
    text: str,
    num_samples: int = 1,
    max_new_tokens: int = 0,
    top_p: float = 0.8,
    top_k: int = 30,
    repetition_penalty: float = 1.1,
    temperature: float = 0.8,
    compile: bool = False,
    iterative_prompt: bool = True,
    chunk_length: int = 200,
    prompt_text=None,
    prompt_tokens=None,
    sliding_window_turns: int = 1,
):
    """Modified generate_long with sliding window context.

    Keeps only system message + last `sliding_window_turns` conversation turns
    instead of accumulating full history. This prevents exposure-bias-driven
    amplitude decay and prosodic flattening in long-form generation.
    """
    import re
    import time
    from copy import deepcopy
    from dataclasses import dataclass

    import torch
    from loguru import logger

    from fish_speech.conversation import (
        Conversation,
        Message,
        TextPart,
        VQPart,
    )
    from fish_speech.models.text2semantic.inference import (
        GenerateResponse,
        generate,
        group_turns_into_batches,
        split_text_by_speaker,
    )

    assert 0 < top_p <= 1
    assert 0 < temperature < 2

    use_prompt = bool(prompt_text) and bool(prompt_tokens)
    if use_prompt and isinstance(prompt_text, str):
        prompt_text = [prompt_text]
        prompt_tokens = [prompt_tokens]

    if use_prompt:
        assert len(prompt_text) == len(prompt_tokens)

    if prompt_tokens:
        prompt_tokens = [i.cpu() for i in prompt_tokens]

    model_size = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tokenizer = model.tokenizer
    max_length = model.config.max_seq_len

    # Build base conversation with system message
    base_conversation = Conversation()

    if use_prompt:
        tagged_prompt_text = []
        for i, t in enumerate(prompt_text):
            if not re.search(r"<\|speaker:\d+\|>", t):
                tagged_prompt_text.append(f"<|speaker:{i}|>{t}")
            else:
                tagged_prompt_text.append(t)

        system_parts = [
            TextPart(
                text="convert the provided text to speech reference to the following:\n\nText:\n",
                cal_loss=False,
            ),
        ]
        reference_text = "\n".join(tagged_prompt_text)
        system_parts.append(TextPart(text=reference_text, cal_loss=False))
        system_parts.append(TextPart(text="\n\nSpeech:\n", cal_loss=False))
        all_codes = torch.cat([c for c in prompt_tokens], dim=1)
        system_parts.append(VQPart(codes=all_codes, cal_loss=False))
    else:
        system_parts = [
            TextPart(text="convert the provided text to speech", cal_loss=False)
        ]

    base_conversation.append(
        Message(
            role="system",
            parts=system_parts,
            cal_loss=False,
            add_im_start=True,
            add_im_end=True,
        )
    )

    # Split text into batches.
    # Upstream split_text_by_speaker only splits on <|speaker:N|> tags.
    # For single-speaker text this produces 1 giant turn, so we must also
    # split within a turn at sentence boundaries to honour chunk_length.
    turns = split_text_by_speaker(text)
    if turns:
        batches = group_turns_into_batches(
            turns, max_speakers=5, max_bytes=chunk_length
        )
    else:
        batches = [text]

    # If we still have oversized batches (single speaker), split at sentence
    # boundaries so each batch is <= chunk_length bytes.
    final_batches = []
    for batch in batches:
        batch_bytes = len(batch.encode("utf-8"))
        if batch_bytes <= chunk_length:
            final_batches.append(batch)
            continue

        # Extract speaker tag prefix if present
        speaker_tag = ""
        remaining = batch
        m = re.match(r"(<\|speaker:\d+\|>)", batch)
        if m:
            speaker_tag = m.group(1)
            remaining = batch[m.end():]

        # Split at sentence boundaries (., !, ?)
        sentences = re.split(r'(?<=[.!?])\s+', remaining)
        current_chunk = speaker_tag
        current_bytes = len(speaker_tag.encode("utf-8"))

        for sent in sentences:
            sent_bytes = len(sent.encode("utf-8"))
            # +1 for the space separator
            if current_bytes + sent_bytes + 1 > chunk_length and current_chunk != speaker_tag:
                final_batches.append(current_chunk.strip())
                current_chunk = speaker_tag + sent
                current_bytes = len(speaker_tag.encode("utf-8")) + sent_bytes
            else:
                sep = " " if current_chunk != speaker_tag else ""
                current_chunk += sep + sent
                current_bytes += sent_bytes + len(sep.encode("utf-8"))

        if current_chunk.strip() and current_chunk.strip() != speaker_tag:
            final_batches.append(current_chunk.strip())

    batches = final_batches
    logger.info(
        f"Split into {len(turns)} turns → {len(batches)} batches "
        f"(chunk_length={chunk_length} bytes)"
    )
    for i, b in enumerate(batches):
        logger.info(f"  Batch {i}: {len(b.encode('utf-8'))} bytes")

    for sample_idx in range(num_samples):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        conversation = deepcopy(base_conversation)

        for batch_idx, batch_text in enumerate(batches):
            logger.info(
                f"--- Sample {sample_idx}, Batch {batch_idx}/{len(batches)-1} "
                f"({len(batch_text.encode('utf-8'))} bytes) ---"
            )

            # === SLIDING WINDOW: trim to system + last N turns ===
            # Each turn = 2 messages (user + assistant).
            # conversation.messages[0] is always the system message.
            num_non_system = len(conversation.messages) - 1
            max_history_msgs = sliding_window_turns * 2  # user + assistant per turn
            if num_non_system > max_history_msgs:
                trim_count = num_non_system - max_history_msgs
                conversation.messages = (
                    [conversation.messages[0]]  # system
                    + conversation.messages[1 + trim_count:]  # keep last N turns
                )
                logger.info(
                    f"Sliding window: trimmed {trim_count} messages, "
                    f"keeping system + {len(conversation.messages)-1} history msgs"
                )

            # Add user message for this batch
            conversation.append(
                Message(
                    role="user",
                    parts=[TextPart(text=batch_text, cal_loss=False)],
                    cal_loss=False,
                    add_im_start=True,
                    add_im_end=True,
                )
            )

            # Deep copy for generation
            conversation_gen = deepcopy(conversation)
            conversation_gen.append(
                Message(
                    role="assistant",
                    parts=[],
                    cal_loss=False,
                    modality="voice",
                    add_im_start=True,
                    add_im_end=False,
                )
            )

            encoded, audio_masks, audio_parts = conversation_gen.encode_for_inference(
                tokenizer, num_codebooks=model.config.num_codebooks
            )

            logger.info(f"Encoded prompt shape: {encoded.shape}")

            if encoded.size(1) > max_length - 2048:
                logger.warning(
                    f"Prompt too long even after sliding window: "
                    f"{encoded.size(1)} > {max_length - 2048}. Skipping batch."
                )
                continue

            encoded = encoded.to(device=device)
            prompt_length = encoded.size(1)

            y = generate(
                model=model,
                prompt=encoded,
                max_new_tokens=max_new_tokens,
                audio_masks=audio_masks,
                audio_parts=audio_parts,
                decode_one_token=decode_one_token,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            t_batch = time.perf_counter() - t0
            tokens_generated = y.size(1) - prompt_length
            tokens_sec = tokens_generated / t_batch if t_batch > 0 else 0
            logger.info(
                f"Batch {batch_idx}: Generated {tokens_generated} tokens in "
                f"{t_batch:.02f}s, {tokens_sec:.02f} tok/s"
            )

            # Extract generated codes
            codes = y[1:, prompt_length:-1].clone()
            assert (codes >= 0).all(), f"Negative code found: {codes}"

            # Add assistant response to conversation (will be trimmed by sliding window)
            conversation.append(
                Message(
                    role="assistant",
                    parts=[VQPart(codes=codes.cpu(), cal_loss=False)],
                    cal_loss=False,
                    modality="voice",
                    add_im_start=True,
                    add_im_end=True,
                )
            )

            yield GenerateResponse(action="sample", codes=codes, text=batch_text)

            del y, encoded
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if torch.cuda.is_available():
            logger.info(
                f"GPU Memory used: {torch.cuda.max_memory_reserved() / 1e9:.02f} GB"
            )

        yield GenerateResponse(action="next")


def normalize_chunk_lufs(audio_np, sr: int, target_lufs: float = -16.0):
    """Normalize a chunk to target LUFS using RMS approximation.

    True LUFS requires K-weighting + gating, but for speech RMS is a close
    proxy. LUFS ≈ 20*log10(RMS) - 0.691 for speech content.
    """
    import numpy as np

    rms = np.sqrt(np.mean(audio_np ** 2))
    if rms < 1e-8:
        return audio_np  # silence, don't amplify noise

    current_lufs_approx = 20 * np.log10(rms) - 0.691
    gain_db = target_lufs - current_lufs_approx
    gain_linear = 10 ** (gain_db / 20)

    # Clamp gain to avoid extreme amplification of quiet chunks
    gain_linear = min(gain_linear, 10.0)  # max +20 dB

    return audio_np * gain_linear


def crossfade_chunks(chunks: list, sr: int, crossfade_ms: float = 50.0):
    """Concatenate audio chunks with Hann crossfade at boundaries."""
    import numpy as np

    if not chunks:
        return np.array([], dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0]

    crossfade_samples = int(sr * crossfade_ms / 1000)
    fade_in = np.hanning(2 * crossfade_samples)[:crossfade_samples]
    fade_out = np.hanning(2 * crossfade_samples)[crossfade_samples:]

    result = chunks[0].copy()
    for i in range(1, len(chunks)):
        chunk = chunks[i]
        if len(result) < crossfade_samples or len(chunk) < crossfade_samples:
            # Chunk too short for crossfade, just concatenate
            result = np.concatenate([result, chunk])
            continue

        # Apply fade-out to end of result, fade-in to start of next chunk
        overlap_out = result[-crossfade_samples:] * fade_out
        overlap_in = chunk[:crossfade_samples] * fade_in
        overlap = overlap_out + overlap_in

        result = np.concatenate([
            result[:-crossfade_samples],
            overlap,
            chunk[crossfade_samples:],
        ])

    return result


@app.function(
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=5400,  # 90 minutes
)
def run_variant(variant_name: str, ref_name: str, tag_mode: str) -> dict:
    """Run a single variant on A10G GPU."""
    import gc
    import os
    import time
    from pathlib import Path

    import numpy as np
    import soundfile as sf
    import torch

    # --- Fail-early: verify everything before burning GPU time ---
    print("=== PRE-FLIGHT CHECKS ===")

    # 1. CUDA
    assert torch.cuda.is_available(), "FATAL: No CUDA device"
    gpu_name = torch.cuda.get_device_name(0)
    vram_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  GPU: {gpu_name} ({vram_total:.1f} GB)")
    assert vram_total >= 20, f"FATAL: Need >=20 GB VRAM, got {vram_total:.1f}"

    # 2. Volume files
    required_files = [
        CHECKPOINT + "/config.json",
        CODEC_PATH,
        REFS[ref_name]["path"],
        TRAIN_JSONL,
        STYLE_LABELS,
    ]
    for f in required_files:
        assert os.path.exists(f), f"FATAL: Missing file on volume: {f}"
    print(f"  All {len(required_files)} required files present on volume")

    # 3. Fish Speech importable
    from fish_speech.models.text2semantic.inference import generate_long
    from fish_speech.models.dac.inference import load_model as load_decoder_model
    print("  Fish Speech imports OK")

    print("=== PRE-FLIGHT PASSED ===\n")
    import torchaudio

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{variant_name}.wav"

    if out_path.exists():
        data, file_sr = sf.read(str(out_path))
        return {"status": "cached", "variant": variant_name, "duration": len(data) / file_sr}

    device = "cuda"
    precision = torch.bfloat16

    print(f"\n{'='*60}")
    print(f"  Variant: {variant_name}")
    print(f"  Ref clip: {ref_name}")
    print(f"  Tags: {tag_mode}")
    print(f"{'='*60}")

    # Build tagged text
    chunks = load_chunks()
    if tag_mode == "audio":
        text = build_tagged_text_audio(chunks)
    else:
        text = build_tagged_text_text(chunks)
    print(f"  Text: {len(text)} chars ({len(text.encode())} bytes)")
    print(f"  Preview: {text[:150]}...")

    print("  Loading LLM...")
    t0 = time.time()
    # Upstream init_model doesn't pass max_length, so we call from_pretrained
    # directly with max_length=6144 to avoid a 32768² causal mask (~2 GB).
    from fish_speech.models.text2semantic.llama import DualARTransformer
    from fish_speech.models.text2semantic.inference import decode_one_token_ar
    model = DualARTransformer.from_pretrained(
        CHECKPOINT, load_weights=True, max_length=6144
    )
    model = model.to(device=device, dtype=precision).eval()
    decode_one_token = decode_one_token_ar

    with torch.device(device):
        model.setup_caches(max_batch_size=1, max_seq_len=6144, dtype=precision)
    model._cache_setup_done = True
    print(f"  LLM loaded in {time.time() - t0:.0f}s")
    print(f"  VRAM after LLM: {torch.cuda.memory_allocated()/1024**3:.1f} GB")

    # Encode reference on CPU first (DAC encoder uses ~11 GB intermediates,
    # which would OOM the A10G if done on GPU alongside the LLM).
    print("  Loading DAC decoder on CPU for ref encoding...")
    decoder_cpu = load_decoder_model(
        config_name="modded_dac_vq",
        checkpoint_path=CODEC_PATH,
        device="cpu",
    )
    ref_info = REFS[ref_name]
    sr = decoder_cpu.spec_transform.sample_rate if hasattr(decoder_cpu, "spec_transform") else decoder_cpu.sample_rate
    audio, orig_sr = torchaudio.load(ref_info["path"])
    if orig_sr != sr:
        audio = torchaudio.functional.resample(audio, orig_sr, sr)
    audio = audio[:1].unsqueeze(0)  # CPU
    audio_lengths = torch.tensor([audio.shape[2]], dtype=torch.long)
    with torch.inference_mode():
        ref_tokens = decoder_cpu.encode(audio, audio_lengths)[0][0]
    print(f"  Ref encoded on CPU: {ref_tokens.shape}")
    del audio, audio_lengths
    gc.collect()

    # Keep DAC on CPU — both encode and decode OOM on GPU alongside the LLM.
    # DAC stays on CPU for the final audio decode step too.
    decoder = decoder_cpu  # reuse the CPU decoder (don't delete it above)
    print(f"  DAC stays on CPU. VRAM for generation: {torch.cuda.memory_allocated()/1024**3:.1f} GB")
    print(f"  VRAM remaining: {vram_total - torch.cuda.memory_allocated()/1024**3:.1f} GB")

    # Generate with sliding-window chunked generation
    print(f"  Generating with chunk_length=200, sliding_window_turns=1...")
    t0 = time.time()
    results = list(generate_long_sliding(
        model=model,
        device=device,
        decode_one_token=decode_one_token,
        text=f"<|speaker:0|>{text}",
        num_samples=1,
        max_new_tokens=0,
        top_p=0.8,
        top_k=30,
        repetition_penalty=1.1,
        temperature=0.8,
        compile=False,
        iterative_prompt=True,
        chunk_length=200,
        prompt_text=[f"<|speaker:0|>{ref_info['text']}"],
        prompt_tokens=[ref_tokens],
        sliding_window_turns=1,
    ))
    elapsed = time.time() - t0

    # Decode each chunk on CPU, normalize per-chunk, then crossfade-stitch
    print(f"  Decoding + normalizing {sum(1 for r in results if r.codes is not None)} chunks on CPU...")
    audio_chunks = []
    for r in results:
        if r.action == "next":
            continue
        if r.codes is not None:
            with torch.inference_mode():
                codes_cpu = r.codes.cpu() if r.codes.is_cuda else r.codes
                segment = decoder.from_indices(codes_cpu[None])[0].squeeze()
            chunk_np = segment.float().numpy()
            # Per-chunk RMS normalization to -16 LUFS
            chunk_np = normalize_chunk_lufs(chunk_np, sr, target_lufs=-16.0)
            audio_chunks.append(chunk_np)

    if not audio_chunks:
        return {"status": "failed", "variant": variant_name, "error": "no audio generated"}

    print(f"  Crossfade-stitching {len(audio_chunks)} chunks (50ms Hann)...")
    full_audio = crossfade_chunks(audio_chunks, sr, crossfade_ms=50.0)
    sf.write(str(out_path), full_audio, sr)
    duration = len(full_audio) / sr

    # Persist to volume
    vol.commit()

    print(f"\n  Output:   {out_path}")
    print(f"  Duration: {duration:.1f}s")
    print(f"  Gen time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"  RTF:      {elapsed/duration:.1f}x")
    print(f"  Peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.1f} GB")

    return {
        "status": "ok",
        "variant": variant_name,
        "duration": round(duration, 1),
        "gen_time": round(elapsed, 1),
        "rtf": round(elapsed / duration, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 1),
    }


@app.function(
    volumes={"/vol": vol},
    timeout=120,
    # No GPU — this is a cheap validation step
)
def preflight() -> dict:
    """Validate volume contents and imports without GPU (costs nothing)."""
    import os

    print("=== PREFLIGHT (no GPU) ===")
    required = {
        "checkpoint config": CHECKPOINT + "/config.json",
        "codec": CODEC_PATH,
        "ref calm": REFS["calm"]["path"],
        "ref dramatic": REFS["dramatic"]["path"],
        "train JSONL": TRAIN_JSONL,
        "style labels": STYLE_LABELS,
    }
    missing = []
    for name, path in required.items():
        exists = os.path.exists(path)
        status = "OK" if exists else "MISSING"
        print(f"  {name}: {path} [{status}]")
        if not exists:
            missing.append(path)

    # Check checkpoint files specifically
    ckpt_dir = CHECKPOINT
    if os.path.isdir(ckpt_dir):
        files = os.listdir(ckpt_dir)
        total_mb = sum(os.path.getsize(os.path.join(ckpt_dir, f)) for f in files) / 1024**2
        print(f"  Checkpoint: {len(files)} files, {total_mb:.0f} MB")
    else:
        print(f"  Checkpoint dir missing: {ckpt_dir}")
        missing.append(ckpt_dir)

    # Check imports
    try:
        from fish_speech.models.text2semantic.inference import generate_long
        from fish_speech.models.dac.inference import load_model
        from fish_speech.conversation import Conversation, Message, TextPart, VQPart
        print("  Fish Speech imports: OK")
    except Exception as e:
        print(f"  Fish Speech imports: FAILED - {e}")
        return {"status": "failed", "error": f"import error: {e}", "missing": missing}

    if missing:
        return {"status": "failed", "missing": missing}

    print("=== PREFLIGHT PASSED ===")
    return {"status": "ok", "checkpoint_mb": round(total_mb)}


@app.local_entrypoint()
def main(variant: str = None, check: bool = False):
    """Run longform test variants on Modal A10G.

    Args:
        variant: Run a single variant (e.g. calm_audio_tags). Omit for all 4.
        check: Run preflight validation only (no GPU, no cost).
    """
    if check:
        result = preflight.remote()
        print(f"\nPreflight result: {result}")
        if result["status"] != "ok":
            print("FIX THE ABOVE BEFORE RUNNING GPU JOBS")
        return

    if variant:
        for vname, rname, tmode in VARIANTS:
            if vname == variant:
                result = run_variant.remote(vname, rname, tmode)
                print(f"\nResult: {result}")
                return
        print(f"Unknown variant: {variant}")
        print(f"Available: {[v[0] for v in VARIANTS]}")
        return

    # All variants sequentially
    print(f"Running {len(VARIANTS)} variants on Modal A10G\n")
    for vname, rname, tmode in VARIANTS:
        print(f"--- {vname} ---")
        result = run_variant.remote(vname, rname, tmode)
        print(f"  Result: {result}\n")
        if result.get("status") == "failed":
            print("STOPPING: variant failed. Fix before continuing.")
            return

    print("\nDone. Download results with:")
    print("  modal volume get fish-speech-data output/chunked/ ./output/longform_test_modal_chunked/")
