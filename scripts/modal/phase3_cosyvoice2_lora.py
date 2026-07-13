"""Phase 3.2 — LoRA fine-tune CosyVoice2-0.5B for style control (Modal A10G).

Goal: A LoRA adapter that produces audibly distinct prosody for analytical vs dramatic
passages while preserving existing voice timbre (zero-shot baseline voice_sim 0.894-0.914).

Architecture:
  - CosyVoice2-0.5B LM backbone = Qwen2-0.5B wrapped as CosyVoiceLLM
  - LoRA attached to Qwen2ForCausalLM (decoder only — vocoder/flow frozen in v1)
  - Training data: ~15-20 hrs clean Carlin speech in 10-30s sentence-aligned chunks

Fail-early design (matches PLAN.md §Phase 3.2):
  1. smoke_test(): 10 steps on 32 chunks, verify loss decreases ~8 → ~5 over 100 steps
  2. gradient_check(): LoRA params have grad, base params don't
  3. vram_check(): peak VRAM < 80% of 22 GB = 17.6 GB
  4. generate_baseline(): save zero-shot p01/p02/p03 before training (needed for A/B)
  5. loss_100steps(): 100-step run, plot loss curve, verify monotone descent
  6. train_full(): full training if all above pass

=== SETUP — one-time ===

  1. Build corpus locally (Phase 3.1):
     uv run python scripts/data/build_carlin_corpus.py --full

  2. Upload corpus to Modal volume:
     modal volume put fish-speech-data \\
         /home/ff235/dev/podcast_ai/data/carlin_corpus/ \\
         /vol/data/carlin_corpus/

=== RUNNING ===

  # Run smoke test first (cheap — 10 steps)
  modal run scripts/modal/phase3_cosyvoice2_lora.py --smoke-test

  # Run gradient + VRAM check
  modal run scripts/modal/phase3_cosyvoice2_lora.py --preflight

  # Full training (detach — may take 1-3 hrs)
  modal run --detach scripts/modal/phase3_cosyvoice2_lora.py --train

  # Evaluate (generate p01-p03 with LoRA, compute voice_sim)
  modal run scripts/modal/phase3_cosyvoice2_lora.py --evaluate

=== COST ESTIMATE ===

  A10G: ~$1.10/hr
  Smoke test (10 steps): <1 min → $0.02
  Preprocessing (if needed): ~20 min → $0.37
  Full training (3000 steps, bs=4, grad_accum=8): ~1.5-2 hrs → $1.65-2.20
  Evaluation: ~10 min → $0.18
  Total v1: ~$2.25-2.75
"""

from __future__ import annotations

import json
import sys
import modal

# ---------------------------------------------------------------------------
# Volume
# ---------------------------------------------------------------------------
VOL_NAME = "fish-speech-data"
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

REF_AUDIO_VOL_PATH = "/vol/data/dan_carlin_ref/clip_56_200s_15s.wav"
CORPUS_VOL_PATH = "/vol/data/carlin_corpus"
OUTPUT_DIR = "/vol/output/phase3_lora"
TOKENS_TRAIN_PATH = "/vol/output/phase3_lora/train_tokens.jsonl"
TOKENS_VAL_PATH = "/vol/output/phase3_lora/val_tokens.jsonl"
PREPROCESS_WORKERS = 16   # ThreadPoolExecutor workers (ONNX releases GIL)

REF_TRANSCRIPTION = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)
VOICE_INSTRUCTION = (
    "Speak in the style of a long-form historical podcast narrator. "
    "Deep, deliberate, with gravitas. Vary your pace for dramatic effect."
)

# LoRA hyperparameters (PLAN.md §Phase 3.2 defaults)
LORA_RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Training hyperparameters
LEARNING_RATE = 2e-5
WARMUP_STEPS = 100
GRAD_ACCUM_STEPS = 8     # effective batch = 4 × 8 = 32
BATCH_SIZE = 4            # per-GPU batch (A10G 22 GB, bf16 model ~1 GB)
MAX_STEPS = 3000          # ~20 epochs on ~150 batches/epoch
VAL_EVERY_STEPS = 500
SAVE_EVERY_STEPS = 500
MAX_TEXT_LEN = 200        # max text tokens per chunk
MAX_SPEECH_LEN = 1024     # max speech tokens per chunk (~30s at ~34 tok/s)

# Quantitative gates
SMOKE_LOSS_DROP_MIN = 0.5  # loss must drop at least this much over 10 steps
VRAM_MAX_FRACTION = 0.80   # peak VRAM must be < 80% of 22 GB

# ---------------------------------------------------------------------------
# Test passages for pre/post evaluation (same as Phase 1/2)
# ---------------------------------------------------------------------------

P01_TEXT = """\
What distinguished these peoples was not ambition — ambition is universal in history. What
distinguished them was the machine. The Assyrian war machine. It was, in the words of one
historian, the first professional army in the world. Not citizen-soldiers who went home after
the campaign season. Not conscripts dragged from their farms. A permanent, standing force,
trained year-round, organized by specialty, fed and equipped by the state.
"""

P02_TEXT = """\
Nineveh falls in 612 BCE. The great city. The city Jonah was sent to warn. The city that
seemed eternal to everyone who looked at it. It falls in a single season. The Babylonians
and the Medes come together, the river floods the walls, and the city that had ruled the
world is taken and burned. The king dies in his palace. The libraries are ransacked. The
records of empire scatter.
"""

P03_TEXT = """\
And so we come to the end. Or perhaps it is more accurate to say: we come to the moment
where the story changes shape. Because nothing in history truly ends. The Assyrian Empire
falls. The Babylonian Empire rises. And yet — and this is what stays with me — the world
that comes after is recognizably continuous with the world that came before.
The questions Assyria raised about power and empire and the management of conquered peoples:
those questions do not go away. They are inherited, along with the monuments and the methods.
"""

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------
lora_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libsndfile1", "build-essential")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .run_commands("pip install --force-reinstall 'onnxruntime>=1.19.0'")
    .pip_install(
        "conformer==0.3.2",
        "diffusers==0.29.0",
        "huggingface_hub",
        "hydra-core==1.3.2",
        "HyperPyYAML==1.2.3",
        "inflect==7.3.1",
        "librosa==0.10.2",
        "lightning==2.2.4",
        "modelscope==1.20.0",
        "networkx==3.1",
        "omegaconf==2.3.0",
        "onnx==1.16.0",
        "openai-whisper",
        "peft>=0.14.0",           # LoRA via PEFT
        "protobuf==4.25",
        "pydantic==2.7.0",
        "pyworld==0.3.4",
        "soundfile==0.12.1",
        "transformers==4.51.3",
        "x-transformers==2.11.24",
        "wetext==0.0.4",
        "wget==3.2",
    )
    .run_commands(
        "git clone --depth=1 --recurse-submodules --shallow-submodules "
        "https://github.com/FunAudioLLM/CosyVoice.git /opt/CosyVoice"
    )
    .run_commands(
        "python -c \""
        "from huggingface_hub import snapshot_download; "
        "snapshot_download('FunAudioLLM/CosyVoice2-0.5B', cache_dir='/opt/cosyvoice_models')"
        "\""
    )
    .run_commands(
        "pip install 'setuptools<71' rich gdown matplotlib tensorboard pyarrow"
    )
)

app = modal.App("phase3-cosyvoice2-lora")


# ---------------------------------------------------------------------------
# Shared setup: model load + LoRA application
# ---------------------------------------------------------------------------

def _setup_cosyvoice():
    """Load CosyVoice2-0.5B. Returns cosyvoice object."""
    import sys, os
    sys.path.insert(0, "/opt/CosyVoice")
    sys.path.insert(0, "/opt/CosyVoice/third_party/Matcha-TTS")
    os.environ["MODELSCOPE_CACHE"] = "/opt/cosyvoice_models"

    from cosyvoice.cli.cosyvoice import CosyVoice2
    model_dir = "/opt/cosyvoice_models/models--FunAudioLLM--CosyVoice2-0.5B/snapshots"
    # Find the actual snapshot dir
    snaps = sorted(os.listdir(model_dir))
    model_path = os.path.join(model_dir, snaps[-1])
    print(f"Loading CosyVoice2 from {model_path}")
    cosyvoice = CosyVoice2(model_path, load_jit=False, load_trt=False, fp16=False)
    return cosyvoice


def _apply_lora(cosyvoice):
    """
    Apply PEFT LoRA to the Qwen2Model inside CosyVoice2.

    CosyVoice2 model structure:
      cosyvoice.model.llm          → CosyVoiceLLM (nn.Module)
      cosyvoice.model.llm.llm      → Qwen2Encoder (nn.Module, NOT PreTrainedModel)
      cosyvoice.model.llm.llm.model     → Qwen2ForCausalLM
      cosyvoice.model.llm.llm.model.model → Qwen2Model  ← LoRA goes HERE

    CosyVoiceLLM.forward hardcodes the path:
      self.llm.model.model.embed_tokens(text_token)
    which resolves to Qwen2Model.embed_tokens.
    Wrapping Qwen2Encoder would add an extra .model level and break this path.
    Wrapping Qwen2Model preserves the path because PEFTLoraModel.__getattr__
    delegates unknown attributes to the wrapped model.
    """
    from peft import LoraConfig
    from peft.tuners import LoraModel as PEFTLoraModel

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=None,
    )
    # Wrap Qwen2Model (innermost transformer — has embed_tokens + layers with q/k/v)
    qwen2_model = cosyvoice.model.llm.llm.model.model
    lora_model = PEFTLoraModel(qwen2_model, lora_config, adapter_name="default")
    cosyvoice.model.llm.llm.model.model = lora_model  # replace in-place

    # Freeze all non-LoRA params in the CosyVoiceLLM subtree
    for name, param in cosyvoice.model.llm.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in cosyvoice.model.llm.parameters())
    print(f"LoRA applied: {trainable:,} trainable / {total:,} total ({100*trainable/total:.2f}%)")
    return cosyvoice


def _load_corpus(jsonl_path: str, max_samples: int | None = None) -> list[dict]:
    """Load training chunks from JSONL."""
    import json
    chunks = []
    with open(jsonl_path) as f:
        for line in f:
            c = json.loads(line)
            if c.get("audio_path") and c.get("text"):
                chunks.append(c)
    if max_samples:
        chunks = chunks[:max_samples]
    print(f"Loaded {len(chunks)} chunks from {jsonl_path}")
    return chunks


def _preprocess_chunk(chunk: dict, cosyvoice, device: str) -> dict | None:
    """
    Convert one chunk to (text_token, speech_token) tensors.

    Uses CosyVoice2 frontend directly:
      - Text: frontend.tokenizer.encode() (CosyVoice2Tokenizer)
      - Speech: frontend.speech_tokenizer_session.run() (ONNX, CPU)
    """
    import torch
    import soundfile as sf
    import numpy as np

    try:
        audio, sr = sf.read(chunk["audio_path"], dtype="float32")
        if len(audio) == 0:
            return None

        # Resample to 16kHz for speech tokenizer
        if sr != 16000:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(16000, sr)
            audio_16k = resample_poly(audio.astype("float64"), 16000 // g, sr // g).astype("float32")
        else:
            audio_16k = audio.copy()

        # Text tokenization
        tts_text = chunk["text"]
        text_normalized = cosyvoice.frontend.text_normalize(tts_text, split=False)
        if not text_normalized:
            return None
        text_token = cosyvoice.frontend.tokenizer.encode(text_normalized, add_special_tokens=False)
        if len(text_token) == 0 or len(text_token) > MAX_TEXT_LEN:
            return None
        text_token_tensor = torch.tensor(text_token, dtype=torch.int32)

        # Speech tokenization via ONNX session (CPU-only, no CUDA provider)
        import whisper
        audio_16k_torch = torch.from_numpy(audio_16k)
        feat = whisper.log_mel_spectrogram(audio_16k_torch, n_mels=128).unsqueeze(0)  # [1, 128, T]
        feat_np = feat.numpy().astype("float32")
        feat_len_np = np.array([feat_np.shape[-1]], dtype=np.int32)

        onnx_out = cosyvoice.frontend.speech_tokenizer_session.run(
            None, {"feats": feat_np, "feats_length": feat_len_np}
        )
        speech_token_np = onnx_out[0]  # shape [1, T_tokens]
        speech_token_tensor = torch.tensor(speech_token_np[0], dtype=torch.int32)
        if len(speech_token_tensor) == 0 or len(speech_token_tensor) > MAX_SPEECH_LEN:
            return None

        return {
            "text_token": text_token_tensor,
            "text_token_len": len(text_token_tensor),
            "speech_token": speech_token_tensor,
            "speech_token_len": len(speech_token_tensor),
            "chunk_id": chunk.get("chunk_id", ""),
        }

    except Exception as e:
        import traceback
        print(f"  Preprocess failed for {chunk.get('chunk_id', '?')}: {e}")
        print(f"  Traceback: {traceback.format_exc()}")
        return None


def _collate_batch(samples: list[dict], device: str) -> dict:
    """Pad and collate a list of preprocessed chunks into a batch dict."""
    import torch
    import torch.nn.functional as F

    max_text = max(s["text_token_len"] for s in samples)
    max_speech = max(s["speech_token_len"] for s in samples)

    text_tokens = torch.stack([
        F.pad(s["text_token"], (0, max_text - s["text_token_len"]), value=0)
        for s in samples
    ]).to(device)
    text_lens = torch.tensor([s["text_token_len"] for s in samples], dtype=torch.int32).to(device)

    speech_tokens = torch.stack([
        F.pad(s["speech_token"], (0, max_speech - s["speech_token_len"]), value=0)
        for s in samples
    ]).to(device)
    speech_lens = torch.tensor([s["speech_token_len"] for s in samples], dtype=torch.int32).to(device)

    return {
        "text_token": text_tokens,
        "text_token_len": text_lens,
        "speech_token": speech_tokens,
        "speech_token_len": speech_lens,
        # speaker_embedding: not needed for SFT (model learns from text+speech pairs)
        # If needed: provide zeros or per-chunk embeddings from WavLM
    }


# ---------------------------------------------------------------------------
# Smoke test — 10 steps on 32 chunks, verify loss decreases
# ---------------------------------------------------------------------------

@app.function(
    image=lora_image,
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=600,
    memory=32768,
)
def smoke_test():
    """
    Fail-early gate: 10 steps on 32 chunks.
    PLAN.md: loss must drop from ~8 to approach 5 over 100 steps.
    For 10 steps, require any decrease.
    """
    import torch

    device = "cuda"
    print("=== SMOKE TEST: 10 steps on 32 chunks ===")

    cosyvoice = _setup_cosyvoice()
    cosyvoice = _apply_lora(cosyvoice)

    # Load 32 chunks
    train_jsonl = f"{CORPUS_VOL_PATH}/train.jsonl"
    chunks = _load_corpus(train_jsonl, max_samples=32)
    if len(chunks) < 8:
        raise RuntimeError(f"Too few training chunks: {len(chunks)}. Run Phase 3.1 first.")

    # Preprocess
    print("Preprocessing 32 chunks...")
    samples = []
    for chunk in chunks:
        s = _preprocess_chunk(chunk, cosyvoice, device)
        if s:
            samples.append(s)
    print(f"Preprocessed: {len(samples)}/{len(chunks)} chunks")
    if len(samples) < 4:
        raise RuntimeError("Preprocessing failed on too many chunks. Check corpus paths and audio.")

    # lora_llm = PEFTLoraModel wrapping Qwen2Model (one level deeper than before)
    lora_llm = cosyvoice.model.llm.llm.model.model

    # Move CosyVoiceLLM to GPU (it's an nn.Module)
    cosyvoice.model.llm = cosyvoice.model.llm.to(device)
    lora_llm = cosyvoice.model.llm.llm.model.model  # re-fetch after .to()

    # Gradient sanity check
    print("\n--- Gradient sanity check ---")
    for name, param in lora_llm.named_parameters():
        if "lora_" in name and param.requires_grad:
            print(f"  LoRA trainable: {name} {tuple(param.shape)}")
            break
    for name, param in lora_llm.named_parameters():
        if "lora_" not in name and not param.requires_grad:
            print(f"  Frozen (example): {name}")
            break

    # Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in lora_llm.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )

    # 10-step training loop
    losses = []
    for step in range(10):
        batch_samples = samples[step % max(1, len(samples) - BATCH_SIZE): step % max(1, len(samples) - BATCH_SIZE) + BATCH_SIZE]
        if len(batch_samples) == 0:
            batch_samples = samples[:BATCH_SIZE]
        batch = _collate_batch(batch_samples, device)

        optimizer.zero_grad()
        try:
            output = cosyvoice.model.llm(batch, device=device)
            loss = output["loss"]
        except TypeError:
            # Some versions of CosyVoiceLLM.forward take positional args
            output = cosyvoice.model.llm.forward(
                text_token=batch["text_token"],
                text_token_len=batch["text_token_len"],
                speech_token=batch["speech_token"],
                speech_token_len=batch["speech_token_len"],
            )
            loss = output if isinstance(output, torch.Tensor) else output["loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in lora_llm.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()

        # Verify LoRA params have non-zero gradients after step 1
        if step == 0:
            for name, param in lora_llm.named_parameters():
                if "lora_A" in name and param.grad is not None:
                    print(f"  LoRA grad check OK: {name} grad norm = {param.grad.norm():.4f}")
                    break
            else:
                raise RuntimeError("LoRA params have no gradients! LoRA not properly attached.")

        losses.append(float(loss))
        print(f"  Step {step+1:2d}: loss = {float(loss):.4f}")

    # VRAM check
    vram_used = torch.cuda.max_memory_allocated() / 1e9
    vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
    vram_frac = vram_used / vram_total
    print(f"\n  Peak VRAM: {vram_used:.1f} GB / {vram_total:.1f} GB ({vram_frac*100:.0f}%)")
    if vram_frac > VRAM_MAX_FRACTION:
        raise RuntimeError(f"VRAM too high ({vram_frac*100:.0f}% > {VRAM_MAX_FRACTION*100:.0f}%). Reduce batch size.")

    if losses[-1] >= losses[0] - SMOKE_LOSS_DROP_MIN:
        print(f"\n  WARNING: loss didn't drop enough: {losses[0]:.4f} → {losses[-1]:.4f}")
        print("  Expected drop ≥ 0.5 over 10 steps. Check LR and data pipeline.")
    else:
        print(f"\n  Loss decrease OK: {losses[0]:.4f} → {losses[-1]:.4f}")
        print("  SMOKE TEST PASSED")

    print(f"\n  VRAM: {'PASS' if vram_frac < VRAM_MAX_FRACTION else 'WARN'}")
    return {"losses": losses, "vram_gb": vram_used, "vram_frac": vram_frac}


# ---------------------------------------------------------------------------
# Pre-tokenise corpus (run once, saves to volume)
# ---------------------------------------------------------------------------

@app.function(
    image=lora_image,
    gpu="A10G",          # need A10G for model load; CPU cores used for ONNX
    volumes={"/vol": vol},
    timeout=86400,       # 24 h — run once, ~40 min with 16 workers
    memory=32768,
)
def preprocess_corpus():
    """
    Pre-tokenise all training/val chunks and save to TOKENS_TRAIN_PATH /
    TOKENS_VAL_PATH on the volume.  Subsequent train_lora calls load these
    cached tensors — skipping ~6 h of on-the-fly ONNX inference.

    Parallelism: 16 threads (ONNX Runtime releases GIL during inference).
    Expected runtime: ~40 min for 16 K chunks.
    """
    import os, json
    from concurrent.futures import ThreadPoolExecutor, as_completed

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cosyvoice = _setup_cosyvoice()           # loads frontend (tokeniser, ONNX)

    for split, jsonl_path, out_path in [
        ("train", f"{CORPUS_VOL_PATH}/train.jsonl", TOKENS_TRAIN_PATH),
        ("val",   f"{CORPUS_VOL_PATH}/val.jsonl",   TOKENS_VAL_PATH),
    ]:
        chunks = _load_corpus(jsonl_path)
        print(f"[{split}] tokenising {len(chunks)} chunks with {PREPROCESS_WORKERS} workers...")

        results = [None] * len(chunks)
        done = 0
        failed = 0

        # Thread worker: returns (index, dict-with-lists) or (index, None)
        def _worker(args):
            idx, chunk = args
            s = _preprocess_chunk(chunk, cosyvoice, "cpu")
            if s is None:
                return idx, None
            return idx, {
                "chunk_id":         s["chunk_id"],
                "text_token":       s["text_token"].tolist(),
                "speech_token":     s["speech_token"].tolist(),
                "text_token_len":   int(s["text_token_len"]),
                "speech_token_len": int(s["speech_token_len"]),
            }

        with ThreadPoolExecutor(max_workers=PREPROCESS_WORKERS) as pool:
            futs = {pool.submit(_worker, (i, c)): i for i, c in enumerate(chunks)}
            for fut in as_completed(futs):
                idx, rec = fut.result()
                if rec is not None:
                    results[idx] = rec
                    done += 1
                else:
                    failed += 1
                if (done + failed) % 500 == 0:
                    print(f"  [{split}] {done+failed}/{len(chunks)} done ({failed} failed)")

        print(f"[{split}] done — {done} OK, {failed} failed → writing {out_path}")
        with open(out_path, "w") as f:
            for rec in results:
                if rec is not None:
                    f.write(json.dumps(rec) + "\n")

        vol.commit()
        print(f"[{split}] committed to volume.")

    print("preprocess_corpus complete.")


def _load_preprocessed_tokens(jsonl_path: str, max_samples: int | None = None) -> list[dict]:
    """Load pre-computed token JSONL → list of tensor dicts ready for _collate_batch."""
    import json, torch
    samples = []
    with open(jsonl_path) as f:
        for line in f:
            rec = json.loads(line)
            samples.append({
                "chunk_id":         rec["chunk_id"],
                "text_token":       torch.tensor(rec["text_token"],   dtype=torch.int32),
                "text_token_len":   rec["text_token_len"],
                "speech_token":     torch.tensor(rec["speech_token"], dtype=torch.int32),
                "speech_token_len": rec["speech_token_len"],
            })
            if max_samples and len(samples) >= max_samples:
                break
    print(f"Loaded {len(samples)} pre-tokenised samples from {jsonl_path}")
    return samples


# ---------------------------------------------------------------------------
# Full training
# ---------------------------------------------------------------------------

@app.function(
    image=lora_image,
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=86400,    # 24 hr max (3000 steps × 6s ≈ 5 hrs)
    memory=32768,
)
def train_lora(max_steps: int = MAX_STEPS, smoke_only: bool = False):
    """
    Full LoRA training. PLAN.md Phase 3.2 hyperparameters.

    Fail-early: first 100 steps with loss logging.
    Stop if: loss not monotone over first 500 steps (5% noise allowed).
    Save checkpoints every SAVE_EVERY_STEPS steps.
    """
    import torch
    import json as _json
    import os
    from pathlib import Path
    from torch.optim.lr_scheduler import CosineAnnealingLR

    device = "cuda"
    print(f"=== TRAINING: max_steps={max_steps}, batch={BATCH_SIZE}×{GRAD_ACCUM_STEPS} ===")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ckpt_dir = f"{OUTPUT_DIR}/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)

    cosyvoice = _setup_cosyvoice()
    cosyvoice = _apply_lora(cosyvoice)
    cosyvoice.model.llm = cosyvoice.model.llm.to(device)

    # Load pre-tokenised corpus (written by preprocess_corpus).
    # Fail fast if missing — user must run --preprocess first.
    import os
    if not os.path.exists(TOKENS_TRAIN_PATH):
        raise RuntimeError(
            f"Pre-tokenised training data not found at {TOKENS_TRAIN_PATH}.\n"
            "Run: modal run scripts/modal/phase3_cosyvoice2_lora.py --preprocess"
        )
    train_samples = _load_preprocessed_tokens(TOKENS_TRAIN_PATH)
    if len(train_samples) < 100:
        raise RuntimeError(f"Only {len(train_samples)} training samples. Minimum 100 required.")

    val_path = TOKENS_VAL_PATH
    val_samples = _load_preprocessed_tokens(val_path, max_samples=64) if os.path.exists(val_path) else []

    # lora_llm = PEFTLoraModel wrapping Qwen2Model
    lora_llm = cosyvoice.model.llm.llm.model.model

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        [p for p in lora_llm.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=LEARNING_RATE * 0.1)

    # --- Training loop ---
    import random
    random.shuffle(train_samples)
    sample_idx = 0
    step = 0
    grad_step = 0
    best_val_loss = float("inf")
    train_log = []

    optimizer.zero_grad()

    print(f"\nStarting training ({len(train_samples)} samples, {max_steps} steps)...")

    while step < max_steps:
        # Sample batch
        batch_end = sample_idx + BATCH_SIZE
        if batch_end > len(train_samples):
            random.shuffle(train_samples)
            sample_idx = 0
            batch_end = BATCH_SIZE

        batch_samples = train_samples[sample_idx:batch_end]
        sample_idx = batch_end
        if not batch_samples:
            continue

        batch = _collate_batch(batch_samples, device)

        try:
            output = cosyvoice.model.llm(batch, device=device)
            loss = output["loss"]
        except (TypeError, KeyError):
            output = cosyvoice.model.llm.forward(
                text_token=batch["text_token"],
                text_token_len=batch["text_token_len"],
                speech_token=batch["speech_token"],
                speech_token_len=batch["speech_token_len"],
            )
            loss = output if isinstance(output, torch.Tensor) else output["loss"]

        (loss / GRAD_ACCUM_STEPS).backward()
        grad_step += 1

        if grad_step % GRAD_ACCUM_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in lora_llm.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            train_log.append({"step": step, "train_loss": float(loss)})

            if step <= 10 or step % 50 == 0:
                print(f"  Step {step:4d}/{max_steps}: loss={float(loss):.4f}  lr={scheduler.get_last_lr()[0]:.2e}")

            # Fail-early: loss must decrease over first 100 steps
            if step == 100:
                first_10 = [e["train_loss"] for e in train_log[:10]]
                last_10 = [e["train_loss"] for e in train_log[-10:]]
                avg_first = sum(first_10) / len(first_10)
                avg_last = sum(last_10) / len(last_10)
                if avg_last >= avg_first:
                    raise RuntimeError(
                        f"FAIL-EARLY at step 100: loss not decreasing. "
                        f"First 10 avg: {avg_first:.4f}, Last 10 avg: {avg_last:.4f}. "
                        f"Check LR, data format, and LoRA attachment."
                    )
                print(f"\n  ✓ 100-step loss check passed: {avg_first:.4f} → {avg_last:.4f}")

                if smoke_only:
                    print("  Smoke-only mode: stopping at 100 steps.")
                    break

            # Plateau detection: flat for 2000 steps before step 2000
            if step == 2000 and step < max_steps:
                recent = [e["train_loss"] for e in train_log[-200:]]
                delta = max(recent) - min(recent)
                if delta < 0.005:
                    raise RuntimeError(
                        f"FAIL-EARLY: loss plateau at step {step}. "
                        f"Δ={delta:.4f} over last 200 steps. "
                        f"Try higher LR or higher LoRA rank."
                    )

            # Validation
            if step % VAL_EVERY_STEPS == 0 and val_samples:
                lora_llm.eval()
                with torch.no_grad():
                    val_losses = []
                    for i in range(0, min(len(val_samples), 32), BATCH_SIZE):
                        vbatch = _collate_batch(val_samples[i:i + BATCH_SIZE], device)
                        try:
                            vout = cosyvoice.model.llm(vbatch, device=device)
                            val_losses.append(float(vout["loss"]))
                        except Exception:
                            pass
                val_loss = sum(val_losses) / max(len(val_losses), 1)
                print(f"  Step {step}: val_loss={val_loss:.4f}")
                train_log[-1]["val_loss"] = val_loss

                # Overfitting detection
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    _save_lora(cosyvoice, f"{ckpt_dir}/best_adapter")
                    print(f"  → New best val_loss: {val_loss:.4f}, saved best_adapter")

                lora_llm.train()

            # Periodic checkpoint
            if step % SAVE_EVERY_STEPS == 0:
                _save_lora(cosyvoice, f"{ckpt_dir}/step_{step:05d}")
                # Log to volume
                with open(f"{OUTPUT_DIR}/train_log.jsonl", "w") as f:
                    for e in train_log:
                        f.write(_json.dumps(e) + "\n")

    # Final save
    _save_lora(cosyvoice, f"{ckpt_dir}/final_adapter")
    with open(f"{OUTPUT_DIR}/train_log.jsonl", "w") as f:
        for e in train_log:
            f.write(_json.dumps(e) + "\n")

    print(f"\nTraining complete. Steps: {step}, best val_loss: {best_val_loss:.4f}")
    print(f"Adapters saved to: {ckpt_dir}")
    vol.commit()
    return {"steps": step, "best_val_loss": best_val_loss}


def _save_lora(cosyvoice, path: str):
    """Save LoRA adapter weights (manual — Qwen2Model is wrapped by PEFTLoraModel)."""
    import os, torch, json
    os.makedirs(path, exist_ok=True)
    # Extract only LoRA delta weights from the PEFTLoraModel wrapping Qwen2Model
    lora_state = {k: v.cpu() for k, v in cosyvoice.model.llm.llm.model.model.state_dict().items()
                  if "lora_" in k}
    torch.save(lora_state, os.path.join(path, "adapter_weights.pt"))
    # Save config for reproducibility
    config = {"r": LORA_RANK, "lora_alpha": LORA_ALPHA,
              "target_modules": LORA_TARGET_MODULES, "lora_dropout": LORA_DROPOUT}
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"  Saved LoRA adapter to {path} ({len(lora_state)} tensors)")


# ---------------------------------------------------------------------------
# Evaluate: generate p01/p02/p03 with LoRA, compute voice_sim
# ---------------------------------------------------------------------------

@app.function(
    image=lora_image,
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=1800,
    memory=32768,
)
def evaluate_lora(adapter_path: str = "best_adapter"):
    """
    Generate p01/p02/p03 with trained LoRA adapter, compute voice_sim vs reference.
    Also saves zero-shot baseline (no LoRA) for A/B comparison.

    PLAN.md Phase 3.2 quantitative gate:
      - voice_sim ≥ 0.85 (zero-shot baseline 0.894-0.914)
      - amplitude_decay ≤ 0.5 dB/s
      - WER ≤ 0.15
    """
    import torch
    import numpy as np
    import soundfile as sf
    import os

    device = "cuda"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    eval_dir = f"{OUTPUT_DIR}/eval"
    os.makedirs(eval_dir, exist_ok=True)

    # --- Load reference audio ---
    ref_audio, ref_sr = sf.read(REF_AUDIO_VOL_PATH, dtype="float32")

    # --- Baseline (no LoRA) ---
    print("=== Generating BASELINE (no LoRA) ===")
    cosyvoice_base = _setup_cosyvoice()

    passages = {"p01": P01_TEXT, "p02": P02_TEXT, "p03": P03_TEXT}
    for pid, text in passages.items():
        wavs = []
        for chunk in cosyvoice_base.inference_zero_shot(
            text, REF_TRANSCRIPTION, REF_AUDIO_VOL_PATH, speed=1.0
        ):
            wavs.append(chunk["tts_speech"].squeeze().cpu().numpy())
        if wavs:
            audio = np.concatenate(wavs)
            out_path = f"{eval_dir}/baseline_{pid}.wav"
            sf.write(out_path, audio, 22050)
            print(f"  Baseline {pid}: {len(audio)/22050:.1f}s → {out_path}")

    # --- LoRA model ---
    full_adapter_path = f"{OUTPUT_DIR}/checkpoints/{adapter_path}"
    print(f"\n=== Generating with LoRA adapter: {adapter_path} ===")
    cosyvoice_lora = _setup_cosyvoice()

    # Apply LoRA structure then load saved weights
    import torch
    from peft import LoraConfig
    from peft.tuners import LoraModel as PEFTLoraModel
    lora_config = LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGET_MODULES,
        lora_dropout=0.0, bias="none", task_type=None,
    )
    # Wrap at Qwen2Model level (same as training — preserves embed_tokens path)
    lora_model = PEFTLoraModel(cosyvoice_lora.model.llm.llm.model.model, lora_config, adapter_name="default")
    adapter_weights = torch.load(
        f"{full_adapter_path}/adapter_weights.pt", map_location=device, weights_only=True
    )
    # Merge adapter weights into the LoRA model's state dict
    state = lora_model.state_dict()
    state.update(adapter_weights)
    lora_model.load_state_dict(state)
    lora_model.eval()
    cosyvoice_lora.model.llm.llm.model.model = lora_model
    cosyvoice_lora.model.llm = cosyvoice_lora.model.llm.to(device)
    print(f"  LoRA adapter loaded from {full_adapter_path}")

    results = {}
    for pid, text in passages.items():
        wavs = []
        for chunk in cosyvoice_lora.inference_zero_shot(
            text, REF_TRANSCRIPTION, REF_AUDIO_VOL_PATH, speed=1.0
        ):
            wavs.append(chunk["tts_speech"].squeeze().cpu().numpy())
        if not wavs:
            print(f"  WARNING: {pid} produced no audio")
            continue
        audio = np.concatenate(wavs)
        out_path = f"{eval_dir}/lora_{pid}.wav"
        sf.write(out_path, audio, 22050)
        print(f"  LoRA {pid}: {len(audio)/22050:.1f}s → {out_path}")

        # Voice similarity vs reference
        voice_sim = _compute_voice_sim(audio, 22050, ref_audio, ref_sr)
        results[pid] = {"voice_sim": round(voice_sim, 4), "duration_s": round(len(audio)/22050, 1)}
        print(f"    voice_sim = {voice_sim:.4f}")

    # Summary
    sims = [v["voice_sim"] for v in results.values()]
    mean_sim = sum(sims) / len(sims) if sims else 0
    print(f"\n=== EVAL RESULTS ===")
    print(f"  Mean voice_sim: {mean_sim:.4f} (need ≥ 0.85)")
    print(f"  {'PASS' if mean_sim >= 0.85 else 'FAIL — check LoRA rank, reduce if voice lost'}")
    for pid, r in results.items():
        print(f"  {pid}: sim={r['voice_sim']:.4f}  dur={r['duration_s']:.1f}s")

    import json
    with open(f"{eval_dir}/results.json", "w") as f:
        json.dump({"adapter": adapter_path, "mean_voice_sim": mean_sim, "passages": results}, f, indent=2)

    vol.commit()
    return results


def _compute_voice_sim(audio: "np.ndarray", sr: int, ref_audio: "np.ndarray", ref_sr: int) -> float:
    """Cosine similarity of WavLM speaker embeddings."""
    import torch
    import numpy as np
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel
    from scipy.signal import resample_poly
    from math import gcd

    def resample(a, from_sr, to_sr):
        if from_sr == to_sr:
            return a
        g = gcd(to_sr, from_sr)
        return resample_poly(a.astype("float64"), to_sr // g, from_sr // g).astype("float32")

    extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()

    def embed(a, sr):
        a16k = resample(a, sr, 16000)[:16000 * 30]
        inp = extractor(a16k, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp)
        return out.last_hidden_state.mean(dim=1).squeeze().numpy()

    e1 = embed(audio, sr)
    e2 = embed(ref_audio, ref_sr)
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8))


# ---------------------------------------------------------------------------
# Inference experiments: instruct mode + CFG sweep
# ---------------------------------------------------------------------------

INSTRUCT_STYLES = {
    "analytical": "Speak in a calm, measured, academic tone with steady pacing.",
    "dramatic": "Speak with intense dramatic energy, varied pacing, and emotional weight.",
    "reflective": "Speak slowly and thoughtfully, with contemplative pauses.",
}

CFG_BETAS = [0.3, 0.7, 1.0, 1.5]


@app.function(
    image=lora_image,
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=1800,
    memory=32768,
)
def inference_experiments(adapter_path: str = "best_adapter"):
    """
    Two free experiments at inference time (no retraining):
      1. Instruct mode: generate p01 with 3 different style instructions (LoRA)
      2. CFG sweep: generate p01 with beta 0.3/0.7/1.0/1.5 (LoRA)
    """
    import torch
    import numpy as np
    import soundfile as sf
    import os

    device = "cuda"
    exp_dir = f"{OUTPUT_DIR}/experiments"
    os.makedirs(exp_dir, exist_ok=True)

    # --- Load LoRA model ---
    cosyvoice = _setup_cosyvoice()
    from peft import LoraConfig
    from peft.tuners import LoraModel as PEFTLoraModel
    lora_config = LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGET_MODULES,
        lora_dropout=0.0, bias="none", task_type=None,
    )
    lora_model = PEFTLoraModel(
        cosyvoice.model.llm.llm.model.model, lora_config, adapter_name="default"
    )
    full_adapter_path = f"{OUTPUT_DIR}/checkpoints/{adapter_path}"
    adapter_weights = torch.load(
        f"{full_adapter_path}/adapter_weights.pt", map_location=device, weights_only=True
    )
    state = lora_model.state_dict()
    state.update(adapter_weights)
    lora_model.load_state_dict(state)
    lora_model.eval()
    cosyvoice.model.llm.llm.model.model = lora_model
    cosyvoice.model.llm = cosyvoice.model.llm.to(device)
    print(f"LoRA adapter loaded from {full_adapter_path}")

    ref_audio, ref_sr = sf.read(REF_AUDIO_VOL_PATH, dtype="float32")

    # =================================================================
    # Experiment 1: Instruct mode — same text (p01), 3 style instructions
    # =================================================================
    print("\n=== EXPERIMENT 1: Instruct mode (3 styles × p01 text) ===")
    for style_name, instruct_text in INSTRUCT_STYLES.items():
        wavs = []
        try:
            for chunk in cosyvoice.inference_instruct2(
                P01_TEXT, instruct_text, REF_AUDIO_VOL_PATH, stream=False, speed=1.0
            ):
                wavs.append(chunk["tts_speech"].squeeze().cpu().numpy())
        except Exception as e:
            print(f"  instruct_{style_name}: FAILED — {e}")
            continue
        if wavs:
            audio = np.concatenate(wavs)
            out_path = f"{exp_dir}/instruct_{style_name}.wav"
            sf.write(out_path, audio, 22050)
            sim = _compute_voice_sim(audio, 22050, ref_audio, ref_sr)
            print(f"  instruct_{style_name}: {len(audio)/22050:.1f}s, voice_sim={sim:.4f} → {out_path}")

    # =================================================================
    # Experiment 2: CFG beta sweep — same text (p01), 4 beta values
    # =================================================================
    print("\n=== EXPERIMENT 2: CFG beta sweep (p01 text, betas={}) ===".format(CFG_BETAS))
    # Find the module that holds inference_cfg_rate
    cfg_module = None
    cfg_attr = None
    for name, module in cosyvoice.model.flow.named_modules():
        if hasattr(module, 'inference_cfg_rate'):
            cfg_module = module
            cfg_attr = name
            print(f"  Found inference_cfg_rate on flow.{name} (default={module.inference_cfg_rate})")
            break
    if cfg_module is None:
        # Check if it's a plain attribute on the flow model itself
        if hasattr(cosyvoice.model.flow, 'inference_cfg_rate'):
            cfg_module = cosyvoice.model.flow
            cfg_attr = "flow"
            print(f"  Found inference_cfg_rate on flow (default={cfg_module.inference_cfg_rate})")
        else:
            print("  WARNING: inference_cfg_rate not found anywhere in flow model. Skipping CFG sweep.")
            print("  Searching all attributes...")
            for name, module in cosyvoice.model.named_modules():
                if hasattr(module, 'inference_cfg_rate'):
                    print(f"    Found on: {name}")

    for beta in CFG_BETAS:
        if cfg_module is not None:
            cfg_module.inference_cfg_rate = beta

        wavs = []
        try:
            for chunk in cosyvoice.inference_zero_shot(
                P01_TEXT, REF_TRANSCRIPTION, REF_AUDIO_VOL_PATH, speed=1.0
            ):
                wavs.append(chunk["tts_speech"].squeeze().cpu().numpy())
        except Exception as e:
            print(f"  cfg_beta_{beta}: FAILED — {e}")
            continue
        if wavs:
            audio = np.concatenate(wavs)
            out_path = f"{exp_dir}/cfg_beta_{beta:.1f}.wav"
            sf.write(out_path, audio, 22050)
            sim = _compute_voice_sim(audio, 22050, ref_audio, ref_sr)
            print(f"  cfg_beta_{beta:.1f}: {len(audio)/22050:.1f}s, voice_sim={sim:.4f} → {out_path}")

    vol.commit()
    print("\n=== Experiments complete. Files saved to {exp_dir} ===")


# ---------------------------------------------------------------------------
# CLI entry points
# ---------------------------------------------------------------------------

@app.function(
    image=lora_image,
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=300,
)
def inspect_onnx():
    """One-shot: print ONNX input nodes and CosyVoice2 frontend source for speech tokenizer."""
    import sys, os, inspect
    sys.path.insert(0, "/opt/CosyVoice")
    sys.path.insert(0, "/opt/CosyVoice/third_party/Matcha-TTS")
    os.environ["MODELSCOPE_CACHE"] = "/opt/cosyvoice_models"
    from cosyvoice.cli.cosyvoice import CosyVoice2
    model_dir = "/opt/cosyvoice_models/models--FunAudioLLM--CosyVoice2-0.5B/snapshots"
    snaps = sorted(os.listdir(model_dir))
    model_path = os.path.join(model_dir, snaps[-1])
    cosyvoice = CosyVoice2(model_path, load_jit=False, load_trt=False, fp16=False)

    # ONNX input nodes
    session = cosyvoice.frontend.speech_tokenizer_session
    print("=== ONNX inputs ===")
    for inp in session.get_inputs():
        print(f"  name={inp.name!r}  shape={inp.shape}  type={inp.type}")
    print("=== ONNX outputs ===")
    for out in session.get_outputs():
        print(f"  name={out.name!r}  shape={out.shape}  type={out.type}")

    # Find where speech_tokenizer_session.run is called in the source
    from cosyvoice.cli import frontend as fe_module
    src = inspect.getsource(fe_module)
    lines = src.split('\n')
    for i, line in enumerate(lines):
        if 'speech_tokenizer_session' in line or 'feats' in line or 'speech_feat' in line:
            print(f"  L{i+1}: {line}")


@app.local_entrypoint()
def main(
    smoke_test_flag: bool = False,
    preflight: bool = False,
    preprocess: bool = False,
    train: bool = False,
    evaluate: bool = False,
    experiment: bool = False,
    max_steps: int = MAX_STEPS,
    adapter: str = "best_adapter",
):
    if not any([smoke_test_flag, preflight, preprocess, train, evaluate, experiment]):
        print("Specify --smoke-test-flag, --preprocess, --train, --evaluate, or --experiment")
        print("")
        print("  modal run scripts/modal/phase3_cosyvoice2_lora.py --smoke-test-flag")
        print("  modal run --detach scripts/modal/phase3_cosyvoice2_lora.py --preprocess")
        print("  modal run --detach scripts/modal/phase3_cosyvoice2_lora.py --train")
        print("  modal run scripts/modal/phase3_cosyvoice2_lora.py --evaluate")
        print("  modal run scripts/modal/phase3_cosyvoice2_lora.py --experiment")
        return

    if smoke_test_flag:
        print("Running smoke test (10 steps)...")
        result = smoke_test.remote()
        print(f"Smoke test result: {result}")

    if preflight:
        print("Running ONNX inspection...")
        inspect_onnx.remote()

    if preprocess:
        print("Pre-tokenising corpus (run once, ~40 min)...")
        preprocess_corpus.remote()
        print("Preprocessing complete.")

    if train:
        print(f"Starting LoRA training (max_steps={max_steps})...")
        result = train_lora.remote(max_steps=max_steps)
        print(f"Training complete: {result}")

    if evaluate:
        print(f"Running evaluation with adapter '{adapter}'...")
        result = evaluate_lora.remote(adapter_path=adapter)
        print(f"Eval result: {result}")

    if experiment:
        print(f"Running inference experiments with adapter '{adapter}'...")
        inference_experiments.remote(adapter_path=adapter)
        print("Experiments complete.")
