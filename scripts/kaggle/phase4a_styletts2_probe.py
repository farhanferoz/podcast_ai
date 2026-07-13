"""StyleTTS2 zero-training probe — Phase 4A (Kaggle T4).

Sweeps StyleTTS2's continuous style controls (embedding_scale × beta) using a
Dan Carlin reference clip as style anchor. Generates p01/p02/p03 Bronze Age
passages at 16 parameter combinations to verify audible style variation before
committing any training compute.

Gate G4A: low (es=0.5, beta=0.3) vs high (es=2.0, beta=0.9) must sound
noticeably different in pacing, intensity, or pitch range for the same passage.

=== ONE-TIME SETUP (run locally before uploading to Kaggle) ===

1. The dan-carlin-ref Kaggle dataset already exists from Phase 1.
   It contains: clip_56_200s_15s.wav

2. In the Kaggle notebook settings:
   - Add dataset: deepskypartners/dan-carlin-ref
   - Accelerator: GPU T4 x1 (16 GB — sufficient)
   - Internet: ON (for HuggingFace checkpoint download)

=== RUNNING ===

Upload this file as a Kaggle notebook code cell, or use kaggle kernels push.

=== DOWNLOADING RESULTS ===

    kaggle kernels output <username>/podcast-ai-phase4a-styletts2 -p ./output/phase4a/

Output directory contains:
    p01_calm_es{X}_b{Y}.wav  × 16 combos per passage × 3 passages = 48 wavs
    eval_report.md
    run.log (timestamped log of the full run)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

# ---------------------------------------------------------------------------
# Timestamped logger — flushes every line so Kaggle streams output in real time
# ---------------------------------------------------------------------------
_LOG_PATH = "/kaggle/working/run.log"
_log_file = None

def log(msg: str = "", level: str = "INFO") -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] [{level}] {msg}"
    print(line, flush=True)
    global _log_file
    if _log_file is None:
        os.makedirs("/kaggle/working", exist_ok=True)
        _log_file = open(_LOG_PATH, "w", buffering=1)  # line-buffered
    _log_file.write(line + "\n")
    _log_file.flush()

def die(msg: str) -> None:
    """Log a FATAL error and exit immediately — fail early."""
    log(f"FATAL: {msg}", level="FATAL")
    if _log_file:
        _log_file.close()
    sys.exit(1)


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
REF_AUDIO_PATH = "/kaggle/input/datasets/deepskypartners/dan-carlin-ref/clip_56_200s_15s.wav"
OUTPUT_DIR  = "/kaggle/working/phase4a_styletts2"
STYLETTS2_DIR = "/kaggle/working/StyleTTS2"
CKPT_DIR    = "/kaggle/working/styletts2_checkpoints"

EMBEDDING_SCALES = [0.5, 1.0, 1.5, 2.0]
BETAS            = [0.3, 0.5, 0.7, 0.9]
ALPHA            = 0.3   # timbre lock
DIFFUSION_STEPS  = 5

PASSAGES = {
    "p01_calm": (
        "You know, there's a quality to the Late Bronze Age that I find almost hypnotic to think about. "
        "Around 1250 BCE — roughly three thousand years ago — the eastern Mediterranean wasn't a collection "
        "of isolated tribes scratching in the dirt. It was something far more sophisticated than that. "
        "We're talking about a network of interconnected palace economies, each dependent on the others, "
        "trading copper from Cyprus, tin from distant Anatolia, grain from Egypt, dyed cloth from Canaan. "
        "It was, in many ways, the first truly globalized world. And that detail matters. Because when it "
        "fell apart, it didn't fall apart in a corner. It fell apart everywhere, almost at once."
    ),
    "p02_dramatic": (
        "And then — suddenly — Ugarit burns. "
        "One of the wealthiest port cities in the ancient world. A place where merchants from Egypt, Cyprus, "
        "the Hittite Empire, and the Aegean all jostled each other in the harbor markets. A city that had "
        "been thriving for centuries. And in a single night, or perhaps several nights, it is destroyed so "
        "completely that it will not be inhabited again for three thousand years. "
        "We have the letter. The actual letter. Written on a clay tablet, fired not in a kiln but in the "
        "flames of the city's own destruction. The king of Ugarit writes to the king of Alashiya — Cyprus — "
        "in a tone of barely controlled terror: The enemy ships are already here. They have set fire to my "
        "towns and have done great damage. And then silence. The tablet was never sent. It was found in "
        "the ruins, waiting for us."
    ),
    "p03_transition": (
        "Now here's something that's easy to miss when you read the standard accounts. The Late Bronze Age "
        "collapse didn't happen in a single season. There's evidence — in pollen cores, in grain storage "
        "records from Linear B tablets, in tree rings — that the eastern Mediterranean had been under "
        "climatic stress for decades before the final catastrophe. Droughts. Failed harvests. The kind of "
        "grinding, multi-year food insecurity that doesn't make dramatic headlines but quietly hollows out "
        "the foundations of everything built on top of it. "
        "So when the Sea Peoples arrived — and they did arrive, we have their images carved in stone at "
        "Medinet Habu, warriors in feathered helmets sailing in great fleets — they weren't attacking "
        "a healthy empire. They were hitting a structure that was already cracking from the inside. "
        "The walls were there. The garrisons were still at their posts. The palace scribes were still "
        "writing their tablets. But the thing that held it all together — the trust, the trade, the "
        "surpluses — that was gone. "
        "And once that goes, everything goes."
    ),
}

# ===========================================================================
# PREFLIGHT — fail immediately on bad environment, before any installs
# ===========================================================================
log("=== Phase 4A: StyleTTS2 zero-training probe ===")
log(f"Passages: {len(PASSAGES)} | Sweep: {len(EMBEDDING_SCALES)}×{len(BETAS)} = "
    f"{len(EMBEDDING_SCALES)*len(BETAS)} combos | Total wavs: "
    f"{len(PASSAGES)*len(EMBEDDING_SCALES)*len(BETAS)}")
log()
log("[PREFLIGHT] Starting checks...")

# Check 1: GPU present and is sm_70+ — Kaggle's PyTorch is compiled for sm_70/75/80/86/90
# P100 is sm_60 and causes "no kernel image for device" at first CUDA op. Reject it.
try:
    import subprocess as _sp
    smi = _sp.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    log(f"[PREFLIGHT] GPU: {smi}")
    # Parse compute capability (e.g. "6.0" → 60, "7.5" → 75)
    parts = [p.strip() for p in smi.split(",")]
    cc = int(parts[1].replace(".", ""))
    if cc < 70:
        die(f"GPU compute capability {parts[1]} (sm_{cc}) < sm_70. "
            "Kaggle PyTorch requires sm_70+. Got P100 — retry to get a T4.")
    mem_mb = int(parts[2].split()[0])
    if mem_mb < 8000:
        die(f"GPU has only {mem_mb} MB VRAM — need at least 8 GB.")
    log(f"[PREFLIGHT] GPU OK (sm_{cc}, {mem_mb} MB)")
except FileNotFoundError:
    die("nvidia-smi not found — no GPU available. Enable GPU accelerator in Kaggle settings.")
except _sp.CalledProcessError as e:
    die(f"nvidia-smi failed: {e}")

# Check 2: Reference audio exists and has non-zero size
if not os.path.isfile(REF_AUDIO_PATH):
    die(f"Reference audio not found: {REF_AUDIO_PATH}\n"
        "  → Add dataset 'deepskypartners/dan-carlin-ref' to this kernel.")
ref_size_kb = os.path.getsize(REF_AUDIO_PATH) // 1024
if ref_size_kb < 100:
    die(f"Reference audio too small ({ref_size_kb} KB) — file may be corrupt.")
log(f"[PREFLIGHT] Reference audio OK ({ref_size_kb} KB)")

# Check 3: Internet is on (needed for HuggingFace + GitHub)
try:
    _sp.check_call(
        ["curl", "-sf", "--max-time", "5", "https://huggingface.co"],
        stdout=_sp.DEVNULL, stderr=_sp.DEVNULL,
    )
    log("[PREFLIGHT] Internet OK")
except _sp.CalledProcessError:
    die("No internet access. Enable 'Internet' in Kaggle notebook settings.")

log("[PREFLIGHT] All checks passed.\n")

# ===========================================================================
# STEP 1: Install system & Python dependencies
# ===========================================================================
log("[1/6] Installing system & Python deps...")

try:
    subprocess.check_call(
        ["apt-get", "install", "-y", "-q", "espeak-ng", "libespeak-ng1"],
        stdout=subprocess.DEVNULL,
    )
    log("  espeak-ng installed")
except subprocess.CalledProcessError as e:
    die(f"apt-get failed: {e}")

def pip_install(*pkgs: str) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "--quiet"] + list(pkgs)
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        die(f"pip install failed for {pkgs}: {e}")

pip_install(
    "phonemizer==3.2.1",
    "nltk",
    "librosa",
    "soundfile",
    "einops",
    "einops-exts",   # StyleTTS2 diffusion modules use einops_exts (rearrange_many etc.)
    "munch",
    "pyyaml",
    "inflect",
    "transformers>=4.30.0,<5.0",
)
log("  Python packages installed")

import nltk
nltk.download("punkt_tab", quiet=True)
log("  NLTK data downloaded")

# ===========================================================================
# STEP 2: Clone StyleTTS2 repo
# ===========================================================================
log("[2/6] Cloning StyleTTS2 repo...")
if not os.path.isdir(STYLETTS2_DIR):
    ret = subprocess.run(
        ["git", "clone", "--depth=1",
         "https://github.com/yl4579/StyleTTS2.git", STYLETTS2_DIR],
        capture_output=True, text=True,
    )
    if ret.returncode != 0:
        die(f"git clone failed:\nstdout: {ret.stdout}\nstderr: {ret.stderr}")
    log(f"  Cloned to {STYLETTS2_DIR}")
else:
    log("  Already present — skipping clone")

# Install any extra requirements the repo declares (skip torch/torchaudio)
reqs_path = os.path.join(STYLETTS2_DIR, "requirements.txt")
if os.path.isfile(reqs_path):
    with open(reqs_path) as f:
        reqs = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    skip_prefixes = ("torch", "torchaudio", "phonemizer", "nltk", "munch",
                     "librosa", "soundfile", "einops", "pyyaml", "inflect", "transformers")
    reqs = [r for r in reqs if not any(r.lower().startswith(s) for s in skip_prefixes)]
    if reqs:
        log(f"  Installing {len(reqs)} extra repo requirements: {reqs}")
        pip_install(*reqs)

sys.path.insert(0, STYLETTS2_DIR)
os.chdir(STYLETTS2_DIR)  # StyleTTS2 imports use relative paths

# ===========================================================================
# STEP 3: Download LibriTTS pretrained checkpoint
# ===========================================================================
log("[3/6] Downloading LibriTTS checkpoint from HuggingFace...")
os.makedirs(CKPT_DIR, exist_ok=True)

HF_BASE = "https://huggingface.co/yl4579/StyleTTS2-LibriTTS/resolve/main/Models/LibriTTS"
EXPECTED_SIZES = {
    "epochs_2nd_00020.pth": 400 * 1024,   # ~400 MB minimum
    "config.yml":            1 * 1024,     # ~1 KB minimum
}

for fname, min_bytes in EXPECTED_SIZES.items():
    dst = os.path.join(CKPT_DIR, fname)
    if os.path.isfile(dst) and os.path.getsize(dst) >= min_bytes:
        log(f"  Cached: {fname} ({os.path.getsize(dst)//1024} KB)")
        continue
    url = f"{HF_BASE}/{fname}"
    log(f"  Downloading {fname}...")
    # -c: resume partial download; --tries=5: retry on transient failures;
    # --retry-connrefused: retry on connection refused (HF rate-limit)
    # --timeout=120: per-connection timeout; --read-timeout=120: stall timeout
    ret = subprocess.run(
        ["wget", "-c", "--tries=5", "--retry-connrefused",
         "--timeout=120", "--read-timeout=120",
         "--show-progress", "-O", dst, url],
        capture_output=False,
    )
    if ret.returncode != 0 or not os.path.isfile(dst):
        die(f"Download failed for {fname} from {url}")
    actual = os.path.getsize(dst)
    if actual < min_bytes:
        die(f"{fname} too small after download ({actual} bytes < {min_bytes} expected) — "
            "likely a 404 or partial transfer.")
    log(f"  Downloaded: {fname} ({actual//1024//1024} MB)")

config_path = os.path.join(CKPT_DIR, "config.yml")
ckpt_path   = os.path.join(CKPT_DIR, "epochs_2nd_00020.pth")

# ===========================================================================
# STEP 4: Load model
# ===========================================================================
log("[4/6] Loading model...")

import yaml
import torch
import torchaudio
import librosa
import numpy as np
import soundfile as sf

# PyTorch 2.6 changed weights_only default to True, which breaks StyleTTS2's
# checkpoint loading (uses arbitrary globals). Patch to False globally for this
# script — all checkpoints are from trusted sources (HuggingFace yl4579/StyleTTS2).
_orig_torch_load = torch.load
def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _torch_load_compat

# StyleTTS2 repo imports
try:
    from models import build_model        # type: ignore
    from utils import *                   # type: ignore  # length_to_mask, recursive_munch
    from text_utils import TextCleaner    # type: ignore
    from Modules.diffusion.sampler import (  # type: ignore
        DiffusionSampler, ADPM2Sampler, KarrasSchedule,
    )
except ImportError as e:
    die(f"Failed to import from StyleTTS2 repo: {e}\nPath: {STYLETTS2_DIR}")

device = "cuda" if torch.cuda.is_available() else "cpu"
log(f"  Device: {device}")
if device == "cuda":
    props = torch.cuda.get_device_properties(0)
    log(f"  GPU: {props.name}, {props.total_memory / 1e9:.1f} GB VRAM")

config = yaml.safe_load(open(config_path))
model_params = recursive_munch(config["model_params"])

# StyleTTS2 bundles its sub-models inside the repo (Utils/); load them before build_model.
# build_model requires real objects — passing None crashes on bert.config.hidden_size etc.
try:
    from models import load_ASR_models, load_F0_models  # type: ignore
    from Utils.PLBERT.util import load_plbert            # type: ignore

    text_aligner    = load_ASR_models(config["ASR_path"], config["ASR_config"])
    pitch_extractor = load_F0_models(config["F0_path"])
    plbert          = load_plbert(config["PLBERT_dir"])
    log(f"  Sub-models loaded: text_aligner, pitch_extractor, plbert")
except Exception as e:
    die(f"Failed to load sub-models (ASR/JDC/PLBERT): {e}")

try:
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)
except Exception as e:
    die(f"build_model failed: {e}")

_ = [model[key].eval() for key in model]
_ = [model[key].to(device) for key in model]

try:
    params_whole = torch.load(ckpt_path, map_location="cpu")
    params = params_whole["net"]
except Exception as e:
    die(f"Failed to load checkpoint {ckpt_path}: {e}")

loaded_keys = []
for key in model:
    if key in params:
        try:
            model[key].load_state_dict(params[key])
            loaded_keys.append(key)
        except Exception:
            from collections import OrderedDict
            state_dict = params[key]
            new_sd = OrderedDict(
                (k[7:] if k.startswith("module.") else k, v)
                for k, v in state_dict.items()
            )
            try:
                model[key].load_state_dict(new_sd, strict=False)
                loaded_keys.append(f"{key}(partial)")
            except Exception as e2:
                log(f"  WARNING: could not load {key}: {e2}", level="WARN")

log(f"  Loaded components: {loaded_keys}")

if not loaded_keys:
    die("No model components loaded — checkpoint format mismatch.")

try:
    sampler = DiffusionSampler(
        model.diffusion.diffusion,
        sampler=ADPM2Sampler(),
        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
        clamp=False,
    )
except Exception as e:
    die(f"Failed to build DiffusionSampler: {e}")

try:
    textcleaners = TextCleaner()
    from phonemizer.backend import EspeakBackend  # type: ignore
    global_phonemizer = EspeakBackend(
        language="en-us", preserve_punctuation=True, with_stress=True
    )
    from nltk.tokenize import word_tokenize  # type: ignore
except Exception as e:
    die(f"Failed to initialise text pipeline: {e}")

# Mel params copied verbatim from Demo/Inference_LibriTTS.ipynb — no norm/mel_scale
to_mel = torchaudio.transforms.MelSpectrogram(
    n_mels=80, n_fft=2048, win_length=1200, hop_length=300,
)
MEAN_VAL, STD_VAL = -4.0, 4.0

def preprocess(wave: np.ndarray) -> torch.Tensor:
    wt = torch.from_numpy(wave).float()
    mel = to_mel(wt)
    return (torch.log(1e-5 + mel).unsqueeze(0) - MEAN_VAL) / STD_VAL

log("  Model ready.")

# ===========================================================================
# STEP 5: Extract reference style — returns 256-dim (cat of style + predictor)
# This matches compute_style() in Demo/Inference_LibriTTS.ipynb exactly.
# ===========================================================================
log(f"[5/6] Extracting reference style...")

try:
    wave, _ = librosa.load(REF_AUDIO_PATH, sr=24000)
    audio, _ = librosa.effects.trim(wave, top_db=30)
    audio = audio[: 24000 * 10]   # first 10s
    mel_tensor = preprocess(audio).to(device)

    with torch.no_grad():
        _ref_s = model.style_encoder(mel_tensor.unsqueeze(1))      # [1, 128] timbre
        _ref_p = model.predictor_encoder(mel_tensor.unsqueeze(1))  # [1, 128] prosody
        ref_style = torch.cat([_ref_s, _ref_p], dim=1)             # [1, 256] — what inference expects
except Exception as e:
    die(f"Reference style extraction failed: {e}")

log(f"  ref_style shape: {ref_style.shape}")  # should be [1, 256]

# ===========================================================================
# LFinference — copied verbatim from Colab/StyleTTS2_Demo_LibriTTS.ipynb
# Processes ONE sentence at a time; call in a loop for long passages.
# s_prev: style from previous sentence (None for first); enables consistency.
# t: blend weight (0.7 = 70% prev style, 30% new) — keeps voice consistent.
# Returns (audio_array, s_pred) — pass s_pred as s_prev for next sentence.
# ===========================================================================
def LFinference(text, s_prev, ref_s, alpha=0.3, beta=0.7, t=0.7,
                diffusion_steps=5, embedding_scale=1):
    text = text.strip()
    ps = global_phonemizer.phonemize([text])
    ps = word_tokenize(ps[0])
    ps = " ".join(ps)
    ps = ps.replace("``", '"').replace("''", '"')
    tokens = textcleaners(ps)
    tokens.insert(0, 0)
    tokens = torch.LongTensor(tokens).to(device).unsqueeze(0)

    with torch.no_grad():
        input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
        text_mask = length_to_mask(input_lengths).to(device)

        t_en = model.text_encoder(tokens, input_lengths, text_mask)
        bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)

        s_pred = sampler(
            noise=torch.randn((1, 256)).unsqueeze(1).to(device),
            embedding=bert_dur,
            embedding_scale=embedding_scale,
            features=ref_s,
            num_steps=diffusion_steps,
        ).squeeze(1)

        if s_prev is not None:
            s_pred = t * s_prev + (1 - t) * s_pred

        s   = beta  * s_pred[:, 128:] + (1 - beta)  * ref_s[:, 128:]
        ref = alpha * s_pred[:, :128]  + (1 - alpha) * ref_s[:, :128]
        s_pred = torch.cat([ref, s], dim=-1)

        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        duration = model.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1)
        pred_dur = torch.round(duration.squeeze()).clamp(min=1)

        pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
        c_frame = 0
        for i in range(pred_aln_trg.size(0)):
            pred_aln_trg[i, c_frame : c_frame + int(pred_dur[i].data)] = 1
            c_frame += int(pred_dur[i].data)

        en = d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(device)
        if model_params.decoder.type == "hifigan":
            en_new = torch.zeros_like(en)
            en_new[:, :, 0] = en[:, :, 0]
            en_new[:, :, 1:] = en[:, :, :-1]
            en = en_new

        F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
        asr = t_en @ pred_aln_trg.unsqueeze(0).to(device)
        if model_params.decoder.type == "hifigan":
            asr_new = torch.zeros_like(asr)
            asr_new[:, :, 0] = asr[:, :, 0]
            asr_new[:, :, 1:] = asr[:, :, :-1]
            asr = asr_new

        out = model.decoder(asr, F0_pred, N_pred, ref.squeeze().unsqueeze(0))

    return out.squeeze().cpu().numpy()[..., :-100], s_pred


def generate_passage(text: str, ref_style: torch.Tensor,
                     alpha: float, beta: float,
                     diffusion_steps: int, embedding_scale: float) -> np.ndarray:
    """Split passage into sentences, run LFinference on each, concatenate."""
    # Split on sentence-ending punctuation, keeping the delimiter
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    wavs = []
    s_prev = None
    for sent in sentences:
        wav, s_prev = LFinference(
            sent, s_prev, ref_style,
            alpha=alpha, beta=beta, t=0.7,
            diffusion_steps=diffusion_steps,
            embedding_scale=embedding_scale,
        )
        wavs.append(wav)
    return np.concatenate(wavs)


# ===========================================================================
# SMOKE TEST — one short sentence before the full sweep
# ===========================================================================
log("[SMOKE] Running smoke inference (short sentence)...")
SMOKE_TEXT = "The Bronze Age ended in catastrophe."
t0 = time.time()
try:
    smoke_audio, _ = LFinference(
        SMOKE_TEXT, None, ref_style,
        alpha=ALPHA, beta=0.7,
        diffusion_steps=DIFFUSION_STEPS,
        embedding_scale=1.0,
    )
    smoke_dur = len(smoke_audio) / 24000
    smoke_elapsed = time.time() - t0
    if smoke_dur < 0.5:
        die(f"Smoke test produced {smoke_dur:.2f}s audio — suspiciously short.")
    log(f"[SMOKE] OK: {smoke_dur:.1f}s audio in {smoke_elapsed:.1f}s wall-clock")
except Exception as e:
    die(f"Smoke inference failed: {e}")

n_total = len(PASSAGES) * len(EMBEDDING_SCALES) * len(BETAS)
log(f"[SMOKE] Starting sweep: {n_total} passages × combos")

# ===========================================================================
# STEP 6: Full sweep
# ===========================================================================
log(f"[6/6] Generating {n_total} audio files...")
os.makedirs(OUTPUT_DIR, exist_ok=True)

report_rows: list[str] = []
errors: list[str] = []
done = 0
sweep_start = time.time()

for passage_name, text in PASSAGES.items():
    n_words = len(text.split())
    log(f"  Passage: {passage_name} ({n_words} words)")
    for es in EMBEDDING_SCALES:
        for beta in BETAS:
            label    = f"es{es}_b{beta}"
            out_name = f"{passage_name}_{label}.wav"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            t0 = time.time()
            try:
                audio = generate_passage(
                    text=text,
                    ref_style=ref_style,
                    alpha=ALPHA, beta=beta,
                    diffusion_steps=DIFFUSION_STEPS,
                    embedding_scale=es,
                )
                dur = len(audio) / 24000
                sf.write(out_path, audio, 24000)
                done += 1
                elapsed = time.time() - t0
                log(f"    [{done}/{n_total}] {label}: {dur:.1f}s audio in {elapsed:.1f}s")
                report_rows.append(
                    f"| {passage_name} | {es} | {beta} | {dur:.1f}s | {out_name} |"
                )
            except Exception as exc:
                msg = f"{out_name}: {exc}"
                log(f"    ERROR {msg}", level="ERROR")
                errors.append(msg)
                report_rows.append(
                    f"| {passage_name} | {es} | {beta} | ERROR | {out_name} |"
                )

total_elapsed = time.time() - sweep_start
log(f"  Sweep done in {total_elapsed/60:.1f} min: {done}/{n_total} OK, {len(errors)} errors")

# ===========================================================================
# Write report
# ===========================================================================
report = [
    "# Phase 4A: StyleTTS2 Style Probe Report",
    "",
    f"Reference: clip_56_200s_15s.wav (first 10s, trimmed)",
    f"alpha = {ALPHA}  (timbre lock)",
    f"diffusion_steps = {DIFFUSION_STEPS}",
    "",
    "## Results",
    "",
    "| Passage | embedding_scale | beta | Duration | File |",
    "|---------|----------------|------|----------|------|",
] + report_rows + [
    "",
    "## Errors",
    "",
] + ([f"- {e}" for e in errors] if errors else ["None."]) + [
    "",
    "## Gate G4A (human evaluation)",
    "",
    "Compare for each passage:",
    "  LOW:  es=0.5, beta=0.3 → p01_calm_es0.5_b0.3.wav",
    "  HIGH: es=2.0, beta=0.9 → p01_calm_es2.0_b0.9.wav",
    "",
    "PASS: low vs high sounds noticeably different in pacing/intensity/pitch range.",
    "FAIL: all 16 combos sound essentially identical.",
    "",
    "If PASS → Phase 4B (Modal A10G finetune, needs new account)",
    "If FAIL → Plan C: F5-TTS",
]

report_path = os.path.join(OUTPUT_DIR, "eval_report.md")
with open(report_path, "w") as f:
    f.write("\n".join(report))

log(f"=== DONE: {done}/{n_total} generated, {len(errors)} errors ===")
log(f"Output: {OUTPUT_DIR}/")
log(f"Log:    {_LOG_PATH}")
if _log_file:
    _log_file.close()
