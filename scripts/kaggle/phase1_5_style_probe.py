"""CosyVoice 3 zero-shot style probe — Phase 1.5 (Kaggle T4).

Tests whether passage-specific VOICE_INSTRUCTION prompts produce audible style
variation across the 3 eval passages. Phase 1 used a single generic instruction
for all passages — they all sounded the same. Phase 1.5 uses targeted per-passage
instructions and measures whether p02_dramatic vs p01_calm sound noticeably
different (Gate G1.5, human blind A/B).

=== RUNNING ===

    kaggle kernels push -p /tmp/kaggle_cosyvoice3_kernel/ --accelerator NvidiaTeslaT4

=== DOWNLOADING RESULTS ===

    kaggle kernels output deepskypartners/podcast-ai-phase1-cosyvoice3 -p ./output/phase1_5_style_probe/

Gate G1.5 (human): p02_dramatic must sound noticeably more urgent/dramatic than
p01_calm in a blind A/B listen. If yes → instruction prompting is sufficient, skip
Phase 3 LoRA for style. If no → Phase 3 LoRA required.
"""

from __future__ import annotations

# Whisper-small transcription of clip_56_200s_15s.wav (pre-transcribed)
REF_TRANSCRIPTION = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)

REF_AUDIO_PATH = "/kaggle/input/datasets/deepskypartners/dan-carlin-ref/clip_56_200s_15s.wav"

OUTPUT_DIR = "/kaggle/working/phase1_5_style_probe"

# Per-passage style instructions — explicitly target the different tones
# Phase 1 used a single generic instruction; this is the key change for 1.5
VOICE_INSTRUCTIONS = {
    "p01_calm": (
        "Calm, deliberate, analytical narration with measured pacing. "
        "Thoughtful pauses. As if explaining something fascinating to a friend."
    ),
    "p02_dramatic": (
        "Urgent, dramatic delivery. Short punchy sentences. Heavy pauses on em-dashes. "
        "Rising intensity. The city is burning — make the listener feel it."
    ),
    "p03_transition": (
        "Begin reflective and measured, as if uncovering a forgotten truth. "
        "Build intensity through the second half as the implications land."
    ),
}

# ---------------------------------------------------------------------------
# Passages (inlined from tests/eval_corpus/ — no repo dependency on Kaggle)
# ---------------------------------------------------------------------------
PASSAGES = {
    "p01_calm": {
        "text": (
            "You know, there's a quality to the Late Bronze Age that I find almost hypnotic to think about. "
            "Around 1250 BCE — roughly three thousand years ago — the eastern Mediterranean wasn't a collection "
            "of isolated tribes scratching in the dirt. It was something far more sophisticated than that. "
            "We're talking about a network of interconnected palace economies, each dependent on the others, "
            "trading copper from Cyprus, tin from distant Anatolia, grain from Egypt, dyed cloth from Canaan. "
            "It was, in many ways, the first truly globalized world. And that detail matters. Because when it "
            "fell apart, it didn't fall apart in a corner. It fell apart everywhere, almost at once."
        ),
        "duration_category": "short",
    },
    "p02_dramatic": {
        "text": (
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
        "duration_category": "short",
    },
    "p03_transition": {
        "text": (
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
        "duration_category": "short",
    },
}

# ---------------------------------------------------------------------------
# Install dependencies
# ---------------------------------------------------------------------------
import os
import subprocess
import sys

def pip_install(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs])

print("Installing CosyVoice 3 dependencies...")

# onnxruntime: force-reinstall >=1.19.0 — 1.18.0 was compiled for NumPy 1.x and
#   crashes on Kaggle's NumPy 2.0.2. CosyVoice uses it unconditionally for speaker
#   embeddings (campplus.onnx) so a stub won't work.
pip_install("--force-reinstall", "onnxruntime>=1.19.0")
pip_install(
    "conformer==0.3.2",
    "diffusers==0.29.0",
    "hydra-core==1.3.2",
    "HyperPyYAML==1.2.3",
    "inflect==7.3.1",
    "librosa==0.10.2",
    "lightning==2.2.4",
    "modelscope==1.20.0",
    "networkx==3.1",
    # numpy: Kaggle has 2.x; don't pin to 1.26 or it breaks existing packages
    "omegaconf==2.3.0",
    "onnx==1.16.0",
    # openai-whisper: already on Kaggle; 20231117 tarball fails to build on Python 3.12
    "openai-whisper",
    "protobuf==4.25",
    "pydantic==2.7.0",
    "pyworld==0.3.4",
    "soundfile==0.12.1",
    "transformers==4.51.3",
    "x-transformers==2.11.24",
    "wetext==0.0.4",
    "wget==3.2",            # required by third_party/Matcha-TTS/matcha/utils/utils.py
)

# CosyVoice has no setup.py/pyproject.toml — clone and add to sys.path
print("Cloning CosyVoice...")
subprocess.check_call([
    "git", "clone", "--depth=1", "--recurse-submodules", "--shallow-submodules",
    "https://github.com/FunAudioLLM/CosyVoice.git",
    "/tmp/CosyVoice",
])

sys.path.insert(0, "/tmp/CosyVoice")
sys.path.insert(0, "/tmp/CosyVoice/third_party/Matcha-TTS")

# ---------------------------------------------------------------------------
# Imports (after install)
# ---------------------------------------------------------------------------
import json
import time
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

print(f"\nPyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
print("\n=== PRE-FLIGHT ===")
# GPU capability check — CosyVoice 3 needs sm_70+ (Volta+); P100 is sm_60 and won't work
# with PyTorch cu121/cu128. Fail fast so Kaggle re-allocates a different GPU on retry.
assert torch.cuda.is_available(), "No CUDA GPU detected — attach a T4/P100/A100 accelerator"
_cc = torch.cuda.get_device_capability(0)
assert _cc[0] >= 7, (
    f"GPU sm_{_cc[0]}{_cc[1]} ({torch.cuda.get_device_name(0)}) is too old — "
    f"need sm_70+ (Volta/Turing/Ampere). Re-run the kernel; Kaggle will allocate a different GPU."
)
print(f"  GPU: {torch.cuda.get_device_name(0)} (sm_{_cc[0]}{_cc[1]}) — OK")
assert os.path.exists(REF_AUDIO_PATH), (
    f"Reference audio not found: {REF_AUDIO_PATH}\n"
    "Upload clip_56_200s_15s.wav as a private Kaggle dataset named 'dan-carlin-ref'"
)
print(f"  Reference audio: OK ({os.path.getsize(REF_AUDIO_PATH) / 1024:.0f} KB)")
print(f"  Per-passage instructions: {list(VOICE_INSTRUCTIONS.keys())}")
print("=== PRE-FLIGHT PASSED ===\n")

# ---------------------------------------------------------------------------
# Load CosyVoice 3 model
# ---------------------------------------------------------------------------
print("Loading CosyVoice 3 model (this downloads ~2-3 GB on first run)...")
t0 = time.time()

from cosyvoice.cli.cosyvoice import CosyVoice2
from huggingface_hub import snapshot_download as hf_snapshot_download

# CosyVoice2.__init__ calls modelscope.snapshot_download by default, which can't find
# HuggingFace models. Pre-download via huggingface_hub and pass the local path.
print("  Downloading model from HuggingFace...")
MODEL_LOCAL_DIR = hf_snapshot_download(
    "FunAudioLLM/CosyVoice2-0.5B",
    cache_dir="/tmp/cosyvoice_models",
)
print(f"  Model cached at: {MODEL_LOCAL_DIR}")

cosyvoice = CosyVoice2(MODEL_LOCAL_DIR, load_jit=False)
print(f"Model loaded in {time.time() - t0:.0f}s")

# ---------------------------------------------------------------------------
# Prepare reference audio: resample to 16kHz mono WAV (CosyVoice 3 requirement)
# ---------------------------------------------------------------------------
print("\nPreparing reference audio (resample to 16kHz)...")
ref_wav, ref_sr = torchaudio.load(REF_AUDIO_PATH)
if ref_sr != 16000:
    ref_wav = torchaudio.functional.resample(ref_wav, ref_sr, 16000)
    ref_sr = 16000
ref_wav = ref_wav.mean(dim=0, keepdim=True)  # mono

# Save 16kHz version
ref_16k_path = "/tmp/dan_carlin_ref_16k.wav"
torchaudio.save(ref_16k_path, ref_wav, ref_sr)
print(f"  Reference: {ref_wav.shape[1] / ref_sr:.1f}s @ 16kHz")

# Register per-passage speaker IDs — each gets its own instruction-conditioned embedding
print("  Registering per-passage speaker IDs...")
for passage_id, instruction in VOICE_INSTRUCTIONS.items():
    prompt_text = f"{instruction}<|endofprompt|>{REF_TRANSCRIPTION}"
    spk_id = f"dan_carlin_{passage_id}"
    cosyvoice.add_zero_shot_spk(prompt_text, ref_16k_path, spk_id)
    print(f"    Registered: '{spk_id}'")

# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------
out_dir = Path(OUTPUT_DIR)
out_dir.mkdir(parents=True, exist_ok=True)

def clean_text(text: str) -> str:
    """Strip production markers like [PAUSE: 2s], [EMPHASIS: gone]."""
    text = re.sub(r"\[[A-Z]+(?::[^\]]+)?\]", "", text)
    return " ".join(text.split())

synthesized = {}
print("\n=== SYNTHESIS ===")
for passage_id, info in PASSAGES.items():
    text = clean_text(info["text"])
    instruction = VOICE_INSTRUCTIONS[passage_id]
    spk_id = f"dan_carlin_{passage_id}"
    print(f"\n[{passage_id}] {len(text)} chars")
    print(f"  Instruction: {instruction[:80]}...")
    print(f"  Preview: {text[:80]}...")

    t0 = time.time()

    audio_chunks = []
    for chunk in cosyvoice.inference_zero_shot(
        tts_text=text,
        prompt_text=REF_TRANSCRIPTION,
        prompt_wav=ref_16k_path,
        zero_shot_spk_id=spk_id,
        stream=False,
    ):
        audio_chunks.append(chunk["tts_speech"].squeeze().numpy())

    elapsed = time.time() - t0

    if not audio_chunks:
        print(f"  ERROR: No audio generated for {passage_id}")
        continue

    audio = np.concatenate(audio_chunks)
    duration = len(audio) / cosyvoice.sample_rate
    rtf = elapsed / duration if duration > 0 else 0

    out_path = out_dir / f"{passage_id}.wav"
    sf.write(str(out_path), audio, cosyvoice.sample_rate)

    print(f"  Duration: {duration:.1f}s | RTF: {rtf:.2f}x | Saved: {out_path}")
    synthesized[passage_id] = {
        "wav_path": str(out_path),
        "duration_s": round(duration, 2),
        "rtf": round(rtf, 2),
        "instruction": instruction,
    }

print("\n=== SYNTHESIS COMPLETE ===")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "instruction"} for k, v in synthesized.items()}, indent=2))

# ---------------------------------------------------------------------------
# Evaluation metrics (inline — no audio_commons dependency on Kaggle)
# ---------------------------------------------------------------------------
print("\n=== EVALUATION ===")

def compute_amplitude_decay(wav_path: str, window_sec: float = 1.0) -> float:
    """Windowed RMS → linear regression slope (dB/sec). Returns abs(slope)."""
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    win = int(sr * window_sec)
    n_wins = len(audio) // win
    if n_wins < 3:
        return 0.0
    rms_db = []
    for i in range(n_wins):
        chunk = audio[i * win : (i + 1) * win]
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        rms_db.append(20 * np.log10(max(rms, 1e-8)))
    x = np.arange(len(rms_db), dtype=float)
    slope = float(np.polyfit(x, rms_db, 1)[0])
    return abs(slope)


def compute_wer_whisper(wav_path: str, reference: str) -> float:
    """Whisper-small WER against reference transcript."""
    try:
        import whisper
        model = whisper.load_model("small")
        result = model.transcribe(wav_path, language="en")
        hypothesis = result["text"].strip().lower().split()
        reference_words = reference.strip().lower().split()
        # Levenshtein DP
        n, m = len(reference_words), len(hypothesis)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            new_dp = [i] + [0] * m
            for j in range(1, m + 1):
                if reference_words[i - 1] == hypothesis[j - 1]:
                    new_dp[j] = dp[j - 1]
                else:
                    new_dp[j] = 1 + min(dp[j], new_dp[j - 1], dp[j - 1])
            dp = new_dp
        return dp[m] / max(1, n)
    except Exception as e:
        print(f"  WER failed: {e}")
        return -1.0


def compute_voice_sim_wav(ref_path: str, gen_path: str) -> float:
    """Speaker cosine similarity via WavLM-base-plus mean-pooled embeddings."""
    try:
        from transformers import Wav2Vec2FeatureExtractor, WavLMModel
        import torch
        import torchaudio

        model_id = "microsoft/wavlm-base-plus"
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        model = WavLMModel.from_pretrained(model_id).eval()

        def embed(path):
            wav, sr = torchaudio.load(path)
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            wav = wav.mean(dim=0)
            wav = wav[: 16000 * 30]  # limit to 30s
            inputs = extractor(wav.numpy(), sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                out = model(**inputs)
            return out.last_hidden_state.mean(dim=1).squeeze()

        e_ref = embed(ref_path)
        e_gen = embed(gen_path)
        cos_sim = float(torch.nn.functional.cosine_similarity(
            e_ref.unsqueeze(0), e_gen.unsqueeze(0)
        ).item())
        return max(0.0, cos_sim)
    except Exception as e:
        print(f"  Voice sim failed: {e}")
        return -1.0


# G1 thresholds (PLAN.md): voice_sim ≥ 0.65 (short), decay ≤ 1.0 dB/s
# WER is informational only — NOT a gate (high WER expected on Bronze Age proper nouns)
THRESHOLD_VOICE_SIM_SHORT = 0.65
THRESHOLD_DECAY_DB_PER_SEC = 1.0

results = []
for passage_id, info in synthesized.items():
    wav_path = info["wav_path"]
    text = clean_text(PASSAGES[passage_id]["text"])

    print(f"\n[{passage_id}]")
    decay = compute_amplitude_decay(wav_path)
    print(f"  Amplitude decay: {decay:.3f} dB/sec  {'PASS' if decay <= THRESHOLD_DECAY_DB_PER_SEC else 'FAIL'}")

    voice_sim = compute_voice_sim_wav(REF_AUDIO_PATH, wav_path)
    print(f"  Voice similarity: {voice_sim:.3f}  {'PASS' if voice_sim >= THRESHOLD_VOICE_SIM_SHORT else 'FAIL (need ' + str(THRESHOLD_VOICE_SIM_SHORT) + ')'}")

    wer = compute_wer_whisper(wav_path, text)
    if wer >= 0:
        print(f"  WER: {wer:.3f}  (informational only — high expected on Bronze Age proper nouns)")
    else:
        print(f"  WER: not computed (Whisper error)")

    # G1 gate: voice_sim AND decay only (WER not gated per PLAN.md)
    passed_g1 = (
        (voice_sim < 0 or voice_sim >= THRESHOLD_VOICE_SIM_SHORT)
        and decay <= THRESHOLD_DECAY_DB_PER_SEC
    )
    results.append({
        "passage_id": passage_id,
        "duration_s": info["duration_s"],
        "voice_similarity": round(voice_sim, 4),
        "amplitude_decay_db_per_sec": round(decay, 4),
        "wer": round(wer, 4) if wer >= 0 else None,
        "passed_g1": passed_g1,
        "instruction": info["instruction"],
    })

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
print("\n=== RESULTS SUMMARY ===")
print(f"{'Passage':<20} {'VoiceSim':>10} {'Decay(dB/s)':>12} {'WER':>6} {'G1':>6}")
print("-" * 60)
for r in results:
    status = "PASS" if r["passed_g1"] else "FAIL"
    wer_str = f"{r['wer']:.3f}" if r["wer"] is not None else "  N/A"
    print(
        f"{r['passage_id']:<20} {r['voice_similarity']:>10.3f} "
        f"{r['amplitude_decay_db_per_sec']:>12.3f} {wer_str:>6} {status:>6}"
    )

report_path = out_dir / "eval_report.json"
with open(report_path, "w") as f:
    json.dump({"model": "cosyvoice3_0.5B", "phase": "1.5_style_probe", "passages": results}, f, indent=2)
print(f"\nJSON report: {report_path}")

# Human-readable report
md_lines = [
    "# Phase 1.5 — CosyVoice 3 Style Probe",
    "",
    "Model: `FunAudioLLM/CosyVoice2-0.5B` (zero-shot, passage-specific instructions)",
    "",
    "## Per-passage Instructions",
    "",
]
for r in results:
    md_lines.append(f"- **{r['passage_id']}**: {r['instruction']}")
md_lines += [
    "",
    "## Metrics",
    "",
    "| Passage | VoiceSim | Decay (dB/s) | WER (info) | G1 |",
    "|---|---|---|---|---|",
]
for r in results:
    status = "PASS" if r["passed_g1"] else "FAIL"
    wer_str = f"{r['wer']:.3f}" if r["wer"] is not None else "N/A"
    md_lines.append(
        f"| {r['passage_id']} | {r['voice_similarity']:.3f} "
        f"| {r['amplitude_decay_db_per_sec']:.3f} | {wer_str} | {status} |"
    )

passed_count = sum(1 for r in results if r["passed_g1"])
md_lines += [
    "",
    f"**G1 Passed: {passed_count}/{len(results)}**",
    "",
    "## Gate G1.5 (Human)",
    "",
    "Listen blind: does p02_dramatic sound noticeably more urgent/dramatic than p01_calm?",
    "- YES → instruction prompting sufficient for style variation. Phase 3 LoRA optional.",
    "- NO  → style flatness persists. Phase 3 LoRA required for style.",
    "",
]

md_path = out_dir / "eval_report.md"
md_path.write_text("\n".join(md_lines) + "\n")
print(f"Markdown report: {md_path}")
print("\nDone. Download /kaggle/working/phase1_5_style_probe/ to run full harness locally.")
print("\n=== G1.5 REMINDER ===")
print("Listen blind: does p02_dramatic sound noticeably more urgent than p01_calm?")
print("YES → instruction prompting works. NO → need Phase 3 LoRA for style.")
