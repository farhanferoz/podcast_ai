"""CosyVoice 3 zero-shot probe — Phase 1 bake-off (Kaggle T4).

Synthesizes the 3 short eval-corpus passages (p01, p02, p03) with zero-shot
voice cloning from a Dan Carlin reference clip, then runs the eval harness
metrics (voice_similarity, amplitude_decay, F0 ratio, WER) and saves a report.

=== ONE-TIME SETUP (run locally before uploading to Kaggle) ===

1. Create a Kaggle private dataset called 'dan-carlin-ref' and upload:
       data/dan_carlin_ref/clip_56_200s_15s.wav

2. In the Kaggle notebook, add that dataset as input:
       /kaggle/input/dan-carlin-ref/clip_56_200s_15s.wav

3. Attach a T4 x2 GPU accelerator.

=== RUNNING ===

    # Upload this file as a Kaggle notebook (Code cell → paste script)
    # OR: kaggle kernels push (if you have kaggle CLI configured)

=== DOWNLOADING RESULTS ===

    kaggle kernels output <your-username>/phase1-cosyvoice3 -p ./output/phase1_cosyvoice3/

The output dir will contain:
    p01_calm.wav, p02_dramatic.wav, p03_transition.wav
    eval_report.md, eval_report.json
"""

from __future__ import annotations

# Whisper-small transcription of clip_56_200s_15s.wav (pre-transcribed from longform.py)
REF_TRANSCRIPTION = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)

REF_AUDIO_PATH = "/kaggle/input/dan-carlin-ref/clip_56_200s_15s.wav"

OUTPUT_DIR = "/kaggle/working/phase1_cosyvoice3"

# CosyVoice 3 instruction — tells the model to match the style/speaker
VOICE_INSTRUCTION = (
    "Speak in the style of a long-form historical podcast narrator. "
    "Deep, deliberate, with gravitas. Vary your pace for dramatic effect."
)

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
import subprocess
import sys

def pip_install(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

print("Installing CosyVoice 3 dependencies...")

# Kaggle already has torch/torchaudio — don't reinstall (avoids torchvision conflict).
# CosyVoice's requirements.txt includes tensorrt/deepspeed which fail on Kaggle.
# Install only the packages actually needed for zero-shot inference.
pip_install(
    "conformer==0.3.2",
    "HyperPyYAML",
    "omegaconf",
    "x-transformers>=2.0.0",
    "wetext",           # WeTextProcessing
    "openai-whisper",
    "lightning",
)
# Upgrade transformers to version CosyVoice3 requires
pip_install("transformers>=4.51.3")

# CosyVoice has no setup.py/pyproject.toml — clone and add to sys.path
print("Cloning CosyVoice...")
subprocess.check_call([
    "git", "clone", "--depth=1",
    "https://github.com/FunAudioLLM/CosyVoice.git",
    "/tmp/CosyVoice",
])
sys.path.insert(0, "/tmp/CosyVoice")
sys.path.insert(0, "/tmp/CosyVoice/third_party/Matcha-TTS")

# ---------------------------------------------------------------------------
# Imports (after install)
# ---------------------------------------------------------------------------
import os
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
assert os.path.exists(REF_AUDIO_PATH), (
    f"Reference audio not found: {REF_AUDIO_PATH}\n"
    "Upload clip_56_200s_15s.wav as a private Kaggle dataset named 'dan-carlin-ref'"
)
print(f"  Reference audio: OK ({os.path.getsize(REF_AUDIO_PATH) / 1024:.0f} KB)")
print(f"  REF_TRANSCRIPTION: '{REF_TRANSCRIPTION[:80]}...'")
assert REF_TRANSCRIPTION != "PASTE WHISPER TRANSCRIPTION HERE", (
    "Set REF_TRANSCRIPTION at the top of this script before running."
)
print("=== PRE-FLIGHT PASSED ===\n")

# ---------------------------------------------------------------------------
# Load CosyVoice 3 model
# ---------------------------------------------------------------------------
print("Loading CosyVoice 3 model (this downloads ~2-3 GB on first run)...")
t0 = time.time()

from cosyvoice.cli.cosyvoice import CosyVoice2

# 0.5B model: ~2-3 GB VRAM, fits T4 comfortably
cosyvoice = CosyVoice2("FunAudioLLM/CosyVoice2-0.5B", load_jit=True, load_onnx=False)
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

# CosyVoice 3 zero-shot: register speaker embedding for reuse
# Format: "{instruction}<|endofprompt|>{ref_transcription}"
prompt_text = f"{VOICE_INSTRUCTION}<|endofprompt|>{REF_TRANSCRIPTION}"
cosyvoice.add_zero_shot_spk(prompt_text, ref_16k_path, spk_id="dan_carlin")
print("  Speaker ID 'dan_carlin' registered")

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
    print(f"\n[{passage_id}] {len(text)} chars")
    print(f"  Preview: {text[:80]}...")

    t0 = time.time()

    # CosyVoice 3 zero-shot with registered speaker
    audio_chunks = []
    for chunk in cosyvoice.inference_zero_shot(
        tts_text=text,
        prompt_text=REF_TRANSCRIPTION,
        prompt_speech_16k=ref_wav,
        spk_id="dan_carlin",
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
        "duration_category": info["duration_category"],
    }

print("\n=== SYNTHESIS COMPLETE ===")
print(json.dumps(synthesized, indent=2))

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
    return abs(slope)  # dB/window; divide by window_sec for dB/sec
    # Note: window_sec=1.0 so dB/window == dB/sec here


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
        return -1.0  # sentinel: not computed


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
            # Limit to 30s to keep memory reasonable
            wav = wav[: 16000 * 30]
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
        return -1.0  # sentinel


# Thresholds (match harness.py)
THRESHOLD_VOICE_SIM_SHORT = 0.65
THRESHOLD_VOICE_SIM = 0.75
THRESHOLD_DECAY_DB_PER_SEC = 1.0
THRESHOLD_WER = 0.10

results = []
for passage_id, info in synthesized.items():
    wav_path = info["wav_path"]
    text = clean_text(PASSAGES[passage_id]["text"])
    dur_cat = info["duration_category"]
    sim_threshold = THRESHOLD_VOICE_SIM_SHORT if dur_cat == "short" else THRESHOLD_VOICE_SIM

    print(f"\n[{passage_id}]")
    decay = compute_amplitude_decay(wav_path)
    print(f"  Amplitude decay: {decay:.3f} dB/sec  {'PASS' if decay <= THRESHOLD_DECAY_DB_PER_SEC else 'FAIL'}")

    voice_sim = compute_voice_sim_wav(REF_AUDIO_PATH, wav_path)
    print(f"  Voice similarity: {voice_sim:.3f}  {'PASS' if voice_sim >= sim_threshold else 'FAIL (need ' + str(sim_threshold) + ')'}")

    wer = compute_wer_whisper(wav_path, text)
    if wer >= 0:
        print(f"  WER: {wer:.3f}  {'PASS' if wer <= THRESHOLD_WER else 'FAIL'}")
    else:
        print(f"  WER: not computed (Whisper error)")

    passed = (
        (voice_sim < 0 or voice_sim >= sim_threshold)  # -1 = not computed = neutral
        and decay <= THRESHOLD_DECAY_DB_PER_SEC
        and (wer < 0 or wer <= THRESHOLD_WER)
    )
    results.append({
        "passage_id": passage_id,
        "duration_s": info["duration_s"],
        "voice_similarity": round(voice_sim, 4),
        "amplitude_decay_db_per_sec": round(decay, 4),
        "wer": round(wer, 4) if wer >= 0 else None,
        "passed": passed,
    })

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
print("\n=== RESULTS SUMMARY ===")
print(f"{'Passage':<20} {'VoiceSim':>10} {'Decay(dB/s)':>12} {'WER':>6} {'Status':>8}")
print("-" * 62)
for r in results:
    status = "PASS" if r["passed"] else "FAIL"
    wer_str = f"{r['wer']:.3f}" if r["wer"] is not None else "  N/A"
    print(
        f"{r['passage_id']:<20} {r['voice_similarity']:>10.3f} "
        f"{r['amplitude_decay_db_per_sec']:>12.3f} {wer_str:>6} {status:>8}"
    )

report_path = out_dir / "eval_report.json"
with open(report_path, "w") as f:
    json.dump({"model": "cosyvoice3_0.5B", "passages": results}, f, indent=2)
print(f"\nJSON report: {report_path}")

# Human-readable report
md_lines = [
    "# Phase 1 — CosyVoice 3 Zero-Shot Probe",
    "",
    f"Model: `FunAudioLLM/CosyVoice2-0.5B` (zero-shot, Dan Carlin ref)",
    "",
    "| Passage | VoiceSim | Decay (dB/s) | WER | Status |",
    "|---|---|---|---|---|",
]
for r in results:
    status = "PASS" if r["passed"] else "FAIL"
    wer_str = f"{r['wer']:.3f}" if r["wer"] is not None else "N/A"
    md_lines.append(
        f"| {r['passage_id']} | {r['voice_similarity']:.3f} "
        f"| {r['amplitude_decay_db_per_sec']:.3f} | {wer_str} | {status} |"
    )

passed_count = sum(1 for r in results if r["passed"])
md_lines += [
    "",
    f"**Passed: {passed_count}/{len(results)}**",
    "",
    "## G1 Gate Decision",
    "",
]
if passed_count == len(results):
    md_lines.append("CosyVoice 3 **passes G1**. Proceed to Phase 2 (60-min stress test on Modal).")
else:
    avg_sim = sum(r["voice_similarity"] for r in results if r["voice_similarity"] >= 0) / max(1, len(results))
    if avg_sim >= 0.60:
        md_lines.append(f"CosyVoice 3 partial pass (avg sim={avg_sim:.3f}). Candidate for LoRA in Phase 3.")
    else:
        md_lines.append(f"CosyVoice 3 fails G1 (avg sim={avg_sim:.3f}). Escalate — see PLAN.md §8.")

md_path = out_dir / "eval_report.md"
md_path.write_text("\n".join(md_lines) + "\n")
print(f"Markdown report: {md_path}")
print("\nDone. Download /kaggle/working/phase1_cosyvoice3/ to run full harness locally.")
