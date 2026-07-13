"""Autoresearch-driven fine-tuning: train → evaluate → decide → repeat.

Trains one epoch at a time, evaluates with composite metric
(WavLM * 0.6 + UTMOS/5 * 0.4), stops when quality plateaus or degrades.

Resume-safe: reads checkpoint state to continue from last completed epoch.

Run: cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/autoresearch_train.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Configuration
REPO_ROOT = Path(__file__).parent.parent
TRAIN_JSONL = REPO_ROOT / "data/dan_carlin_training/train_icl.jsonl"
OUTPUT_DIR = REPO_ROOT / "output/dan_carlin_fullsft_icl"
REF_AUDIO = REPO_ROOT / "data/dan_carlin_ref/clip_56_200s_15s.wav"
STATE_FILE = OUTPUT_DIR / "autoresearch_state.json"

MAX_EPOCHS = 10
PATIENCE = 2  # Stop after this many epochs without improvement
LR = 2e-6
BATCH_SIZE = 1  # Full SFT uses ~27GB for optimizer states; bs=1 keeps activations small
GRAD_ACCUM = 16  # Effective BS=16
USE_LORA = False  # Full SFT — better results than LoRA per community consensus

# Composite metric weights (from config/evaluation.yaml)
WAVLM_WEIGHT = 0.6
MOS_WEIGHT = 0.4

TEST_TEXTS = [
    (
        "benchmark",
        "Now imagine you are a Roman legionary, standing on the banks of the Thames "
        "in 43 AD. You have marched from the coast, you have fought your way through "
        "hostile territory, and now you are looking at this river crossing and "
        "thinking — this is it. This is where we build."
    ),
    (
        "dramatic",
        "The fall of Constantinople in 1453 was one of those moments where the entire "
        "trajectory of civilization changes. The Ottoman cannons are pounding the walls, "
        "the last Roman Emperor is fighting on the ramparts, and fifteen hundred years "
        "of history is about to come crashing down."
    ),
    (
        "question",
        "What would YOU have done? If you were that engineer, standing in the mud, "
        "with hostile Britons on the other side, would you have seen it?"
    ),
]


def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"epochs": {}, "best_epoch": -1, "best_metric": 0.0, "status": "running"}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def train_one_epoch(epoch: int, total_epochs_so_far: int) -> float:
    """Train for 1 epoch. Returns avg loss."""
    print(f"\n{'='*60}")
    print(f"TRAINING EPOCH {epoch}")
    print(f"{'='*60}")

    cmd = [
        sys.executable, str(REPO_ROOT / "scripts/finetune_icl.py"),
        "--train_jsonl", str(TRAIN_JSONL),
        "--output_model_path", str(OUTPUT_DIR),
        "--num_epochs", str(epoch + 1),
        "--batch_size", str(BATCH_SIZE),
        "--lr", str(LR),
        "--grad_accum", str(GRAD_ACCUM),
        "--no_freeze_code_predictor",
        "--sub_talker_weight", "0.3",
        "--log_every", "20",
        "--ntfy_topic", "podcast-ai-dan-carlin",
    ]
    if USE_LORA:
        cmd.append("--use_lora")
    else:
        cmd.append("--no_lora")

    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT.parent))
    print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
    if result.returncode != 0:
        print(f"TRAINING FAILED:\n{result.stderr[-1000:]}")
        return -1.0

    # Extract avg loss from output
    for line in reversed(result.stdout.split("\n")):
        if "Avg loss:" in line:
            loss = float(line.split("Avg loss:")[-1].strip())
            return loss
    # No training happened — epoch was already completed
    if "already done" in result.stdout:
        return 0.0
    return -1.0


REF_TEXT = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)


def compute_wer(reference_text: str, audio_path) -> float:
    """Whisper WER — lower is better (0 = perfect)."""
    import whisper
    wh_model = whisper.load_model("base", device="cpu")
    result = wh_model.transcribe(str(audio_path), language="en")
    hypothesis = result["text"].strip().lower()
    ref_words = reference_text.lower().split()
    hyp_words = hypothesis.split()

    r, h = len(ref_words), len(hyp_words)
    d = [[0] * (h + 1) for _ in range(r + 1)]
    for i in range(r + 1):
        d[i][0] = i
    for j in range(h + 1):
        d[0][j] = j
    for i in range(1, r + 1):
        for j in range(1, h + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    wer = d[r][h] / max(r, 1)
    return round(wer, 3)


def evaluate_checkpoint(epoch: int) -> dict:
    """Generate test audio and run 5-gate evaluation pipeline per checkpoint.

    Gates:
    1. Garbage gate (duration + RMS)
    2. WER / Intelligibility (Whisper)
    3. WavLM speaker similarity
    4. UTMOS naturalness
    5. Prosody (F0 + energy ratios)
    """
    import torch
    import soundfile as sf
    from audio_commons.evaluation.quality_gates import garbage_gate
    from audio_commons.evaluation.wavlm_similarity import compute_wavlm_similarity
    from audio_commons.evaluation.prosody import compare_prosody
    from podcast_ai.evaluation.naturalness import compute_naturalness_mos

    ckpt = OUTPUT_DIR / f"checkpoint-epoch-{epoch}"
    if not ckpt.exists():
        return {"error": f"checkpoint not found: {ckpt}"}

    print(f"\n--- Evaluating epoch {epoch} (5-gate pipeline) ---")

    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(str(ckpt), device_map="xpu:0", dtype=torch.bfloat16)

    results = {}
    wavlm_scores = []
    mos_scores = []
    wer_scores = []
    garbage_failures = 0

    for name, text in TEST_TEXTS:
        wav_path = OUTPUT_DIR / f"eval_epoch{epoch}_{name}.wav"

        # Generate audio — always use ICL mode (voice_clone with x_vector_only_mode=False)
        if not wav_path.exists():
            wavs, sr = model.generate_voice_clone(
                text=text, language="English",
                ref_audio=str(REF_AUDIO),
                ref_text=REF_TEXT,
                x_vector_only_mode=False,
                max_new_tokens=int(len(text) * 2.0),
            )
            sf.write(str(wav_path), wavs[0], sr)

        # Gate 1: Garbage gate
        passed, reason = garbage_gate(wav_path)
        if not passed:
            print(f"  {name}: GARBAGE GATE FAILED — {reason}")
            garbage_failures += 1
            results[name] = {"garbage_gate": reason, "duration": 0, "wavlm": 0,
                             "mos": 0, "wer": 1.0, "f0_ratio": 0, "energy_ratio": 0}
            wavlm_scores.append(0)
            mos_scores.append(0)
            wer_scores.append(1.0)
            continue

        data, sr = sf.read(str(wav_path))
        dur = len(data) / sr

        # Gate 2: WER
        wer = compute_wer(text, wav_path)
        wer_scores.append(wer)

        # Gate 3: WavLM similarity
        sim = compute_wavlm_similarity(REF_AUDIO, wav_path, device="cpu")
        wavlm_scores.append(sim)

        # Gate 4: UTMOS naturalness
        mos = compute_naturalness_mos(wav_path)
        mos_scores.append(mos)

        # Gate 5: Prosody
        try:
            pros = compare_prosody(REF_AUDIO, wav_path)
            f0r = pros.f0_std_ratio
            er = pros.energy_std_ratio
        except Exception:
            f0r = er = 0.0

        results[name] = {
            "duration": round(dur, 1),
            "wer": wer,
            "wavlm": round(sim, 3),
            "mos": round(mos, 2),
            "f0_ratio": round(f0r, 2),
            "energy_ratio": round(er, 2),
        }
        print(f"  {name}: dur={dur:.1f}s, WER={wer:.3f}, WavLM={sim:.3f}, "
              f"MOS={mos:.2f}, F0r={f0r:.2f}, Er={er:.2f}")

    del model
    torch.xpu.empty_cache()

    # If all texts failed garbage gate, mark as collapsed
    if garbage_failures == len(TEST_TEXTS):
        results["avg_wavlm"] = 0
        results["avg_mos"] = 0
        results["avg_wer"] = 1.0
        results["composite"] = 0.0
        results["model_collapsed"] = True
        print(f"  MODEL COLLAPSED — all test texts failed garbage gate")
        return results

    # Compute aggregates
    avg_wavlm = sum(wavlm_scores) / len(wavlm_scores)
    avg_mos = sum(mos_scores) / len(mos_scores)
    avg_wer = sum(wer_scores) / len(wer_scores)

    # Composite with WER penalty
    composite = avg_wavlm * WAVLM_WEIGHT + (avg_mos / 5.0) * MOS_WEIGHT
    if avg_wer >= 0.30:
        print(f"  WER PENALTY: avg_wer={avg_wer:.3f} >= 0.30, halving composite")
        composite *= 0.5

    results["avg_wavlm"] = round(avg_wavlm, 3)
    results["avg_mos"] = round(avg_mos, 2)
    results["avg_wer"] = round(avg_wer, 3)
    results["composite"] = round(composite, 4)

    print(f"  COMPOSITE: {composite:.4f} (WavLM={avg_wavlm:.3f}, MOS={avg_mos:.2f}, WER={avg_wer:.3f})")
    return results


def main():
    state = load_state()
    # Memory Pre-flight Check
    preflight_cmd = [sys.executable, str(REPO_ROOT / "scripts/memory_preflight.py"), "4"]
    preflight = subprocess.run(preflight_cmd)
    if preflight.returncode != 0:
        print("\nPre-flight check failed. Aborting training for safety.")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Training data: {TRAIN_JSONL}")
    with open(TRAIN_JSONL) as f:
        n_samples = sum(1 for _ in f)
    print(f"Samples: {n_samples}, Max epochs: {MAX_EPOCHS}, Patience: {PATIENCE}")

    epochs_without_improvement = 0

    for epoch in range(MAX_EPOCHS):
        epoch_key = str(epoch)

        # Skip already completed epochs
        if epoch_key in state["epochs"] and "composite" in state["epochs"][epoch_key]:
            print(f"\nEpoch {epoch}: already done (composite={state['epochs'][epoch_key]['composite']})")
            continue

        # Train
        loss = train_one_epoch(epoch, epoch)
        if loss < 0:
            print("Training failed, stopping.")
            state["status"] = "training_failed"
            save_state(state)
            break

        # Evaluate
        eval_results = evaluate_checkpoint(epoch)
        eval_results["loss"] = round(loss, 4)
        state["epochs"][epoch_key] = eval_results
        save_state(state)

        if "error" in eval_results:
            print(f"Evaluation failed: {eval_results['error']}")
            continue

        # Hard failure: model collapsed (all texts failed garbage gate)
        if eval_results.get("model_collapsed"):
            print("\nSTOPPING: Model collapsed — all outputs failed garbage gate")
            state["status"] = "model_collapsed"
            save_state(state)
            break

        composite = eval_results["composite"]

        # Check improvement
        if composite > state["best_metric"]:
            print(f"  NEW BEST: {composite:.4f} (was {state['best_metric']:.4f} at epoch {state['best_epoch']})")
            state["best_metric"] = composite
            state["best_epoch"] = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            print(f"  No improvement ({epochs_without_improvement}/{PATIENCE})")

        save_state(state)

        # Early stopping
        if epochs_without_improvement >= PATIENCE:
            print(f"\nStopping: {PATIENCE} epochs without improvement")
            state["status"] = "early_stopped"
            save_state(state)
            break
    else:
        state["status"] = "max_epochs_reached"
        save_state(state)

    # Summary
    print(f"\n{'='*60}")
    print("AUTORESEARCH TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Status: {state['status']}")
    print(f"Best epoch: {state['best_epoch']} (composite={state['best_metric']:.4f})")
    print(f"\nPer-epoch results:")
    print(f"{'Epoch':>5} {'Loss':>7} {'WavLM':>7} {'MOS':>5} {'WER':>6} {'Composite':>10}")
    print("-" * 50)
    for e in sorted(state["epochs"].keys(), key=int):
        r = state["epochs"][e]
        if "composite" in r:
            print(f"{e:>5} {r.get('loss',0):>7.4f} {r['avg_wavlm']:>7.3f} {r['avg_mos']:>5.2f} {r.get('avg_wer',0):>6.3f} {r['composite']:>10.4f}")

    print(f"\nBest checkpoint: {OUTPUT_DIR}/checkpoint-epoch-{state['best_epoch']}")
    print(f"Audio files: {OUTPUT_DIR}/eval_epoch*_*.wav")


if __name__ == "__main__":
    main()
