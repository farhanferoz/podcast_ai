"""Generate test audio from SFT vs LoRA comparison checkpoints and evaluate.

Loads each of the 6 checkpoints (SFT epoch 0/1/2, LoRA epoch 0/1/2), generates
test audio using the fine-tuned Dan Carlin voice, and runs automated evaluation.

Resume-safe: state is saved after each step. Re-run to continue from where it
left off.

Run:
    cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/generate_comparison_audio.py
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Paths relative to repo root (run from /home/ff235/dev)
REPO_ROOT = Path(__file__).parent.parent
REF_AUDIO = REPO_ROOT / "data/dan_carlin_ref/clip_56_200s_15s.wav"
STATE_FILE = REPO_ROOT / "output/comparison_state.json"

# Checkpoints: (method, epoch, checkpoint_dir, output_wav)
CHECKPOINTS = [
    ("SFT",  0, REPO_ROOT / "output/comparison_sft/checkpoint-epoch-0",  REPO_ROOT / "output/comparison_sft/test_epoch0.wav"),
    ("SFT",  1, REPO_ROOT / "output/comparison_sft/checkpoint-epoch-1",  REPO_ROOT / "output/comparison_sft/test_epoch1.wav"),
    ("SFT",  2, REPO_ROOT / "output/comparison_sft/checkpoint-epoch-2",  REPO_ROOT / "output/comparison_sft/test_epoch2.wav"),
    ("LoRA", 0, REPO_ROOT / "output/comparison_lora/checkpoint-epoch-0", REPO_ROOT / "output/comparison_lora/test_epoch0.wav"),
    ("LoRA", 1, REPO_ROOT / "output/comparison_lora/checkpoint-epoch-1", REPO_ROOT / "output/comparison_lora/test_epoch1.wav"),
    ("LoRA", 2, REPO_ROOT / "output/comparison_lora/checkpoint-epoch-2", REPO_ROOT / "output/comparison_lora/test_epoch2.wav"),
]

SHORT_TEXT = (
    "Now imagine you're standing on the banks of the Thames in 43 AD. "
    "You've marched from the coast, and this is where we build."
)

BENCHMARK_TEXT = (
    "Now imagine you're a Roman legionary, standing on the banks of the Thames "
    "in 43 AD. You've marched from the coast, you've fought your way through "
    "hostile territory, and now you're looking at this river crossing and "
    "thinking — this is it. This is where we build. And you have absolutely "
    "no idea what this place will become. "
    "But here's the thing that I find so fascinating — and again, I'm not a "
    "historian, I'm just a fan of history — the Romans didn't pick this spot "
    "by accident. The historian Cassius Dio writes, and I'm paraphrasing here, "
    "that the river was tidal, and there was a point where it narrowed enough "
    "to bridge. That bridge would become London Bridge. That decision, made by "
    "a military engineer two thousand years ago, would determine the fate of "
    "one of the greatest cities in human history. "
    "What would YOU have done? If you were that engineer, standing in the mud, "
    "with hostile Britons on the other side, would you have seen it?"
)


def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"results": {}, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def save_state(state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


from audio_commons.evaluation.quality_gates import garbage_gate


def compute_wer(reference_text: str, audio_path: Path) -> float:
    """Whisper WER — lower is better (0 = perfect)."""
    import whisper
    model = whisper.load_model("base", device="cpu")
    result = model.transcribe(str(audio_path), language="en")
    hypothesis = result["text"].strip().lower()
    ref_words = reference_text.lower().split()
    hyp_words = hypothesis.split()

    # Simple WER via dynamic programming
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


def generate_audio(checkpoint_dir: Path, output_path: Path, text: str, device: str) -> tuple[int, float]:
    """Generate audio from a fine-tuned checkpoint. Returns (sample_rate, duration_s)."""
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    logger.info("Loading checkpoint: %s", checkpoint_dir.name)
    model = Qwen3TTSModel.from_pretrained(
        str(checkpoint_dir),
        device_map=device,
        dtype=torch.bfloat16 if device != "cpu" else torch.float32,
    )

    # Cap max_new_tokens at 2.0 tok/char (12Hz codec) to stop runaway generation
    # when EOS prediction degrades after fine-tuning, without truncating real speech.
    # Dan Carlin zero-shot measured at 0.61-0.66 tok/char → 3x headroom.
    max_tokens = int(len(text) * 2.0)
    logger.info("Generating audio (%d chars, max_new_tokens=%d)...", len(text), max_tokens)
    start = time.time()
    wavs, sr = model.generate_custom_voice(
        text=text,
        language="English",
        speaker="dan_carlin",
        max_new_tokens=max_tokens,
    )
    elapsed = time.time() - start

    audio = wavs[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, sr)
    duration = len(audio) / sr
    logger.info("Generated %.1fs audio in %.1fs (%.1f cps)", duration, elapsed, len(text) / elapsed)

    # Free GPU memory
    del model
    torch.xpu.empty_cache() if device.startswith("xpu") else None

    return sr, duration


def evaluate(audio_path: Path) -> dict:
    """Run all evaluation metrics on a generated audio file."""
    from audio_commons.evaluation.prosody import compare_prosody
    from audio_commons.evaluation.wavlm_similarity import compute_wavlm_similarity
    from podcast_ai.evaluation.naturalness import compute_naturalness_mos

    results = {}

    logger.info("  WavLM similarity...")
    try:
        results["wavlm_similarity"] = round(
            compute_wavlm_similarity(REF_AUDIO, audio_path, device="cpu"), 3
        )
    except Exception as e:
        logger.warning("  WavLM failed: %s", e)
        results["wavlm_similarity"] = None

    logger.info("  Naturalness MOS...")
    try:
        results["naturalness_mos"] = round(compute_naturalness_mos(audio_path), 2)
    except Exception as e:
        logger.warning("  MOS failed: %s", e)
        results["naturalness_mos"] = None

    logger.info("  Prosody comparison...")
    try:
        comp = compare_prosody(REF_AUDIO, audio_path)
        results["prosody_f0_std_ratio"] = round(comp.f0_std_ratio, 3)
        results["prosody_energy_std_ratio"] = round(comp.energy_std_ratio, 3)
        results["prosody_overall"] = round(comp.overall_score, 3)
    except Exception as e:
        logger.warning("  Prosody failed: %s", e)
        results["prosody_f0_std_ratio"] = None
        results["prosody_energy_std_ratio"] = None
        results["prosody_overall"] = None

    logger.info("  Whisper WER...")
    try:
        results["wer"] = compute_wer(BENCHMARK_TEXT, audio_path)
    except Exception as e:
        logger.warning("  WER failed: %s", e)
        results["wer"] = None

    return results


def print_summary(state: dict) -> None:
    """Print a comparison table of all results."""
    print("\n" + "=" * 90)
    print(f"{'Checkpoint':<16} {'Duration':>8} {'WavLM':>7} {'MOS':>5} {'F0-ratio':>9} {'E-ratio':>8} {'WER':>6} {'Pass?':>6}")
    print("-" * 90)

    for method, epoch, _, output_wav in CHECKPOINTS:
        key = f"{method}_epoch{epoch}"
        r = state["results"].get(key, {})

        if "error" in r:
            print(f"{key:<16} ERROR: {r['error']}")
            continue
        if not r:
            print(f"{key:<16} NOT GENERATED")
            continue

        dur = f"{r.get('duration_s', 0):.1f}s"
        wavlm = r.get("wavlm_similarity")
        mos = r.get("naturalness_mos")
        f0r = r.get("prosody_f0_std_ratio")
        er = r.get("prosody_energy_std_ratio")
        wer = r.get("wer")
        garbage = r.get("garbage_gate", "?")

        wavlm_str = f"{wavlm:.3f}" if wavlm is not None else "  N/A"
        mos_str = f"{mos:.2f}" if mos is not None else " N/A"
        f0r_str = f"{f0r:.3f}" if f0r is not None else "     N/A"
        er_str = f"{er:.3f}" if er is not None else "    N/A"
        wer_str = f"{wer:.3f}" if wer is not None else "  N/A"

        passed = (
            wavlm is not None and wavlm >= 0.60
            and mos is not None and mos >= 3.0
            and garbage == "ok"
        )
        pass_str = "YES" if passed else "no"

        print(f"{key:<16} {dur:>8} {wavlm_str:>7} {mos_str:>5} {f0r_str:>9} {er_str:>8} {wer_str:>6} {pass_str:>6}")

    print("=" * 90)
    print("WavLM ≥ 0.60 = usable voice, ≥ 0.75 = good clone")
    print("F0-ratio closer to 1.0 = more expressive (Dan Carlin ≈ 1.0)")
    print("WER: lower is better (0 = perfect transcription)")


def main() -> None:
    import torch

    state = load_state()

    if not REF_AUDIO.exists():
        logger.error("Reference audio not found: %s", REF_AUDIO)
        return

    # Device
    if torch.xpu.is_available():
        device = "xpu:0"
        props = torch.xpu.get_device_properties(0)
        logger.info("XPU: %s, %.1f GB", props.name, props.total_memory / 1e9)
    elif torch.cuda.is_available():
        device = "cuda:0"
        logger.info("CUDA: %s", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        logger.info("No GPU — using CPU (will be slow)")

    for method, epoch, checkpoint_dir, output_wav in CHECKPOINTS:
        key = f"{method}_epoch{epoch}"

        if not checkpoint_dir.exists():
            logger.warning("Checkpoint missing: %s", checkpoint_dir)
            state["results"][key] = {"error": f"checkpoint dir missing: {checkpoint_dir}"}
            save_state(state)
            continue

        # Check if already fully evaluated
        if key in state["results"] and "wavlm_similarity" in state["results"][key]:
            logger.info("Skipping %s (already done)", key)
            continue

        logger.info("\n=== %s epoch %d ===", method, epoch)

        result = state["results"].get(key, {})

        # Step 1: Generate audio (if not already done)
        if "duration_s" not in result:
            # Fail-fast with short text first
            short_wav = output_wav.parent / f"short_{output_wav.name}"
            if not short_wav.exists():
                try:
                    sr, dur = generate_audio(checkpoint_dir, short_wav, SHORT_TEXT, device)
                    ok, reason = garbage_gate(short_wav)
                    if not ok:
                        logger.error("Short text GARBAGE: %s — skipping full generation", reason)
                        result["error"] = f"garbage gate failed on short text: {reason}"
                        result["garbage_gate"] = reason
                        state["results"][key] = result
                        save_state(state)
                        continue
                    logger.info("Short text garbage gate: PASSED")
                except Exception as e:
                    logger.error("Generation failed: %s", e)
                    result["error"] = str(e)
                    state["results"][key] = result
                    save_state(state)
                    continue

            # Generate full benchmark text
            try:
                sr, dur = generate_audio(checkpoint_dir, output_wav, BENCHMARK_TEXT, device)
            except Exception as e:
                logger.error("Full generation failed: %s", e)
                result["error"] = str(e)
                state["results"][key] = result
                save_state(state)
                continue

            ok, reason = garbage_gate(output_wav)
            result["duration_s"] = round(dur, 1)
            result["garbage_gate"] = reason
            state["results"][key] = result
            save_state(state)

            if not ok:
                logger.error("Full audio GARBAGE: %s", reason)
                result["error"] = f"garbage gate failed: {reason}"
                state["results"][key] = result
                save_state(state)
                continue

        # Step 2: Evaluate
        logger.info("Evaluating %s...", output_wav.name)
        try:
            metrics = evaluate(output_wav)
            result.update(metrics)
            state["results"][key] = result
            save_state(state)
        except Exception as e:
            logger.error("Evaluation failed: %s", e)
            result["eval_error"] = str(e)
            state["results"][key] = result
            save_state(state)

    print_summary(state)

    # Update PROGRESS.md table
    _update_progress_md(state)


def _update_progress_md(state: dict) -> None:
    """Update the test audio status table in PROGRESS.md."""
    progress_file = REPO_ROOT / "output/PROGRESS.md"
    if not progress_file.exists():
        return

    content = progress_file.read_text()

    rows = []
    for method, epoch, _, output_wav in CHECKPOINTS:
        key = f"{method}_epoch{epoch}"
        r = state["results"].get(key, {})

        fname = f"comparison_{method.lower()}/test_epoch{epoch}.wav"

        if "error" in r and "garbage gate failed" in r.get("error", ""):
            status = "GARBAGE"
            dur = "—"
            intel = "NO"
        elif "error" in r:
            status = f"ERROR: {r['error'][:30]}"
            dur = "—"
            intel = "?"
        elif "duration_s" not in r:
            status = "NOT GENERATED"
            dur = "—"
            intel = "—"
        else:
            wavlm = r.get("wavlm_similarity")
            mos = r.get("naturalness_mos")
            wer = r.get("wer")
            parts = []
            if wavlm is not None:
                parts.append(f"wavlm={wavlm:.3f}")
            if mos is not None:
                parts.append(f"mos={mos:.1f}")
            if wer is not None:
                parts.append(f"wer={wer:.2f}")
            status = ", ".join(parts) if parts else "GENERATED"
            dur = f"{r['duration_s']:.0f}s"
            intel = "YES" if wer is not None and wer < 0.5 else "?"

        method_name = "Full SFT" if method == "SFT" else "LoRA"
        rows.append(f"| {method_name} epoch {epoch} | `{fname}` | {dur} | {intel} | {status} |")

    # Replace the table in PROGRESS.md
    table_header = "| Checkpoint | File | Duration | Intelligible? | Status |"
    table_sep = "|------------|------|----------|:---:|--------|"
    new_table = table_header + "\n" + table_sep + "\n" + "\n".join(rows)

    # Find and replace existing table
    lines = content.split("\n")
    start_idx = None
    end_idx = None
    for i, line in enumerate(lines):
        if "| Checkpoint | File | Duration" in line:
            start_idx = i
        elif start_idx is not None and line.startswith("###"):
            end_idx = i
            break
    if start_idx is not None:
        if end_idx is None:
            end_idx = start_idx + 10  # fallback
        # Find actual end (first blank line after table)
        for i in range(start_idx + 1, len(lines)):
            if not lines[i].startswith("|") and lines[i].strip() != "":
                end_idx = i
                break
        new_lines = lines[:start_idx] + new_table.split("\n") + lines[end_idx:]
        progress_file.write_text("\n".join(new_lines))
        logger.info("Updated PROGRESS.md test audio table")


if __name__ == "__main__":
    main()
