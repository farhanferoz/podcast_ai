"""Side-by-side comparison of Full SFT ICL vs LoRA ICL checkpoints.

Runs all evaluation metrics (standard + advanced) on both models' eval audio
and produces a comparison table for human review.

Metrics:
- Standard: WavLM similarity, UTMOS MOS, WER, prosody (F0/energy ratios)
- Advanced: emotion2vec expressiveness variance, Audiobox Aesthetics (Content Enjoyment)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).parent.parent
REF_AUDIO = REPO_ROOT / "data/dan_carlin_ref/clip_56_200s_15s.wav"

MODELS = {
    "Full SFT ICL (ep0)": REPO_ROOT / "output/dan_carlin_fullsft_icl",
    "LoRA ICL (ep6)": REPO_ROOT / "output/dan_carlin_sft_icl",
}

EVAL_FILES = {
    "Full SFT ICL (ep0)": {
        "benchmark": "eval_epoch0_benchmark.wav",
        "dramatic": "eval_epoch0_dramatic.wav",
        "question": "eval_epoch0_question.wav",
    },
    "LoRA ICL (ep6)": {
        "benchmark": "eval_epoch6_benchmark.wav",
        "dramatic": "eval_epoch6_dramatic.wav",
        "question": "eval_epoch6_question.wav",
    },
}

TEST_TEXTS = {
    "benchmark": (
        "Now imagine you are a Roman legionary, standing on the banks of the Thames "
        "in 43 AD. You have marched from the coast, you have fought your way through "
        "hostile territory, and now you are looking at this river crossing and "
        "thinking — this is it. This is where we build."
    ),
    "dramatic": (
        "The fall of Constantinople in 1453 was one of those moments where the entire "
        "trajectory of civilization changes. The Ottoman cannons are pounding the walls, "
        "the last Roman Emperor is fighting on the ramparts, and fifteen hundred years "
        "of history is about to come crashing down."
    ),
    "question": (
        "What would YOU have done? If you were that engineer, standing in the mud, "
        "with hostile Britons on the other side, would you have seen it?"
    ),
}


def compute_wer(reference_text: str, audio_path: Path) -> float:
    """Whisper WER."""
    import whisper
    model = whisper.load_model("base", device="cpu")
    result = model.transcribe(str(audio_path), language="en")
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
    return round(d[r][h] / max(r, 1), 3)


def compute_emotion_variance(audio_path: Path) -> float:
    """Measure expressiveness via emotion2vec embedding variance."""
    try:
        from funasr import AutoModel
        model = AutoModel(model="iic/emotion2vec_plus_base", device="cpu")
        result = model.generate(str(audio_path), granularity="frame")
        if result and len(result) > 0:
            # Get frame-level features and compute variance
            feats = np.array(result[0]["feats"])
            return round(float(np.var(feats)), 4)
    except Exception as e:
        print(f"  emotion2vec failed: {e}")
    return -1.0


def compute_audiobox_aesthetics(audio_path: Path) -> dict:
    """Compute Audiobox Aesthetics scores (Content Enjoyment, Production Quality, etc)."""
    try:
        from audiobox_aesthetics.infer import initialize_predictor, make_inference_batch
        predictor = initialize_predictor()
        batch = make_inference_batch([str(audio_path)])
        output = predictor(batch)
        scores = {k: float(v) for k, v in zip(
            ["CE", "CU", "PC", "PQ"],
            [output.ce[0], output.cu[0], output.pc[0], output.pq[0]]
        )}
        return {k: round(v, 3) for k, v in scores.items()}
    except Exception as e:
        print(f"  Audiobox Aesthetics failed: {e}")
    return {}


def main():
    import soundfile as sf
    from audio_commons.evaluation.wavlm_similarity import compute_wavlm_similarity
    from audio_commons.evaluation.prosody import compare_prosody
    from podcast_ai.evaluation.naturalness import compute_naturalness_mos

    all_results = {}

    for model_name, model_dir in MODELS.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*60}")

        model_results = {}

        for text_name, wav_file in EVAL_FILES[model_name].items():
            wav_path = model_dir / wav_file
            if not wav_path.exists():
                print(f"  MISSING: {wav_path}")
                continue

            text = TEST_TEXTS[text_name]
            data, sr = sf.read(str(wav_path))
            dur = len(data) / sr

            print(f"\n  [{text_name}] ({dur:.1f}s)")

            # Standard metrics
            wavlm = compute_wavlm_similarity(REF_AUDIO, wav_path, device="cpu")
            mos = compute_naturalness_mos(wav_path)
            wer = compute_wer(text, wav_path)

            try:
                pros = compare_prosody(REF_AUDIO, wav_path)
                f0r, er = pros.f0_std_ratio, pros.energy_std_ratio
            except Exception:
                f0r = er = 0.0

            print(f"    WavLM={wavlm:.3f}  MOS={mos:.2f}  WER={wer:.3f}  F0r={f0r:.2f}  Er={er:.2f}")

            # Advanced metrics
            emo_var = compute_emotion_variance(wav_path)
            print(f"    emotion2vec_var={emo_var:.4f}")

            abox = compute_audiobox_aesthetics(wav_path)
            if abox:
                print(f"    Audiobox: {abox}")

            model_results[text_name] = {
                "duration": round(dur, 1),
                "wavlm": round(wavlm, 3),
                "mos": round(mos, 2),
                "wer": wer,
                "f0_ratio": round(f0r, 2),
                "energy_ratio": round(er, 2),
                "emotion2vec_var": emo_var,
                "audiobox": abox,
            }

        all_results[model_name] = model_results

    # Also run on reference audio
    print(f"\n{'='*60}")
    print("Reference: Dan Carlin (clip_56_200s_15s.wav)")
    print(f"{'='*60}")
    ref_emo = compute_emotion_variance(REF_AUDIO)
    ref_abox = compute_audiobox_aesthetics(REF_AUDIO)
    print(f"  emotion2vec_var={ref_emo:.4f}")
    print(f"  Audiobox: {ref_abox}")
    all_results["Reference (Dan Carlin)"] = {
        "ref": {"emotion2vec_var": ref_emo, "audiobox": ref_abox}
    }

    # Save results
    out_path = REPO_ROOT / "output/model_comparison.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Print comparison table
    print(f"\n{'='*60}")
    print("COMPARISON TABLE")
    print(f"{'='*60}")
    print(f"{'Metric':<20} {'Full SFT ICL':>15} {'LoRA ICL':>15}")
    print("-" * 52)

    for text_name in ["benchmark", "dramatic", "question"]:
        print(f"\n  [{text_name}]")
        fs = all_results["Full SFT ICL (ep0)"].get(text_name, {})
        lr = all_results["LoRA ICL (ep6)"].get(text_name, {})
        for metric in ["wavlm", "mos", "wer", "f0_ratio", "energy_ratio", "emotion2vec_var"]:
            fv = fs.get(metric, "—")
            lv = lr.get(metric, "—")
            fv_s = f"{fv}" if isinstance(fv, str) else f"{fv:.3f}"
            lv_s = f"{lv}" if isinstance(lv, str) else f"{lv:.3f}"
            print(f"  {metric:<20} {fv_s:>15} {lv_s:>15}")


if __name__ == "__main__":
    main()
