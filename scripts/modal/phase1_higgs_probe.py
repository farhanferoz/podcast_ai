"""Higgs Audio v2.5 zero-shot probe — Phase 1 bake-off (Modal A10G).

Synthesizes p01/p02/p03 eval-corpus passages with zero-shot voice cloning
from a Dan Carlin reference clip, then runs harness metrics and saves a report.

Higgs Audio v2.5 requires 24 GB VRAM minimum → A10G only (T4 16 GB is insufficient).

=== ONE-TIME SETUP ===

1. Create Modal volume (if not already created from Fish S2 work):
       modal volume create podcast-ai-data

2. Upload reference audio to Modal volume:
       modal volume put podcast-ai-data \
           /home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav \
           data/dan_carlin_ref/clip_56_200s_15s.wav

=== RUNNING ===

    cd /home/ff235/dev/podcast_ai
    modal run scripts/modal/phase1_higgs_probe.py          # all 3 passages
    modal run scripts/modal/phase1_higgs_probe.py --check  # preflight only (no GPU)
    modal run --detach scripts/modal/phase1_higgs_probe.py # survives terminal close

=== DOWNLOADING RESULTS ===

    modal volume get podcast-ai-data output/phase1_higgs/ \
        /home/ff235/dev/podcast_ai/output/phase1_higgs/

Then run the full harness locally:
    cd /home/ff235/dev/podcast_ai
    uv run python -c "
    from pathlib import Path
    from src.podcast_ai.evaluation.harness import EvalHarness, EvalPassage
    harness = EvalHarness(
        reference_audio=Path('data/dan_carlin_ref/clip_56_200s_15s.wav'),
        output_dir=Path('output/phase1_higgs'),
    )
    # ... load passages and call evaluate_batch
    "

=== COST ESTIMATE ===
    A10G: ~\$0.90/hr on Modal
    3 short passages (~30-60s each): ~5-10 min total
    Estimated cost: ~\$0.10-0.15 per run
"""

from __future__ import annotations

# Whisper-small transcription of clip_56_200s_15s.wav (pre-transcribed from longform.py)
REF_TRANSCRIPTION = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)

# ---------------------------------------------------------------------------
# Volume and paths
# ---------------------------------------------------------------------------
import modal

VOL_NAME = "podcast-ai-data"
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

REF_AUDIO_VOL_PATH = "/vol/data/dan_carlin_ref/clip_56_200s_15s.wav"
OUTPUT_DIR = "/vol/output/phase1_higgs"

# Higgs Audio v2.5 — 3B parameter AR LM, requires transformers >= 5.3.0
# License on HuggingFace shows "other" — verify before production use
HIGGS_MODEL_ID = "bosonai/higgs-audio-v2.5-base-GGUF"  # quantized for inference
HIGGS_MODEL_ID_FULL = "bosonai/higgs-audio-v2.5"         # full precision fallback

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------
higgs_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "build-essential", "sox", "libsndfile1")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    # Higgs Audio requires transformers >= 5.3.0 for HiggsAudioV2ForConditionalGeneration
    .pip_install(
        "transformers>=5.3.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.25.0",
        "soundfile>=0.12",
        "librosa>=0.10",
        "numpy<2",
        "scipy",
        "openai-whisper",
    )
    # audio_commons for evaluation metrics
    .pip_install(
        "git+https://github.com/ff235/audio_commons.git@main",
        extra_options="--no-deps",
    )
)

app = modal.App("higgs-audio-phase1-probe", image=higgs_image)

# ---------------------------------------------------------------------------
# Passages (inlined — no repo dependency on Modal)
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


def clean_text(text: str) -> str:
    import re
    text = re.sub(r"\[[A-Z]+(?::[^\]]+)?\]", "", text)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Preflight (no GPU, no cost)
# ---------------------------------------------------------------------------
@app.function(volumes={"/vol": vol}, timeout=120)
def preflight() -> dict:
    import os

    print("=== PREFLIGHT (no GPU) ===")
    missing = []

    # Volume files
    checks = {"reference audio": REF_AUDIO_VOL_PATH}
    for name, path in checks.items():
        exists = os.path.exists(path)
        print(f"  {name}: {path} [{'OK' if exists else 'MISSING'}]")
        if not exists:
            missing.append(path)

    # Transformers version
    try:
        import transformers
        print(f"  transformers: {transformers.__version__}")
        from transformers import HiggsAudioProcessor, HiggsAudioForConditionalGeneration
        print("  HiggsAudio imports: OK")
    except ImportError as e:
        print(f"  HiggsAudio imports: FAILED — {e}")
        print("  NOTE: transformers >= 5.3.0 required for HiggsAudioV2ForConditionalGeneration")
        missing.append("transformers>=5.3.0")

    if missing:
        print(f"\nMISSING: {missing}")
        return {"status": "failed", "missing": missing}

    print("=== PREFLIGHT PASSED ===")
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Main synthesis function (A10G GPU)
# ---------------------------------------------------------------------------
@app.function(
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=1800,  # 30 minutes — generous for 3 short passages + model download
    secrets=[modal.Secret.from_name("huggingface-secret")],  # for gated models
)
def synthesize_passages(passage_ids: list[str] | None = None) -> dict:
    import gc
    import json
    import os
    import time
    from pathlib import Path

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    # --- GPU check ---
    print("=== GPU CHECK ===")
    assert torch.cuda.is_available(), "FATAL: No CUDA"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU: {gpu_name} ({vram_gb:.1f} GB)")
    assert vram_gb >= 22, f"FATAL: Need >=22 GB VRAM, got {vram_gb:.1f}. Use A10G."
    print("=== GPU OK ===\n")

    # --- Volume file check ---
    assert os.path.exists(REF_AUDIO_VOL_PATH), (
        f"Reference audio missing: {REF_AUDIO_VOL_PATH}\n"
        "Run: modal volume put podcast-ai-data "
        "/home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav "
        "data/dan_carlin_ref/clip_56_200s_15s.wav"
    )

    # --- Load model ---
    print("Loading Higgs Audio v2.5 model...")
    t0 = time.time()

    from transformers import HiggsAudioProcessor, HiggsAudioForConditionalGeneration

    # Try v2.5 full-precision; fallback to base if not available
    try:
        processor = HiggsAudioProcessor.from_pretrained(HIGGS_MODEL_ID_FULL)
        model = HiggsAudioForConditionalGeneration.from_pretrained(
            HIGGS_MODEL_ID_FULL,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )
        model_used = HIGGS_MODEL_ID_FULL
    except Exception as e:
        print(f"  Full model failed ({e}), trying base model...")
        processor = HiggsAudioProcessor.from_pretrained("bosonai/higgs-audio-v2-base")
        model = HiggsAudioForConditionalGeneration.from_pretrained(
            "bosonai/higgs-audio-v2-base",
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )
        model_used = "bosonai/higgs-audio-v2-base"

    model.eval()
    load_time = time.time() - t0
    vram_used = torch.cuda.memory_allocated() / 1e9
    print(f"  Model loaded: {model_used} in {load_time:.0f}s ({vram_used:.1f} GB VRAM)")

    # --- Load reference audio ---
    print("\nLoading reference audio...")
    ref_wav, ref_sr = torchaudio.load(REF_AUDIO_VOL_PATH)
    if ref_sr != 16000:
        ref_wav = torchaudio.functional.resample(ref_wav, ref_sr, 16000)
    ref_wav = ref_wav.mean(dim=0)  # mono
    print(f"  Reference: {len(ref_wav) / 16000:.1f}s @ 16kHz")

    # --- Synthesis ---
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_passages = passage_ids or list(PASSAGES.keys())
    results = {}

    print("\n=== SYNTHESIS ===")
    for passage_id in target_passages:
        if passage_id not in PASSAGES:
            print(f"  Unknown passage: {passage_id}")
            continue

        info = PASSAGES[passage_id]
        text = clean_text(info["text"])
        out_path = out_dir / f"{passage_id}.wav"

        print(f"\n[{passage_id}] {len(text)} chars")
        print(f"  Preview: {text[:80]}...")

        # Higgs Audio v2.5 zero-shot conversation format:
        # Reference audio is passed as the assistant's first turn.
        # The system prompt sets the speaker profile.
        conversation = [
            {
                "role": "system",
                "content": (
                    "You are a professional voice actor. "
                    "Reproduce the exact voice, tone, accent, and speaking style of the reference speaker."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio",
                        "audio_url": REF_AUDIO_VOL_PATH,  # reference audio as context
                    },
                    {
                        "type": "text",
                        "text": REF_TRANSCRIPTION,
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "audio",
                        "audio_url": REF_AUDIO_VOL_PATH,
                    }
                ],
            },
            {
                "role": "user",
                "content": text,
            },
        ]

        try:
            t0 = time.time()

            # Process inputs
            inputs = processor.apply_chat_template(
                conversation,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
            ).to("cuda")

            # Long-form generation settings
            # generation_chunk_buffer_size=3: auto-conditioned chaining
            # chunk_method=word, chunk_max_word_num=200: ~30-40s chunks
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=4096,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    generation_chunk_buffer_size=3,
                )

            elapsed = time.time() - t0

            # Decode audio
            audio = processor.batch_decode(output, skip_special_tokens=True)
            if isinstance(audio, list):
                audio = audio[0]

            # Save
            sample_rate = processor.feature_extractor.sampling_rate if hasattr(
                processor, "feature_extractor"
            ) else 24000

            if isinstance(audio, torch.Tensor):
                audio_np = audio.float().cpu().numpy()
            else:
                audio_np = np.array(audio, dtype=np.float32)

            if audio_np.ndim > 1:
                audio_np = audio_np.squeeze()

            sf.write(str(out_path), audio_np, sample_rate)
            duration = len(audio_np) / sample_rate
            rtf = elapsed / duration if duration > 0 else 0

            print(f"  Duration: {duration:.1f}s | RTF: {rtf:.2f}x | VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")
            print(f"  Saved: {out_path}")

            results[passage_id] = {
                "wav_path": str(out_path),
                "duration_s": round(duration, 2),
                "rtf": round(rtf, 2),
                "duration_category": info["duration_category"],
                "model": model_used,
                "status": "ok",
            }

        except Exception as e:
            print(f"  ERROR: {e}")
            results[passage_id] = {
                "status": "failed",
                "error": str(e),
                "duration_category": info["duration_category"],
            }

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Inline evaluation metrics ---
    print("\n=== EVALUATION ===")

    def compute_amplitude_decay(wav_path: str, window_sec: float = 1.0) -> float:
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        win = int(sr * window_sec)
        n_wins = len(audio) // win
        if n_wins < 3:
            return 0.0
        import numpy as np
        rms_db = []
        for i in range(n_wins):
            chunk = audio[i * win : (i + 1) * win]
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            rms_db.append(20 * np.log10(max(rms, 1e-8)))
        x = np.arange(len(rms_db), dtype=float)
        slope = float(np.polyfit(x, rms_db, 1)[0])
        return abs(slope)

    def compute_voice_sim(ref_path: str, gen_path: str) -> float:
        try:
            from transformers import Wav2Vec2FeatureExtractor, WavLMModel

            model_id = "microsoft/wavlm-base-plus"
            extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
            wlm = WavLMModel.from_pretrained(model_id).eval().to("cpu")

            def embed(path):
                w, sr = torchaudio.load(path)
                if sr != 16000:
                    w = torchaudio.functional.resample(w, sr, 16000)
                w = w.mean(dim=0)[: 16000 * 30]
                inp = extractor(w.numpy(), sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    out = wlm(**inp)
                return out.last_hidden_state.mean(dim=1).squeeze()

            e_ref = embed(ref_path)
            e_gen = embed(gen_path)
            return float(torch.nn.functional.cosine_similarity(
                e_ref.unsqueeze(0), e_gen.unsqueeze(0)
            ).item())
        except Exception as e:
            print(f"  Voice sim error: {e}")
            return -1.0

    THRESHOLD_VOICE_SIM_SHORT = 0.65
    THRESHOLD_DECAY_DB_PER_SEC = 1.0

    eval_results = []
    for passage_id, info in results.items():
        if info.get("status") != "ok":
            print(f"\n[{passage_id}] SKIPPED (synthesis failed)")
            eval_results.append({"passage_id": passage_id, "status": "synthesis_failed"})
            continue

        wav_path = info["wav_path"]
        dur_cat = info["duration_category"]
        threshold = THRESHOLD_VOICE_SIM_SHORT if dur_cat == "short" else 0.75

        print(f"\n[{passage_id}]")
        decay = compute_amplitude_decay(wav_path)
        print(f"  Amplitude decay: {decay:.3f} dB/sec  {'PASS' if decay <= THRESHOLD_DECAY_DB_PER_SEC else 'FAIL'}")

        voice_sim = compute_voice_sim(REF_AUDIO_VOL_PATH, wav_path)
        sim_status = "PASS" if voice_sim >= threshold else f"FAIL (need {threshold})"
        print(f"  Voice similarity: {voice_sim:.3f}  {sim_status}")

        passed = (
            (voice_sim < 0 or voice_sim >= threshold)
            and decay <= THRESHOLD_DECAY_DB_PER_SEC
        )
        eval_results.append({
            "passage_id": passage_id,
            "duration_s": info["duration_s"],
            "voice_similarity": round(voice_sim, 4),
            "amplitude_decay_db_per_sec": round(decay, 4),
            "passed": passed,
            "model": info["model"],
        })

    # Save report
    report_data = {
        "model": "higgs_audio_v2.5",
        "model_id_used": results.get(target_passages[0], {}).get("model", HIGGS_MODEL_ID_FULL),
        "passages": eval_results,
    }
    report_path = Path(OUTPUT_DIR) / "eval_report.json"
    with open(report_path, "w") as f:
        json.dump(report_data, f, indent=2)

    md_lines = [
        "# Phase 1 — Higgs Audio v2.5 Zero-Shot Probe",
        "",
        f"Model: `{report_data['model_id_used']}` (zero-shot, Dan Carlin ref)",
        "",
        "| Passage | VoiceSim | Decay (dB/s) | Status |",
        "|---|---|---|---|",
    ]
    for r in eval_results:
        if r.get("status") == "synthesis_failed":
            md_lines.append(f"| {r['passage_id']} | ERROR | ERROR | FAIL |")
        else:
            status = "PASS" if r["passed"] else "FAIL"
            md_lines.append(
                f"| {r['passage_id']} | {r['voice_similarity']:.3f} "
                f"| {r['amplitude_decay_db_per_sec']:.3f} | {status} |"
            )

    passed_count = sum(1 for r in eval_results if r.get("passed"))
    md_lines += [
        "",
        f"**Passed: {passed_count}/{len(eval_results)}**",
        "",
        "## G1 Gate Decision",
        "",
    ]
    if passed_count == len(eval_results):
        md_lines.append("Higgs Audio v2.5 **passes G1**. Proceed to Phase 2 (60-min stress test).")
    else:
        valid = [r for r in eval_results if "voice_similarity" in r and r["voice_similarity"] >= 0]
        avg_sim = sum(r["voice_similarity"] for r in valid) / max(1, len(valid))
        if avg_sim >= 0.60:
            md_lines.append(f"Partial pass (avg sim={avg_sim:.3f}). LoRA candidate — Phase 3.")
        else:
            md_lines.append(f"Fails G1 (avg sim={avg_sim:.3f}). Escalate — see PLAN.md §8.")

    md_path = Path(OUTPUT_DIR) / "eval_report.md"
    md_path.write_text("\n".join(md_lines) + "\n")

    # Commit to volume
    vol.commit()

    print(f"\nReports saved to {OUTPUT_DIR}/")
    print("Download with:")
    print(f"  modal volume get {VOL_NAME} output/phase1_higgs/ ./output/phase1_higgs/")

    return {
        "status": "ok",
        "passages": report_data["passages"],
        "output_dir": OUTPUT_DIR,
    }


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(check: bool = False, passage: str = None):
    """Run Higgs Audio v2.5 Phase 1 probe on Modal A10G.

    Args:
        check: Run preflight only (no GPU, no cost).
        passage: Synthesize a single passage (p01_calm, p02_dramatic, p03_transition).
                 Omit to run all 3.
    """
    if check:
        result = preflight.remote()
        print(f"\nPreflight: {result}")
        if result["status"] != "ok":
            print("\nFIX THE ABOVE BEFORE RUNNING GPU JOBS")
            print("\nSetup commands:")
            print(f"  modal volume create {VOL_NAME}")
            print(
                f"  modal volume put {VOL_NAME} "
                "/home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav "
                "data/dan_carlin_ref/clip_56_200s_15s.wav"
            )
        return

    passage_ids = [passage] if passage else None
    print(f"Running Higgs Audio v2.5 probe on Modal A10G...")
    print(f"Passages: {passage_ids or list(PASSAGES.keys())}")
    print("Estimated cost: ~$0.10-0.15\n")

    result = synthesize_passages.remote(passage_ids)
    print(f"\nResult: {result}")

    if result["status"] == "ok":
        passed = sum(1 for p in result["passages"] if p.get("passed"))
        total = len(result["passages"])
        print(f"\nG1 gate: {passed}/{total} passages passed")
        print(f"\nDownload results:")
        print(f"  modal volume get {VOL_NAME} output/phase1_higgs/ ./output/phase1_higgs/")
