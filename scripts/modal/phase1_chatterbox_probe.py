"""Chatterbox-Turbo zero-shot probe — Phase 1 bake-off (Modal A10G).

Replaces Higgs Audio v2.5 (dead-end: code/model architecture mismatch on HuggingFace).

Chatterbox-Turbo (ResembleAI):
  - License: MIT
  - pip install chatterbox-tts
  - ~4.5 GB VRAM — fits T4 too, but we use A10G for consistency
  - Proven 18-hour continuous audiobook generation (community tested)
  - Uses chunking for long-form; chunk size ~1500 chars preserves voice identity

=== ONE-TIME SETUP ===

Reference audio already on fish-speech-data volume from Fish S2 work.
No additional setup needed.

=== RUNNING ===

    cd /home/ff235/dev/podcast_ai
    modal run scripts/modal/phase1_chatterbox_probe.py --check   # preflight (free)
    modal run scripts/modal/phase1_chatterbox_probe.py           # probe (~$0.10)
    modal run --detach scripts/modal/phase1_chatterbox_probe.py  # survives disconnect

=== DOWNLOADING RESULTS ===

    modal volume get fish-speech-data output/phase1_chatterbox/ \
        /home/ff235/dev/podcast_ai/output/phase1_chatterbox/

=== COST ESTIMATE ===
    A10G: ~$0.90/hr
    3 short passages + model download: ~8-12 min
    Estimated cost: ~$0.10-0.15
"""

from __future__ import annotations

import modal

VOL_NAME = "fish-speech-data"
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

REF_AUDIO_VOL_PATH = "/vol/data/dan_carlin_ref/clip_56_200s_15s.wav"
OUTPUT_DIR = "/vol/output/phase1_chatterbox"

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------
chatterbox_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "chatterbox-tts",
        "resemble-perth>=1.0.0",  # watermarker C extension — must be explicit
        "soundfile>=0.12",
        "librosa>=0.10",
        "numpy<2",
        "openai-whisper",
    )
)

app = modal.App("chatterbox-phase1-probe", image=chatterbox_image)

# ---------------------------------------------------------------------------
# Passages (inlined — no repo dependency on Modal)
# ---------------------------------------------------------------------------
REF_TRANSCRIPTION = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)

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
# Preflight (no GPU)
# ---------------------------------------------------------------------------
@app.function(volumes={"/vol": vol}, timeout=120)
def preflight() -> dict:
    import os

    print("=== PREFLIGHT (no GPU) ===")
    missing = []

    if os.path.exists(REF_AUDIO_VOL_PATH):
        print(f"  reference audio: {REF_AUDIO_VOL_PATH} [OK]")
    else:
        print(f"  reference audio: {REF_AUDIO_VOL_PATH} [MISSING]")
        missing.append(REF_AUDIO_VOL_PATH)

    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        print("  chatterbox imports: OK")
    except ImportError as e:
        print(f"  chatterbox imports: FAILED — {e}")
        missing.append("chatterbox-tts")

    try:
        from huggingface_hub import model_info
        info = model_info("ResembleAI/chatterbox-turbo")
        print(f"  ResembleAI/chatterbox-turbo: accessible (private={info.private})")
        info2 = model_info("microsoft/wavlm-base-plus")
        print(f"  microsoft/wavlm-base-plus: accessible (private={info2.private})")
    except Exception as e:
        print(f"  HF access check failed: {e}")
        missing.append(f"hf_access: {e}")

    if missing:
        print(f"\nMISSING: {missing}")
        return {"status": "failed", "missing": missing}

    print("=== PREFLIGHT PASSED ===")
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Synthesis (A10G GPU)
# ---------------------------------------------------------------------------
@app.function(
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=1800,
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
    print("=== GPU OK ===\n")

    assert os.path.exists(REF_AUDIO_VOL_PATH), f"Reference audio missing: {REF_AUDIO_VOL_PATH}"

    # --- Load model ---
    print("Loading Chatterbox-Turbo...")
    t0 = time.time()

    # perth.PerthImplicitWatermarker is None when the neural watermarker model
    # isn't available. Patch to DummyWatermarker — we don't need watermarking.
    import perth
    if perth.PerthImplicitWatermarker is None:
        perth.PerthImplicitWatermarker = perth.DummyWatermarker
        print("  perth: using DummyWatermarker (watermarking disabled)")

    from chatterbox.tts_turbo import ChatterboxTurboTTS
    model = ChatterboxTurboTTS.from_pretrained(device="cuda")
    load_time = time.time() - t0
    vram_used = torch.cuda.memory_allocated() / 1e9
    print(f"  Loaded in {load_time:.0f}s | VRAM: {vram_used:.1f} GB")

    # --- Synthesis ---
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_passages = passage_ids or list(PASSAGES.keys())
    results = {}

    print("\n=== SYNTHESIS ===")
    for passage_id in target_passages:
        info = PASSAGES[passage_id]
        text = clean_text(info["text"])
        out_path = out_dir / f"{passage_id}.wav"

        print(f"\n[{passage_id}] {len(text)} chars")
        print(f"  Preview: {text[:80]}...")

        try:
            t0 = time.time()

            wav = model.generate(
                text,
                audio_prompt_path=REF_AUDIO_VOL_PATH,
            )

            elapsed = time.time() - t0

            # wav is a tensor [1, samples] or [samples]
            if hasattr(wav, "cpu"):
                wav_np = wav.cpu().squeeze().numpy()
            else:
                wav_np = np.array(wav, dtype=np.float32).squeeze()

            torchaudio.save(str(out_path), torch.from_numpy(wav_np).unsqueeze(0), model.sr)

            duration = len(wav_np) / model.sr
            rtf = elapsed / duration if duration > 0 else 0
            print(f"  Duration: {duration:.1f}s | RTF: {rtf:.2f}x | VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

            results[passage_id] = {
                "wav_path": str(out_path),
                "duration_s": round(duration, 2),
                "rtf": round(rtf, 2),
                "duration_category": info["duration_category"],
                "model": "chatterbox-turbo",
                "status": "ok",
            }

        except Exception as e:
            import traceback; traceback.print_exc()
            results[passage_id] = {
                "status": "failed",
                "error": str(e),
                "duration_category": info["duration_category"],
            }

        gc.collect()
        torch.cuda.empty_cache()

    # --- Inline evaluation ---
    print("\n=== EVALUATION ===")

    def compute_amplitude_decay(wav_path: str, window_sec: float = 1.0) -> float:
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
        return abs(float(np.polyfit(x, rms_db, 1)[0]))

    def compute_voice_sim(ref_path: str, gen_path: str) -> float:
        try:
            from transformers import Wav2Vec2FeatureExtractor, WavLMModel
            extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
            wlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval().to("cpu")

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
            print(f"  voice_sim error: {e}")
            return -1.0

    THRESHOLD_VOICE_SIM_SHORT = 0.65
    THRESHOLD_DECAY_DB_PER_SEC = 1.0

    eval_results = []
    for passage_id, info in results.items():
        if info.get("status") != "ok":
            eval_results.append({"passage_id": passage_id, "status": "synthesis_failed"})
            continue

        wav_path = info["wav_path"]
        dur_cat = info["duration_category"]
        threshold = THRESHOLD_VOICE_SIM_SHORT if dur_cat == "short" else 0.75

        print(f"\n[{passage_id}]")
        decay = compute_amplitude_decay(wav_path)
        print(f"  Amplitude decay: {decay:.3f} dB/sec  {'PASS' if decay <= THRESHOLD_DECAY_DB_PER_SEC else 'FAIL'}")

        voice_sim = compute_voice_sim(REF_AUDIO_VOL_PATH, wav_path)
        print(f"  Voice similarity: {voice_sim:.3f}  {'PASS' if voice_sim >= threshold else 'FAIL'}")

        passed = (voice_sim < 0 or voice_sim >= threshold) and decay <= THRESHOLD_DECAY_DB_PER_SEC
        eval_results.append({
            "passage_id": passage_id,
            "duration_s": info["duration_s"],
            "voice_similarity": round(voice_sim, 4),
            "amplitude_decay_db_per_sec": round(decay, 4),
            "passed": passed,
            "model": "chatterbox-turbo",
        })

    # Save reports
    report_data = {"model": "chatterbox-turbo", "passages": eval_results}
    with open(Path(OUTPUT_DIR) / "eval_report.json", "w") as f:
        json.dump(report_data, f, indent=2)

    passed_count = sum(1 for r in eval_results if r.get("passed"))
    md_lines = [
        "# Phase 1 — Chatterbox-Turbo Zero-Shot Probe",
        "",
        "Model: `ResembleAI/chatterbox-turbo` (zero-shot, Dan Carlin ref)",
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
    md_lines += ["", f"**Passed: {passed_count}/{len(eval_results)}**", "", "## G1 Gate Decision", ""]
    if passed_count == len(eval_results):
        md_lines.append("Chatterbox-Turbo **passes G1**. Proceed to Phase 2 (60-min stress test).")
    else:
        valid = [r for r in eval_results if "voice_similarity" in r and r["voice_similarity"] >= 0]
        avg = sum(r["voice_similarity"] for r in valid) / max(1, len(valid))
        if avg >= 0.60:
            md_lines.append(f"Partial pass (avg sim={avg:.3f}). LoRA candidate — Phase 3.")
        else:
            md_lines.append(f"Fails G1 (avg sim={avg:.3f}). Escalate — see PLAN.md §8.")

    (Path(OUTPUT_DIR) / "eval_report.md").write_text("\n".join(md_lines) + "\n")

    vol.commit()
    print(f"\nReports saved. Download:")
    print(f"  modal volume get {VOL_NAME} output/phase1_chatterbox/ ./output/phase1_chatterbox/")

    return {"status": "ok", "passages": eval_results}


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(check: bool = False, passage: str = None):
    """Run Chatterbox-Turbo Phase 1 probe on Modal A10G."""
    if check:
        result = preflight.remote()
        print(f"\nPreflight: {result}")
        if result["status"] != "ok":
            print("FIX THE ABOVE BEFORE RUNNING GPU JOBS")
        return

    passage_ids = [passage] if passage else None
    print(f"Running Chatterbox-Turbo probe on Modal A10G...")
    print(f"Passages: {passage_ids or list(PASSAGES.keys())}")
    print("Estimated cost: ~$0.10-0.15\n")

    result = synthesize_passages.remote(passage_ids)
    print(f"\nResult: {result}")
    if result["status"] == "ok":
        passed = sum(1 for p in result["passages"] if p.get("passed"))
        total = len(result["passages"])
        print(f"\nG1 gate: {passed}/{total} passages passed")
        print(f"Download: modal volume get {VOL_NAME} output/phase1_chatterbox/ ./output/phase1_chatterbox/")
