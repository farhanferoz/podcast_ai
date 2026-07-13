"""Phase 3.1 — Build Carlin corpus on Modal A10G (fast path).

Uses faster-whisper with CUDA float16 on A10G.
Estimated: ~2.5 hrs for 132 hrs of audio, ~$3.

=== ONE-TIME SETUP ===

Upload OPUS files to Modal volume (1.8 GB, run once):

    modal volume put fish-speech-data \\
        "/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS/" \\
        /vol/data/hardcore_history_opus/

Upload reference clip (if not already there):

    modal volume put fish-speech-data \\
        /home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav \\
        /vol/data/dan_carlin_ref/clip_56_200s_15s.wav

=== RUNNING ===

    # Dry run (ep09 only, ~5 min, free preflight)
    modal run scripts/modal/phase31_corpus_build.py --dry-run

    # Full run (detach — ~2.5 hrs)
    modal run --detach scripts/modal/phase31_corpus_build.py --full

=== DOWNLOADING RESULTS ===

    modal volume get fish-speech-data output/phase3_corpus/ \\
        /home/ff235/dev/podcast_ai/data/carlin_corpus_modal/

=== COST ===

    A10G: ~$1.10/hr
    Full corpus (~2.5 hrs): ~$2.75
"""

from __future__ import annotations

import json
import modal

# ---------------------------------------------------------------------------
# Volume
# ---------------------------------------------------------------------------
VOL_NAME = "fish-speech-data"
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

OPUS_DIR = "/vol/data/hardcore_history_opus"
REF_CLIP = "/vol/data/dan_carlin_ref/clip_56_200s_15s.wav"
OUTPUT_DIR = "/vol/output/phase3_corpus"
CHUNKS_DIR = f"{OUTPUT_DIR}/chunks"
DRY_RUN_EPISODE = "09-darkness-buries-the-bronze-age.opus"

# Quality thresholds (same as local script)
MIN_SNR_DB = 15.0
MIN_SPEECH_RATE_WPM = 100
MAX_SPEECH_RATE_WPM = 260
MIN_WHISPER_LOGPROB = -1.0
MIN_CARLIN_SIM = 0.70
TARGET_CHUNK_MIN_S = 10.0
TARGET_CHUNK_MAX_S = 30.0

# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
corpus_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1", "build-essential")
    .pip_install(
        "torch==2.6.0",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "faster-whisper==1.2.1",
        "soundfile>=0.12",
        "scipy>=1.13",
        "numpy>=1.26",
        "transformers>=4.40,<5.0",
        "psutil>=5.9",
        "tqdm>=4.65",
        "huggingface_hub",
    )
)

app = modal.App("phase31-corpus-build")


# ---------------------------------------------------------------------------
# Main corpus-build function
# ---------------------------------------------------------------------------

@app.function(
    image=corpus_image,
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=86400,   # 24 hr hard limit (Modal max)
    memory=32768,
)
def build_corpus(dry_run: bool = False):
    import os
    import subprocess
    import random
    import gc
    from pathlib import Path
    from math import gcd
    from concurrent.futures import ProcessPoolExecutor, as_completed

    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from tqdm import tqdm
    from faster_whisper import WhisperModel
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel

    os.makedirs(CHUNKS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def resample_to(audio, from_sr, to_sr):
        if from_sr == to_sr:
            return audio
        g = gcd(to_sr, from_sr)
        return resample_poly(audio.astype("float64"), to_sr // g, from_sr // g).astype("float32")

    def cosine_sim(a, b):
        a = a / (np.linalg.norm(a) + 1e-8)
        b = b / (np.linalg.norm(b) + 1e-8)
        return float(np.dot(a, b))

    def compute_snr(audio):
        frame_len = 1024
        rms = [float(np.sqrt(np.mean(audio[i:i+frame_len]**2)))
               for i in range(0, len(audio)-frame_len, frame_len)]
        if not rms:
            return 0.0
        arr = np.array(rms)
        noise = np.percentile(arr, 10) + 1e-8
        signal = np.mean(arr) + 1e-8
        return float(20 * np.log10(signal / noise))

    # -----------------------------------------------------------------------
    # Step 1: ffmpeg
    # -----------------------------------------------------------------------

    def convert_to_wav(opus_path, wav_path):
        if os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
            return True
        os.makedirs(os.path.dirname(wav_path), exist_ok=True)
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", opus_path,
             "-ar", "24000", "-ac", "1", "-sample_fmt", "s16", wav_path],
            capture_output=True, timeout=600,
        )
        return r.returncode == 0

    wav_dir = f"{OUTPUT_DIR}/wavs"
    os.makedirs(wav_dir, exist_ok=True)

    all_opus = sorted(Path(OPUS_DIR).glob("*.opus"))
    if not all_opus:
        raise FileNotFoundError(f"No .opus files in {OPUS_DIR}. Upload them first.")

    if dry_run:
        episodes = [p for p in all_opus if p.name == DRY_RUN_EPISODE]
        if not episodes:
            raise FileNotFoundError(f"Dry-run episode not found: {DRY_RUN_EPISODE}")
        print(f"DRY RUN: {episodes[0].name}")
    else:
        episodes = all_opus
        print(f"FULL RUN: {len(episodes)} episodes")

    print("\n--- Step 1: ffmpeg conversion ---")
    wav_paths = []
    for ep in tqdm(episodes, desc="ffmpeg"):
        wav_path = f"{wav_dir}/{ep.stem}.wav"
        if convert_to_wav(str(ep), wav_path):
            wav_paths.append(wav_path)
        else:
            print(f"  WARN: ffmpeg failed for {ep.name}")

    # -----------------------------------------------------------------------
    # Load models
    # -----------------------------------------------------------------------

    print("\n--- Loading WavLM speaker filter ---")
    wavlm_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    wavlm_model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval().to("cpu")

    ref_audio, ref_sr = sf.read(REF_CLIP, dtype="float32")
    ref_16k = resample_to(ref_audio, ref_sr, 16000)
    ref_inp = wavlm_extractor(ref_16k[:16000*30], sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ref_emb = wavlm_model(**ref_inp).last_hidden_state.mean(dim=1).squeeze().numpy()
    print(f"  Reference embedding: shape {ref_emb.shape}")

    print("\n--- Loading faster-whisper large-v3 (CUDA float16) ---")
    whisper = WhisperModel("large-v3", device="cuda", compute_type="float16")
    print("  Whisper loaded on CUDA")

    # -----------------------------------------------------------------------
    # Per-episode pipeline
    # -----------------------------------------------------------------------

    def energy_vad(audio, sr, frame_ms=20.0, hop_ms=10.0,
                   threshold_ratio=0.04, min_speech_s=3.0, min_silence_s=0.4):
        frame_len = int(sr * frame_ms / 1000)
        hop_len = int(sr * hop_ms / 1000)
        rms = [float(np.sqrt(np.mean(audio[i:i+frame_len]**2)))
               for i in range(0, len(audio)-frame_len, hop_len)]
        rms = np.array(rms)
        if len(rms) == 0:
            return []
        threshold = rms.max() * threshold_ratio
        is_speech = rms > threshold
        segments = []
        in_speech = False
        start_frame = 0
        for i, s in enumerate(is_speech):
            if s and not in_speech:
                in_speech, start_frame = True, i
            elif not s and in_speech:
                in_speech = False
                segments.append([start_frame * hop_len / sr, i * hop_len / sr])
        if in_speech:
            segments.append([start_frame * hop_len / sr, len(audio) / sr])
        merged = []
        for seg in segments:
            if merged and seg[0] - merged[-1][1] < min_silence_s:
                merged[-1][1] = seg[1]
            else:
                merged.append(seg)
        return [(s, e) for s, e in merged if e - s >= min_speech_s]

    def wavlm_embed(audio_16k):
        inp = wavlm_extractor(audio_16k[:16000*30], sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = wavlm_model(**inp)
        return out.last_hidden_state.mean(dim=1).squeeze().numpy()

    def _split_long_seg(seg, max_s):
        """Split a single segment that exceeds max_s into equal sub-segments."""
        dur = seg["duration_s"]
        if dur <= max_s:
            return [seg]
        n = int(np.ceil(dur / max_s))
        step = dur / n
        out = []
        for k in range(n):
            s = round(seg["start_s"] + k * step, 3)
            e = round(seg["start_s"] + (k + 1) * step, 3)
            out.append({"start_s": s, "end_s": e, "duration_s": round(e - s, 3),
                        "speaker_sim": seg["speaker_sim"]})
        return out

    def make_macro_blocks(segs, max_block_s=90.0, max_gap_s=5.0):
        if not segs:
            return []
        # Pre-split any individual segments longer than max_block_s
        flat = []
        for seg in segs:
            flat.extend(_split_long_seg(seg, max_block_s))
        blocks = [[flat[0]]]
        for seg in flat[1:]:
            gap = seg["start_s"] - blocks[-1][-1]["end_s"]
            span = seg["end_s"] - blocks[-1][0]["start_s"]
            if gap > max_gap_s or span > max_block_s:
                blocks.append([seg])
            else:
                blocks[-1].append(seg)
        return [{"start_s": b[0]["start_s"], "end_s": b[-1]["end_s"],
                 "duration_s": b[-1]["end_s"] - b[0]["start_s"],
                 "speaker_sim": sum(s["speaker_sim"] for s in b) / len(b)}
                for b in blocks]

    def resegment(words, source_start_s):
        if not words:
            return []
        chunks = []
        current_words = []
        current_start = words[0]["start"]
        for i, w in enumerate(words):
            current_words.append(w)
            chunk_dur = w["end"] - current_start
            last_char = w["word"].rstrip()[-1:] if w["word"].strip() else ""
            is_sentence_end = last_char in (".", "!", "?")
            flush = (chunk_dur >= TARGET_CHUNK_MAX_S
                     or (chunk_dur >= TARGET_CHUNK_MIN_S and is_sentence_end)
                     or i == len(words) - 1)
            if flush and current_words:
                start = current_words[0]["start"]
                end = current_words[-1]["end"]
                dur = end - start
                text = " ".join(cw["word"] for cw in current_words).strip()
                if dur >= 3.0 and text:
                    chunks.append({"text": text,
                                   "start_s": round(source_start_s + start, 3),
                                   "end_s": round(source_start_s + end, 3),
                                   "duration_s": round(dur, 3),
                                   "word_count": len(current_words)})
                current_words = []
                if i + 1 < len(words):
                    current_start = words[i + 1]["start"]
        return chunks

    def passes_quality(chunk, chunk_audio, sr):
        dur = chunk["duration_s"]
        if not (TARGET_CHUNK_MIN_S <= dur <= TARGET_CHUNK_MAX_S + 10):
            return False
        wpm = chunk["word_count"] / (dur / 60.0) if dur > 0 else 0
        if not (MIN_SPEECH_RATE_WPM <= wpm <= MAX_SPEECH_RATE_WPM):
            return False
        if chunk.get("avg_logprob", -999) < MIN_WHISPER_LOGPROB:
            return False
        snr = compute_snr(chunk_audio)
        chunk["snr_db"] = round(snr, 1)
        return snr >= MIN_SNR_DB

    def process_episode(wav_path):
        ep_id = os.path.splitext(os.path.basename(wav_path))[0]
        ep_jsonl = f"{OUTPUT_DIR}/{ep_id}.jsonl"

        # Resume: skip if already done
        if os.path.exists(ep_jsonl):
            with open(ep_jsonl) as f:
                ep_chunks = [json.loads(l) for l in f if l.strip()]
            print(f"  RESUME: {ep_id} — {len(ep_chunks)} chunks (cached)")
            return ep_chunks

        print(f"\n{'='*55}\nProcessing: {ep_id}\n{'='*55}")
        audio, sr = sf.read(wav_path, dtype="float32")
        print(f"  Duration: {len(audio)/sr/60:.1f} min")

        # VAD
        vad_segs = energy_vad(audio, sr)
        vad_dur = sum(e - s for s, e in vad_segs)
        print(f"  VAD: {len(vad_segs)} segments, {vad_dur/60:.1f} min")

        if not vad_segs:
            with open(ep_jsonl, "w") as f:
                pass  # empty checkpoint
            return []

        # WavLM speaker filter
        audio_16k = resample_to(audio, sr, 16000)
        carlin_segs = []
        for s, e in vad_segs:
            chunk_16k = audio_16k[int(s*16000):int(min(e, s+10)*16000)]
            if len(chunk_16k) < 8000:
                continue
            sim = cosine_sim(wavlm_embed(chunk_16k), ref_emb)
            if sim >= MIN_CARLIN_SIM:
                carlin_segs.append({"start_s": round(s, 3), "end_s": round(e, 3),
                                    "duration_s": round(e-s, 3), "speaker_sim": round(sim, 4)})
        carlin_dur = sum(s["duration_s"] for s in carlin_segs)
        print(f"  Carlin filter: {len(carlin_segs)} segs, {carlin_dur/60:.1f} min "
              f"({100*carlin_dur/max(vad_dur,1):.0f}%)")

        # Macro-blocks
        blocks = make_macro_blocks(carlin_segs)
        print(f"  Macro-blocks: {len(blocks)}")

        # Partial checkpoint for intra-episode resume
        partial_jsonl = f"{OUTPUT_DIR}/{ep_id}.partial.jsonl"
        resume_from_block = 0
        ep_chunks = []

        if os.path.exists(partial_jsonl):
            with open(partial_jsonl) as f:
                staged = []
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if "_block_done" in rec:
                        # Only keep chunks from fully-completed blocks
                        ep_chunks.extend(staged)
                        staged = []
                        resume_from_block = rec["_block_done"] + 1
                    else:
                        staged.append(rec)
                # staged (orphans from an incomplete block) are intentionally dropped
            if resume_from_block > 0:
                print(f"  RESUME: skipping blocks 0–{resume_from_block-1}, "
                      f"{len(ep_chunks)} chunks saved")

        partial_f = open(partial_jsonl, "a")

        for block_idx, block in enumerate(tqdm(blocks, desc=f"  {ep_id}", leave=False)):
            if block_idx < resume_from_block:
                continue

            bs = int(block["start_s"] * sr)
            be = int(block["end_s"] * sr)
            block_audio = audio[bs:be]
            block_16k = resample_to(block_audio, sr, 16000).astype("float32")

            try:
                segments, _ = whisper.transcribe(
                    block_16k, language="en", word_timestamps=True, beam_size=5,
                )
                words = []
                logprobs = []
                for seg in segments:
                    logprobs.append(seg.avg_logprob)
                    if seg.words:
                        for w in seg.words:
                            words.append({"word": w.word.strip(), "start": w.start, "end": w.end})
                avg_logprob = sum(logprobs) / len(logprobs) if logprobs else -999.0
            except Exception as e:
                print(f"  WARN: transcription failed: {e}")
                partial_f.write(json.dumps({"_block_done": block_idx}) + "\n")
                partial_f.flush()
                continue

            if not words:
                partial_f.write(json.dumps({"_block_done": block_idx}) + "\n")
                partial_f.flush()
                continue

            sub_chunks = resegment(words, source_start_s=block["start_s"])
            for chunk in sub_chunks:
                chunk["avg_logprob"] = avg_logprob
                chunk["source_episode"] = ep_id
                chunk["speaker_sim"] = block["speaker_sim"]

                abs_cs = int(chunk["start_s"] * sr)
                abs_ce = int(chunk["end_s"] * sr)
                chunk_audio = audio[abs_cs:abs_ce]
                if len(chunk_audio) == 0:
                    continue
                if not passes_quality(chunk, chunk_audio, sr):
                    continue

                chunk_id = f"{ep_id}_{len(ep_chunks):04d}"
                chunk_wav = f"{CHUNKS_DIR}/{chunk_id}.wav"
                sf.write(chunk_wav, chunk_audio, sr)
                chunk["chunk_id"] = chunk_id
                chunk["audio_path"] = chunk_wav
                ep_chunks.append(chunk)
                partial_f.write(json.dumps(chunk) + "\n")

            partial_f.write(json.dumps({"_block_done": block_idx}) + "\n")
            partial_f.flush()

        partial_f.close()

        # Promote partial → final checkpoint
        with open(ep_jsonl, "w") as f:
            for c in ep_chunks:
                f.write(json.dumps(c) + "\n")
        if os.path.exists(partial_jsonl):
            os.unlink(partial_jsonl)

        print(f"  {ep_id}: {len(ep_chunks)} valid chunks, "
              f"{sum(c['duration_s'] for c in ep_chunks)/60:.1f} min clean audio")
        return ep_chunks

    # -----------------------------------------------------------------------
    # Run all episodes — commit after each to preserve progress on preemption
    # -----------------------------------------------------------------------
    all_chunks = []
    for wav_path in wav_paths:
        chunks = process_episode(wav_path)
        all_chunks.extend(chunks)
        vol.commit()  # flush per-episode JSONL + chunk WAVs to volume

    if not all_chunks:
        raise RuntimeError("No valid chunks produced.")

    # -----------------------------------------------------------------------
    # Dry-run summary
    # -----------------------------------------------------------------------
    if dry_run:
        dur = sum(c["duration_s"] for c in all_chunks)
        wpm_vals = [c["word_count"] / (c["duration_s"] / 60) for c in all_chunks]
        snr_vals = [c.get("snr_db", 0) for c in all_chunks]
        print(f"\n{'='*55}")
        print("DRY RUN COMPLETE")
        print(f"  Valid chunks:  {len(all_chunks)}")
        print(f"  Clean audio:   {dur/60:.1f} min")
        print(f"  Avg chunk dur: {dur/len(all_chunks):.1f}s")
        print(f"  Mean WPM:      {np.mean(wpm_vals):.0f}")
        print(f"  Mean SNR:      {np.mean(snr_vals):.1f} dB")
        print("="*55)
        vol.commit()
        return {"chunks": len(all_chunks), "clean_min": round(dur/60, 1)}

    # -----------------------------------------------------------------------
    # Full run: train/val split + final JSONL
    # -----------------------------------------------------------------------
    episodes_seen = list({c["source_episode"] for c in all_chunks})
    random.seed(42)
    random.shuffle(episodes_seen)
    n_val = max(1, int(len(episodes_seen) * 0.05))
    val_eps = set(episodes_seen[:n_val])
    train_eps = set(episodes_seen[n_val:])

    train_chunks = [c for c in all_chunks if c["source_episode"] in train_eps]
    val_chunks = [c for c in all_chunks if c["source_episode"] in val_eps]

    with open(f"{OUTPUT_DIR}/train.jsonl", "w") as f:
        for c in train_chunks:
            f.write(json.dumps(c) + "\n")
    with open(f"{OUTPUT_DIR}/val.jsonl", "w") as f:
        for c in val_chunks:
            f.write(json.dumps(c) + "\n")

    total_s = sum(c["duration_s"] for c in all_chunks)
    stats = {
        "total_chunks": len(all_chunks),
        "train_chunks": len(train_chunks),
        "val_chunks": len(val_chunks),
        "total_clean_hours": round(total_s / 3600, 2),
        "mean_chunk_s": round(total_s / len(all_chunks), 1),
    }
    with open(f"{OUTPUT_DIR}/corpus_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*55}")
    print("CORPUS BUILD COMPLETE")
    print(f"  Total chunks:  {stats['total_chunks']}")
    print(f"  Train / Val:   {stats['train_chunks']} / {stats['val_chunks']}")
    print(f"  Clean audio:   {stats['total_clean_hours']:.1f} hrs")
    print("="*55)

    vol.commit()
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(dry_run: bool = False, full: bool = False):
    if not dry_run and not full:
        print("Specify --dry-run or --full")
        print("  modal run scripts/modal/phase31_corpus_build.py --dry-run")
        print("  modal run --detach scripts/modal/phase31_corpus_build.py --full")
        return
    result = build_corpus.remote(dry_run=dry_run)
    print(f"Result: {result}")
