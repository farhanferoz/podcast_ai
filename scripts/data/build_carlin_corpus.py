"""Phase 3.1 — Build Carlin training corpus from Hardcore History OPUS files.

Pipeline:
  1. ffmpeg: opus → 24kHz mono wav (parallelized)
  2. Energy VAD: detect all speech segments ≥ 3s (no external model, no gating)
  3. WavLM speaker filter: keep only Carlin-like segments (cosine_sim ≥ 0.70 vs reference)
  4. Whisper large-v3: transcribe with word-level timestamps
  5. Re-segment to 15-30s sentence-aligned chunks
  6. Quality filter: SNR ≥ 20 dB, speech rate 120-200 wpm, whisper avg_logprob > -0.5
  7. Output JSONL + stats; train/val 95/5 split by episode

No pyannote/gated models needed. WavLM and Whisper are open-access.

Fail-early approach: --dry-run processes only ep09 (34 min). Validate before full corpus.

Memory note (Intel Arc unified memory):
  - GPU and CPU share the same physical RAM pool (~28.5 GB)
  - Whisper uses XPU if available AND ≥ 11 GB free; else CPU fallback
  - WavLM and Whisper are loaded/unloaded sequentially

Usage:
    uv run python scripts/data/build_carlin_corpus.py --dry-run
    uv run python scripts/data/build_carlin_corpus.py --full
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# pkg_resources shim — must come before any other imports
# ---------------------------------------------------------------------------
import sys
import types

try:
    import pkg_resources  # noqa: F401
except ImportError:
    _pr = types.ModuleType("pkg_resources")
    _pr.require = lambda *a, **kw: None  # type: ignore[attr-defined]
    _pr.get_distribution = lambda n: types.SimpleNamespace(version="0.0.0")  # type: ignore[attr-defined]
    _pr.DistributionNotFound = ImportError  # type: ignore[attr-defined]
    _pr.VersionConflict = ValueError  # type: ignore[attr-defined]
    _pr.resource_string = lambda *a, **kw: b""  # type: ignore[attr-defined]
    _pr.resource_filename = lambda *a, **kw: ""  # type: ignore[attr-defined]
    sys.modules["pkg_resources"] = _pr

# ---------------------------------------------------------------------------
# Standard imports
# ---------------------------------------------------------------------------
import argparse
import gc
import json
import logging
import os
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import gcd
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
from scipy.signal import resample_poly
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SOURCE_DIR = Path("/mnt/z/media/Podcasts/Dan Carlin - Hardcore History OPUS")
REF_CLIP = Path("/home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav")
OUTPUT_DIR = Path("/home/ff235/dev/podcast_ai/data/carlin_corpus")
WAV_DIR = OUTPUT_DIR / "wavs"
CHUNKS_DIR = OUTPUT_DIR / "chunks"
TRAIN_JSONL = OUTPUT_DIR / "train.jsonl"
VAL_JSONL = OUTPUT_DIR / "val.jsonl"
STATS_JSON = OUTPUT_DIR / "corpus_stats.json"

DRY_RUN_EPISODE = "09-darkness-buries-the-bronze-age.opus"

# Quality thresholds
MIN_SNR_DB = 15.0          # podcasts may have light background music; 20 was too strict
MIN_SPEECH_RATE_WPM = 100
MAX_SPEECH_RATE_WPM = 260  # Carlin accelerates heavily in dramatic moments
MIN_WHISPER_LOGPROB = -1.0  # -0.5 was over-filtering; -1.0 matches Whisper typical range
MIN_CARLIN_SIM = 0.70          # WavLM cosine similarity to accept segment as Carlin
MIN_SEGMENT_DURATION_S = 3.0   # minimum speech segment from VAD
TARGET_CHUNK_MIN_S = 10.0   # lowered from 15 — short Carlin segments still capture style
TARGET_CHUNK_MAX_S = 30.0

VAL_FRACTION = 0.05
WHISPER_MODEL_SIZE = "large-v3"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resample_to(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
    if from_sr == to_sr:
        return audio
    g = gcd(to_sr, from_sr)
    return resample_poly(audio.astype("float64"), to_sr // g, from_sr // g).astype("float32")


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# Step 1: ffmpeg conversion
# ---------------------------------------------------------------------------

def convert_to_wav(opus_path: Path, wav_path: Path) -> bool:
    """Convert opus to 24kHz mono wav. Returns True on success."""
    if wav_path.exists() and wav_path.stat().st_size > 0:
        return True
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", str(opus_path),
             "-ar", "24000", "-ac", "1", "-sample_fmt", "s16", str(wav_path)],
            capture_output=True, timeout=600,
        )
        return result.returncode == 0
    except Exception as e:
        log.error(f"ffmpeg failed for {opus_path.name}: {e}")
        return False


def _convert_worker(args):
    return convert_to_wav(*args)


def convert_all(episodes: list[Path], wav_dir: Path, workers: int = 4) -> list[Path]:
    """Parallel ffmpeg conversion. Returns list of successful wav paths."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    pairs = [(ep, wav_dir / (ep.stem + ".wav")) for ep in episodes]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_convert_worker, p): p for p in pairs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="ffmpeg"):
            opus_path, wav_path = futures[fut]
            if fut.result():
                results.append(wav_path)
            else:
                log.warning(f"Conversion failed: {opus_path.name}")
    return results


# ---------------------------------------------------------------------------
# Step 2: Energy VAD
# ---------------------------------------------------------------------------

def energy_vad(
    audio: np.ndarray,
    sr: int,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    threshold_ratio: float = 0.04,
    min_speech_s: float = MIN_SEGMENT_DURATION_S,
    min_silence_s: float = 0.4,
) -> list[tuple[float, float]]:
    """
    Simple RMS energy VAD. Returns list of (start_s, end_s) speech segments.

    threshold_ratio: frames with RMS > max_RMS * threshold_ratio are speech.
    Speech segments shorter than min_speech_s are discarded.
    Silence gaps shorter than min_silence_s are bridged.
    """
    frame_len = int(sr * frame_ms / 1000)
    hop_len = int(sr * hop_ms / 1000)

    # Compute RMS per frame
    rms = []
    for i in range(0, len(audio) - frame_len, hop_len):
        chunk = audio[i:i + frame_len]
        rms.append(float(np.sqrt(np.mean(chunk ** 2))))
    rms = np.array(rms)
    if len(rms) == 0:
        return []

    threshold = rms.max() * threshold_ratio
    is_speech = rms > threshold

    # Convert frame labels to segments
    segments = []
    in_speech = False
    start_frame = 0
    for i, s in enumerate(is_speech):
        if s and not in_speech:
            in_speech = True
            start_frame = i
        elif not s and in_speech:
            in_speech = False
            segments.append((start_frame * hop_len / sr, i * hop_len / sr))
    if in_speech:
        segments.append((start_frame * hop_len / sr, len(audio) / sr))

    # Bridge short silences
    merged = []
    for seg in segments:
        if merged and seg[0] - merged[-1][1] < min_silence_s:
            merged[-1] = (merged[-1][0], seg[1])
        else:
            merged.append(list(seg))

    # Keep only segments ≥ min_speech_s
    return [(s, e) for s, e in merged if e - s >= min_speech_s]


# ---------------------------------------------------------------------------
# Step 3: WavLM speaker filter
# ---------------------------------------------------------------------------

def wavlm_embed(extractor, model, audio_16k: np.ndarray) -> np.ndarray:
    """Mean-pooled WavLM embedding for a 16kHz mono audio array."""
    # Limit to 30s to keep memory reasonable
    audio_16k = audio_16k[:16000 * 30]
    inputs = extractor(audio_16k, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state.mean(dim=1).squeeze().numpy()


def filter_carlin_segments(
    audio: np.ndarray,
    sr: int,
    vad_segments: list[tuple[float, float]],
    extractor,
    wavlm_model,
    ref_embedding: np.ndarray,
    sim_threshold: float = MIN_CARLIN_SIM,
    max_embed_s: float = 10.0,  # max seconds per segment for embedding (cost control)
) -> list[dict]:
    """
    Filter VAD segments by WavLM cosine similarity to reference embedding.
    Returns list of {start_s, end_s, duration_s, speaker_sim}.
    """
    audio_16k = resample_to(audio, sr, 16000)
    kept = []
    for start_s, end_s in vad_segments:
        s = int(start_s * 16000)
        # Use up to max_embed_s from the start of the segment for embedding
        e = int(min(end_s, start_s + max_embed_s) * 16000)
        chunk = audio_16k[s:e]
        if len(chunk) < 8000:  # < 0.5s at 16kHz
            continue
        emb = wavlm_embed(extractor, wavlm_model, chunk)
        sim = cosine_sim(emb, ref_embedding)
        if sim >= sim_threshold:
            kept.append({
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "duration_s": round(end_s - start_s, 3),
                "speaker_sim": round(sim, 4),
            })
    return kept


# ---------------------------------------------------------------------------
# Step 3b: Group short segments into macro-blocks for transcription
# ---------------------------------------------------------------------------

def _split_long_seg(seg: dict, max_s: float) -> list[dict]:
    """Split a segment exceeding max_s into equal sub-segments."""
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


def make_macro_blocks(
    carlin_segs: list[dict],
    max_block_s: float = 90.0,
    max_gap_s: float = 5.0,   # Carlin's dramatic pauses are 2-4s; music breaks >>5s
) -> list[dict]:
    """
    Group consecutive Carlin segments into macro-blocks for batch transcription.

    A macro-block includes the natural silence gaps between its segments so that
    Whisper word timestamps are contiguous and correct relative to the block start.
    Gaps > max_gap_s (music interludes, long pauses) force a block boundary.

    Returns list of {start_s, end_s, duration_s, segs, speaker_sim}.
    """
    if not carlin_segs:
        return []

    # Pre-split any individual segments that already exceed max_block_s
    flat: list[dict] = []
    for seg in carlin_segs:
        flat.extend(_split_long_seg(seg, max_block_s))

    blocks: list[list[dict]] = [[flat[0]]]
    for seg in flat[1:]:
        gap = seg["start_s"] - blocks[-1][-1]["end_s"]
        span = seg["end_s"] - blocks[-1][0]["start_s"]
        if gap > max_gap_s or span > max_block_s:
            blocks.append([seg])
        else:
            blocks[-1].append(seg)

    result = []
    for segs in blocks:
        result.append({
            "start_s": segs[0]["start_s"],
            "end_s": segs[-1]["end_s"],
            "duration_s": segs[-1]["end_s"] - segs[0]["start_s"],
            "segs": segs,
            "speaker_sim": sum(s["speaker_sim"] for s in segs) / len(segs),
        })
    return result


# ---------------------------------------------------------------------------
# Step 4: Whisper transcription
# ---------------------------------------------------------------------------

def pick_whisper_device() -> str:
    """
    faster-whisper supports CUDA and CPU only (not XPU).
    Use CUDA if available, else CPU with int8 quantization.
    """
    try:
        import torch
        if torch.cuda.is_available():
            log.info("Whisper device: CUDA")
            return "cuda"
    except Exception:
        pass
    log.info("Whisper device: CPU (int8)")
    return "cpu"


def load_whisper(model_size: str):
    """Load faster-whisper model. Returns (model, device) tuple."""
    from faster_whisper import WhisperModel
    device = pick_whisper_device()
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    log.info(f"faster-whisper {model_size} loaded on {device} ({compute_type})")
    return model


def transcribe_segment(
    whisper_model,
    audio: np.ndarray,
    sr: int,
) -> dict | None:
    """Transcribe audio chunk with faster-whisper. Returns {text, avg_logprob, words} or None."""
    try:
        audio_16k = resample_to(audio, sr, 16000).astype("float32")
        segments, _info = whisper_model.transcribe(
            audio_16k, language="en", word_timestamps=True, beam_size=5,
        )
        words = []
        logprobs = []
        text_parts = []
        for seg in segments:
            logprobs.append(seg.avg_logprob)
            text_parts.append(seg.text)
            if seg.words:
                for w in seg.words:
                    words.append({"word": w.word.strip(), "start": w.start, "end": w.end})
        if not text_parts:
            return None
        avg_logprob = float(sum(logprobs) / len(logprobs))
        return {"text": "".join(text_parts).strip(), "avg_logprob": avg_logprob, "words": words}
    except Exception as e:
        log.warning(f"Whisper transcription failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Step 5: Re-segment to 15-30s sentence-aligned chunks
# ---------------------------------------------------------------------------

def resegment(words: list[dict], source_start_s: float) -> list[dict]:
    """Group words into 15-30s chunks at sentence boundaries."""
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
        is_last = (i == len(words) - 1)

        flush = (
            chunk_dur >= TARGET_CHUNK_MAX_S
            or (chunk_dur >= TARGET_CHUNK_MIN_S and is_sentence_end)
            or is_last
        )
        if flush and current_words:
            start = current_words[0]["start"]
            end = current_words[-1]["end"]
            dur = end - start
            text = " ".join(cw["word"] for cw in current_words).strip()
            if dur >= 3.0 and text:
                chunks.append({
                    "text": text,
                    "start_s": round(source_start_s + start, 3),
                    "end_s": round(source_start_s + end, 3),
                    "duration_s": round(dur, 3),
                    "word_count": len(current_words),
                })
            current_words = []
            if i + 1 < len(words):
                current_start = words[i + 1]["start"]

    return chunks


# ---------------------------------------------------------------------------
# Step 6: Quality filter
# ---------------------------------------------------------------------------

def compute_snr(audio: np.ndarray, percentile_noise: float = 10.0) -> float:
    """Estimate SNR from RMS frame distribution."""
    frame_len = 1024
    rms_vals = [
        float(np.sqrt(np.mean(audio[i:i + frame_len] ** 2)))
        for i in range(0, len(audio) - frame_len, frame_len)
    ]
    if not rms_vals:
        return 0.0
    arr = np.array(rms_vals)
    noise = np.percentile(arr, percentile_noise) + 1e-8
    signal = np.mean(arr) + 1e-8
    return float(20 * np.log10(signal / noise))


def passes_quality(chunk: dict, audio: np.ndarray, sr: int) -> bool:
    dur = chunk["duration_s"]
    if not (TARGET_CHUNK_MIN_S <= dur <= TARGET_CHUNK_MAX_S + 10):
        return False
    wpm = chunk["word_count"] / (dur / 60.0) if dur > 0 else 0
    if not (MIN_SPEECH_RATE_WPM <= wpm <= MAX_SPEECH_RATE_WPM):
        return False
    if chunk.get("avg_logprob", -999) < MIN_WHISPER_LOGPROB:
        return False
    snr = compute_snr(audio)
    chunk["snr_db"] = round(snr, 1)
    if snr < MIN_SNR_DB:
        return False
    return True


# ---------------------------------------------------------------------------
# Per-episode pipeline
# ---------------------------------------------------------------------------

def process_episode(
    wav_path: Path,
    episode_id: str,
    wavlm_extractor,
    wavlm_model,
    ref_embedding: np.ndarray,
    whisper_model,
    chunks_dir: Path,
) -> list[dict]:
    log.info(f"\n{'='*60}\nProcessing: {episode_id}\n{'='*60}")

    audio, sr = sf.read(str(wav_path), dtype="float32")
    total_dur_s = len(audio) / sr
    log.info(f"  Duration: {total_dur_s/60:.1f} min")

    # Step 2: Energy VAD
    vad_segs = energy_vad(audio, sr)
    vad_dur = sum(e - s for s, e in vad_segs)
    log.info(f"  VAD: {len(vad_segs)} segments, {vad_dur/60:.1f} min speech")

    if not vad_segs:
        log.warning(f"  No speech detected in {episode_id}")
        return []

    # Step 3: WavLM speaker filter
    carlin_segs = filter_carlin_segments(audio, sr, vad_segs, wavlm_extractor, wavlm_model, ref_embedding)
    carlin_dur = sum(s["duration_s"] for s in carlin_segs)
    carlin_ratio = carlin_dur / max(vad_dur, 1.0)
    log.info(
        f"  Carlin filter: {len(carlin_segs)} segs, {carlin_dur/60:.1f} min "
        f"({carlin_ratio*100:.0f}% of speech)"
    )

    if carlin_ratio < 0.5:
        log.warning(
            f"  Only {carlin_ratio*100:.0f}% passed Carlin filter — "
            f"consider lowering MIN_CARLIN_SIM or checking reference clip"
        )

    # Step 3b: Group into macro-blocks (avoids transcribing tiny 3-8s segments individually)
    blocks = make_macro_blocks(carlin_segs)
    block_durs = [b["duration_s"] for b in blocks]
    log.info(
        f"  Macro-blocks: {len(blocks)}, avg {np.mean(block_durs):.0f}s, "
        f"max {max(block_durs):.0f}s"
    )

    # Step 4-5-6: Transcribe macro-blocks, re-segment, filter
    # Block-level checkpointing: partial JSONL tracks completed blocks so a restart
    # can skip already-done blocks within this episode.
    partial_jsonl = chunks_dir.parent / f"{episode_id}.partial.jsonl"
    resume_from_block = 0
    episode_chunks = []

    if partial_jsonl.exists():
        with open(partial_jsonl) as f:
            staged: list[dict] = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "_block_done" in rec:
                    # Only keep chunks from fully-completed blocks
                    episode_chunks.extend(staged)
                    staged = []
                    resume_from_block = rec["_block_done"] + 1
                else:
                    staged.append(rec)
            # staged (orphans from last incomplete block) are intentionally dropped
        if resume_from_block > 0:
            log.info(f"  RESUME: {episode_id} — skipping blocks 0–{resume_from_block-1}, "
                     f"{len(episode_chunks)} chunks already saved")

    partial_f = open(partial_jsonl, "a")  # append mode — safe to restart

    for block_idx, block in enumerate(tqdm(blocks, desc=f"  {episode_id}", leave=False)):
        if block_idx < resume_from_block:
            continue  # already done

        bs = int(block["start_s"] * sr)
        be = int(block["end_s"] * sr)
        block_audio = audio[bs:be]  # includes natural silence gaps between segments

        tr = transcribe_segment(whisper_model, block_audio, sr)
        if not tr or not tr["words"]:
            partial_f.write(json.dumps({"_block_done": block_idx}) + "\n")
            partial_f.flush()
            continue

        sub_chunks = resegment(tr["words"], source_start_s=block["start_s"])
        for chunk in sub_chunks:
            chunk["avg_logprob"] = tr["avg_logprob"]
            chunk["source_episode"] = episode_id
            chunk["speaker_sim"] = block["speaker_sim"]

            abs_cs = int(chunk["start_s"] * sr)
            abs_ce = int(chunk["end_s"] * sr)
            chunk_audio = audio[abs_cs:abs_ce]
            if len(chunk_audio) == 0:
                continue

            if not passes_quality(chunk, chunk_audio, sr):
                continue

            chunk_id = f"{episode_id}_{len(episode_chunks):04d}"
            chunk_wav = chunks_dir / f"{chunk_id}.wav"
            sf.write(str(chunk_wav), chunk_audio, sr)
            chunk["chunk_id"] = chunk_id
            chunk["audio_path"] = str(chunk_wav)
            episode_chunks.append(chunk)
            partial_f.write(json.dumps(chunk) + "\n")

        # Mark block as done
        partial_f.write(json.dumps({"_block_done": block_idx}) + "\n")
        partial_f.flush()

    partial_f.close()

    log.info(
        f"  {episode_id}: {len(episode_chunks)} valid chunks, "
        f"{sum(c['duration_s'] for c in episode_chunks)/60:.1f} min clean audio"
    )
    return episode_chunks


# ---------------------------------------------------------------------------
# Spot-check output (human inspection)
# ---------------------------------------------------------------------------

def whisper_spot_check(chunks: list[dict], n: int = 3) -> None:
    print(f"\n{'='*60}")
    print("SPOT-CHECK — listen to these and verify text matches:")
    print("="*60)
    for c in random.sample(chunks, min(n, len(chunks))):
        wpm = c["word_count"] / (c["duration_s"] / 60)
        print(f"\n  File:  {c['audio_path']}")
        print(f"  Time:  {c['start_s']:.1f}s – {c['end_s']:.1f}s ({c['duration_s']:.1f}s)")
        print(f"  Text:  {c['text'][:200]}")
        print(f"  WPM:   {wpm:.0f}  | SNR: {c.get('snr_db', '?')} dB | sim: {c['speaker_sim']:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--whisper-model", default=WHISPER_MODEL_SIZE)
    args = parser.parse_args()
    if not args.dry_run and not args.full:
        parser.error("Specify --dry-run or --full")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    all_episodes = sorted(SOURCE_DIR.glob("*.opus"))
    if not all_episodes:
        raise FileNotFoundError(f"No .opus files in {SOURCE_DIR}")

    if args.dry_run:
        episodes = [p for p in all_episodes if p.name == DRY_RUN_EPISODE]
        if not episodes:
            raise FileNotFoundError(f"Dry-run episode not found: {DRY_RUN_EPISODE}")
        log.info(f"DRY RUN: {episodes[0].name}")
    else:
        episodes = all_episodes
        log.info(f"FULL RUN: {len(episodes)} episodes")

    # Step 1: ffmpeg
    log.info("\n--- Step 1: ffmpeg conversion ---")
    wav_paths = convert_all(episodes, WAV_DIR, workers=min(4, len(episodes)))
    if not wav_paths:
        raise RuntimeError("All ffmpeg conversions failed")
    log.info(f"Converted: {len(wav_paths)}/{len(episodes)}")

    # Load WavLM (open-access, no gating)
    log.info("\n--- Loading WavLM-base-plus for speaker ID ---")
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel
    wavlm_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    wavlm_model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
    # Run on CPU — WavLM is small (~0.4 GB), safe even with unified memory
    wavlm_model.to("cpu")
    log.info("WavLM loaded on CPU")

    # Reference embedding
    ref_audio, ref_sr = sf.read(str(REF_CLIP), dtype="float32")
    ref_16k = resample_to(ref_audio, ref_sr, 16000)
    ref_embedding = wavlm_embed(wavlm_extractor, wavlm_model, ref_16k)
    log.info(f"Reference embedding: shape {ref_embedding.shape}")

    # Load Whisper (faster-whisper backend)
    log.info(f"\n--- Loading faster-whisper {args.whisper_model} ---")
    whisper_model = load_whisper(args.whisper_model)

    # Process episodes — with per-episode checkpoint for resume support
    # Each completed episode writes its chunks to OUTPUT_DIR/{episode_id}.jsonl
    # On restart, episodes with an existing .jsonl are skipped and reloaded.
    all_chunks: list[dict] = []
    for wav_path in wav_paths:
        ep_id = wav_path.stem
        ep_jsonl = OUTPUT_DIR / f"{ep_id}.jsonl"

        if ep_jsonl.exists():
            # Resume: reload already-processed episode
            with open(ep_jsonl) as f:
                ep_chunks = [json.loads(line) for line in f if line.strip()]
            log.info(f"  RESUME: {ep_id} — reloaded {len(ep_chunks)} chunks from checkpoint")
            all_chunks.extend(ep_chunks)
            continue

        chunks = process_episode(
            wav_path, ep_id,
            wavlm_extractor, wavlm_model, ref_embedding,
            whisper_model, CHUNKS_DIR,
        )
        # Save episode checkpoint (promotes partial → final)
        with open(ep_jsonl, "w") as f:
            for c in chunks:
                f.write(json.dumps(c) + "\n")
        # Remove partial file now that episode is complete
        partial = OUTPUT_DIR / f"{ep_id}.partial.jsonl"
        if partial.exists():
            partial.unlink()
        log.info(f"  Checkpoint saved: {ep_jsonl}")
        all_chunks.extend(chunks)

    if not all_chunks:
        raise RuntimeError("No valid chunks produced — check VAD/speaker filter/quality gates")

    if args.dry_run:
        dry_dur = sum(c["duration_s"] for c in all_chunks)
        wpm_vals = [c["word_count"] / (c["duration_s"] / 60) for c in all_chunks]
        snr_vals = [c.get("snr_db", 0.0) for c in all_chunks]

        # Yield projection — use actual OPUS durations (ep09 is atypically short)
        ep_dur = len(sf.read(str(wav_paths[0]), dtype="float32")[0]) / 24000
        total_opus_dur_s = 0.0
        for ep in all_episodes:
            try:
                r = subprocess.run(
                    ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                     "-of", "csv=p=0", str(ep)],
                    capture_output=True, text=True, timeout=10,
                )
                total_opus_dur_s += float(r.stdout.strip() or 0)
            except Exception:
                total_opus_dur_s += ep_dur  # fallback: assume same as dry-run ep
        yield_frac = dry_dur / max(ep_dur, 1.0)
        proj_clean_hrs = total_opus_dur_s * yield_frac / 3600

        print(f"\n{'='*60}")
        print("DRY RUN COMPLETE")
        print(f"  Valid chunks:     {len(all_chunks)}")
        print(f"  Clean audio:      {dry_dur/60:.1f} min from {ep_dur/60:.1f} min episode")
        print(f"  Avg chunk dur:    {dry_dur/max(1, len(all_chunks)):.1f}s")
        print(f"  Mean WPM:         {np.mean(wpm_vals):.0f}  (range {np.min(wpm_vals):.0f}–{np.max(wpm_vals):.0f})")
        print(f"  Mean SNR:         {np.mean(snr_vals):.1f} dB")
        print(f"  Yield projection: ~{proj_clean_hrs:.0f} hrs clean audio from all 65 episodes")
        if proj_clean_hrs < 20:
            print(f"  WARNING: projected yield < 20 hrs — lower SNR threshold if this fails")
        print("="*60)

        # Save dry-run JSONL for inspection
        dry_jsonl = OUTPUT_DIR / "dry_run_chunks.jsonl"
        with open(dry_jsonl, "w") as f:
            for c in all_chunks:
                f.write(json.dumps(c) + "\n")
        log.info(f"Dry-run JSONL: {dry_jsonl}")

        whisper_spot_check(all_chunks, n=3)

        print(f"\nNEXT STEPS:")
        print(f"  1. Listen to spot-check files above with transcript open")
        print(f"  2. Verify: 100% Carlin voice, text matches audio, clean audio, sentence boundaries")
        print(f"  3. If OK: uv run python scripts/data/build_carlin_corpus.py --full")
        return

    # Full run: train/val split by episode
    episodes_in_corpus = list({c["source_episode"] for c in all_chunks})
    random.seed(42)
    random.shuffle(episodes_in_corpus)
    n_val = max(1, int(len(episodes_in_corpus) * VAL_FRACTION))
    val_eps = set(episodes_in_corpus[:n_val])
    train_eps = set(episodes_in_corpus[n_val:])

    train_chunks = [c for c in all_chunks if c["source_episode"] in train_eps]
    val_chunks = [c for c in all_chunks if c["source_episode"] in val_eps]

    with open(TRAIN_JSONL, "w") as f:
        for c in train_chunks:
            f.write(json.dumps(c) + "\n")
    with open(VAL_JSONL, "w") as f:
        for c in val_chunks:
            f.write(json.dumps(c) + "\n")

    total_clean_s = sum(c["duration_s"] for c in all_chunks)
    stats = {
        "total_chunks": len(all_chunks),
        "train_chunks": len(train_chunks),
        "val_chunks": len(val_chunks),
        "val_episodes": sorted(val_eps),
        "total_clean_hours": round(total_clean_s / 3600, 2),
        "mean_chunk_duration_s": round(total_clean_s / max(1, len(all_chunks)), 1),
        "mean_snr_db": round(float(np.mean([c.get("snr_db", 0) for c in all_chunks])), 1),
    }
    with open(STATS_JSON, "w") as f:
        json.dump(stats, f, indent=2)

    log.info(f"\n{'='*60}")
    log.info("CORPUS BUILD COMPLETE")
    log.info(f"  Total chunks:  {stats['total_chunks']}")
    log.info(f"  Train / Val:   {stats['train_chunks']} / {stats['val_chunks']}")
    log.info(f"  Clean audio:   {stats['total_clean_hours']:.1f} hrs")
    log.info(f"  Train JSONL:   {TRAIN_JSONL}")
    log.info(f"  Val JSONL:     {VAL_JSONL}")
    log.info("="*60)


if __name__ == "__main__":
    main()
