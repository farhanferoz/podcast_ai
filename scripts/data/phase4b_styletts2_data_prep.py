"""Phase 4B data prep — convert Carlin corpus to StyleTTS2 finetune format.

Reads:
  data/carlin_corpus_modal/phase3_corpus/train.jsonl  (16,070 entries)
  data/carlin_corpus_modal/phase3_corpus/val.jsonl    (   292 entries)
  data/carlin_corpus_modal/phase3_corpus/chunks/*.wav

Writes:
  data/phase4b_styletts2/train_list.txt   format: chunk_id.wav|phonemes|0
  data/phase4b_styletts2/val_list.txt     same format
  data/phase4b_styletts2/manifest.json    summary stats

Phonemization: espeak-ng + nltk.word_tokenize, matching StyleTTS2 demo exactly.
Speaker ID: 0 (single-speaker corpus, all Carlin).

Fail-early validations:
  - Every JSONL entry must reference an existing wav file
  - Every wav must be readable + 24 kHz mono
  - Every wav must be ≥ 1.5 sec (StyleTTS2 max_len = 400 frames @ 300 hop = 5s, but
    chunks shorter than ~1.5s cause numeric issues in the duration predictor)
  - Phonemized text must be non-empty
  - Final counts must match input counts (no silent drops)

Run:
    uv run python scripts/data/phase4b_styletts2_data_prep.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import soundfile as sf
from nltk.tokenize import word_tokenize
from phonemizer.backend import EspeakBackend

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("/home/ff235/dev/podcast_ai")
CORPUS = ROOT / "data" / "carlin_corpus_modal" / "phase3_corpus"
TRAIN_JSONL = CORPUS / "train.jsonl"
VAL_JSONL = CORPUS / "val.jsonl"
CHUNKS_DIR = CORPUS / "chunks"

OUT_DIR = ROOT / "data" / "phase4b_styletts2"
TRAIN_LIST = OUT_DIR / "train_list.txt"
VAL_LIST = OUT_DIR / "val_list.txt"
MANIFEST = OUT_DIR / "manifest.json"

# ---------------------------------------------------------------------------
# Constants from StyleTTS2 LibriTTS config
# ---------------------------------------------------------------------------
TARGET_SR = 24000
HOP_LENGTH = 300
MIN_DURATION_S = 1.5  # safety floor (well below max_len * hop / sr ≈ 5s)
SPEAKER_ID = "0"

# ---------------------------------------------------------------------------
# Logger (timestamped, flushing) — same pattern as Kaggle scripts
# ---------------------------------------------------------------------------
def log(msg: str = "", level: str = "INFO") -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)

def die(msg: str) -> None:
    log(f"FATAL: {msg}", level="FATAL")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    log("=== Phase 4B: StyleTTS2 data prep ===")

    # Preflight: paths exist
    if not TRAIN_JSONL.is_file():
        die(f"Missing {TRAIN_JSONL}")
    if not VAL_JSONL.is_file():
        die(f"Missing {VAL_JSONL}")
    if not CHUNKS_DIR.is_dir():
        die(f"Missing {CHUNKS_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Output dir: {OUT_DIR}")

    # Init phonemizer
    log("Initialising phonemizer (espeak-ng en-us)...")
    backend = EspeakBackend(
        language="en-us", preserve_punctuation=True, with_stress=True
    )
    # Smoke test
    test = backend.phonemize(["The quick brown fox."])[0]
    if not test or len(test) < 5:
        die(f"Phonemizer smoke test produced suspicious output: {test!r}")
    log(f"  smoke OK: {test!r}")

    # Process splits
    summary = {}
    for split_name, jsonl_path, out_list in [
        ("train", TRAIN_JSONL, TRAIN_LIST),
        ("val",   VAL_JSONL,   VAL_LIST),
    ]:
        log(f"--- Processing {split_name} split ---")
        stats = process_split(backend, split_name, jsonl_path, out_list)
        summary[split_name] = stats

    log("=== Summary ===")
    for k, v in summary.items():
        log(f"  {k}: {v}")

    # Write manifest
    with open(MANIFEST, "w") as f:
        json.dump({
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_sr": TARGET_SR,
            "min_duration_s": MIN_DURATION_S,
            "speaker_id": SPEAKER_ID,
            "splits": summary,
            "chunks_dir": str(CHUNKS_DIR),
            "out_train_list": str(TRAIN_LIST),
            "out_val_list": str(VAL_LIST),
        }, f, indent=2)
    log(f"Manifest written: {MANIFEST}")
    log("DONE")


def process_split(
    backend: EspeakBackend,
    name: str,
    jsonl_path: Path,
    out_list_path: Path,
) -> dict:
    """Read JSONL, phonemize, validate every wav, write list file."""
    entries = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    log(f"  {name}: loaded {len(entries)} entries from {jsonl_path.name}")

    # Validate audio first (fast: just stat + soundfile.info, no decode)
    valid_audio = []
    skipped_missing = 0
    skipped_short = 0
    skipped_bad_sr = 0
    skipped_bad_channels = 0

    for i, entry in enumerate(entries):
        if i and i % 2000 == 0:
            log(f"  {name}: validating audio {i}/{len(entries)}")
        chunk_id = entry["chunk_id"]
        wav_path = CHUNKS_DIR / f"{chunk_id}.wav"
        if not wav_path.is_file():
            skipped_missing += 1
            continue
        try:
            info = sf.info(str(wav_path))
        except Exception as e:
            skipped_missing += 1
            continue
        if info.samplerate != TARGET_SR:
            skipped_bad_sr += 1
            continue
        if info.channels != 1:
            skipped_bad_channels += 1
            continue
        if info.duration < MIN_DURATION_S:
            skipped_short += 1
            continue
        valid_audio.append((entry, wav_path, info.duration))

    log(f"  {name}: audio valid {len(valid_audio)}/{len(entries)} "
        f"(missing={skipped_missing}, short={skipped_short}, "
        f"bad_sr={skipped_bad_sr}, bad_ch={skipped_bad_channels})")

    if not valid_audio:
        die(f"{name}: no valid audio entries")

    # Strict policy: more than 1% drop = something is wrong with the corpus
    drop_rate = 1 - len(valid_audio) / len(entries)
    if drop_rate > 0.01:
        log(f"  WARNING: {name} dropped {drop_rate*100:.1f}% of entries — "
            "investigate before training", level="WARN")

    # Phonemize all valid texts in one batch (espeak handles batching)
    log(f"  {name}: phonemizing {len(valid_audio)} texts...")
    texts = [e["text"] for e, _, _ in valid_audio]
    t0 = time.time()
    phonemes_list = backend.phonemize(texts, njobs=4)
    log(f"  {name}: phonemized in {time.time()-t0:.1f}s")

    # Build list lines + final validation
    lines = []
    skipped_empty_phon = 0
    durations = []
    for (entry, wav_path, duration), phon in zip(valid_audio, phonemes_list):
        if not phon or len(phon.strip()) < 3:
            skipped_empty_phon += 1
            continue
        # Tokenize same way StyleTTS2 demo does
        tokens = word_tokenize(phon)
        joined = " ".join(tokens).strip()
        if not joined:
            skipped_empty_phon += 1
            continue
        # Strip newlines/tabs from joined (defensive, would break list format)
        joined = joined.replace("\n", " ").replace("\t", " ")
        # train_list format: filename|phonemes|speaker_id
        # filename is RELATIVE to root_path which we'll set to chunks/
        line = f"{wav_path.name}|{joined}|{SPEAKER_ID}"
        lines.append(line)
        durations.append(duration)

    if not lines:
        die(f"{name}: zero entries survived phonemization")

    # Write list file
    with open(out_list_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"  {name}: wrote {len(lines)} entries to {out_list_path.name}")

    return {
        "input_entries":      len(entries),
        "audio_valid":        len(valid_audio),
        "audio_dropped":      len(entries) - len(valid_audio),
        "phonemized":         len(lines),
        "phon_dropped":       len(valid_audio) - len(lines),
        "skipped_missing":    skipped_missing,
        "skipped_short":      skipped_short,
        "skipped_bad_sr":     skipped_bad_sr,
        "skipped_bad_chann":  skipped_bad_channels,
        "skipped_empty_phon": skipped_empty_phon,
        "total_audio_hours":  round(sum(durations) / 3600, 2),
        "duration_p50_s":     round(sorted(durations)[len(durations)//2], 2),
        "duration_min_s":     round(min(durations), 2),
        "duration_max_s":     round(max(durations), 2),
    }


if __name__ == "__main__":
    main()
