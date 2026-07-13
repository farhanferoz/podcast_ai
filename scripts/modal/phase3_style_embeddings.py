"""Phase 3.3 — Extract emotion2vec embeddings + acoustic features for style clustering.

Extracts utterance-level embeddings from emotion2vec_base (768-dim) and
interpretable acoustic features (F0, energy, rate, pauses) for all corpus
chunks on the Modal volume. Results saved as numpy arrays + metadata JSON.

Usage:
  modal run scripts/modal/phase3_style_embeddings.py
  # Then download:
  modal volume get fish-speech-data /output/style_embeddings/ output/style_embeddings/ --force
"""

from __future__ import annotations

import modal

VOL_NAME = "fish-speech-data"
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
CORPUS_DIR = "/vol/data/carlin_corpus"
OUTPUT_DIR = "/vol/output/style_embeddings"

embed_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "funasr>=1.2.0",
        "modelscope>=1.20.0",
        "soundfile>=0.12",
        "librosa>=0.10",
        "numpy>=1.26",
    )
)

app = modal.App("phase3-style-embeddings")


@app.function(
    image=embed_image,
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=14400,  # 4 hours
    memory=32768,
)
def extract_embeddings():
    """Extract emotion2vec embeddings for all corpus chunks.

    Acoustic features (F0, energy, etc.) extracted separately — pyin is too
    slow on Modal (~1s/chunk CPU). emotion2vec on GPU is fast (~0.1s/chunk).
    """
    import torch
    import numpy as np
    import soundfile as sf
    import json
    import os
    import glob
    import time

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Discover all chunks ---
    chunk_dir = os.path.join(CORPUS_DIR, "chunks")
    wav_files = sorted(glob.glob(os.path.join(chunk_dir, "*.wav")))
    print(f"Found {len(wav_files)} wav files in {chunk_dir}")

    if not wav_files:
        raise RuntimeError(f"No wav files found in {chunk_dir}")

    # --- Load JSONL metadata for text ---
    text_map = {}
    jsonl_files = sorted(glob.glob(os.path.join(CORPUS_DIR, "*.jsonl")))
    for jf in jsonl_files:
        with open(jf) as f:
            for line in f:
                rec = json.loads(line)
                cid = rec.get("chunk_id", "")
                text_map[cid] = rec.get("text", "")
    print(f"Loaded text for {len(text_map)} chunks from {len(jsonl_files)} JSONL files")

    # --- Check for existing progress (resume support) ---
    progress_path = os.path.join(OUTPUT_DIR, "_progress.json")
    start_idx = 0
    embeddings = []
    chunk_ids = []

    if os.path.exists(progress_path):
        with open(progress_path) as f:
            progress = json.load(f)
        start_idx = progress.get("next_idx", 0)
        # Load existing partial results
        partial_emb_path = os.path.join(OUTPUT_DIR, "emotion2vec_embeddings_partial.npy")
        partial_ids_path = os.path.join(OUTPUT_DIR, "chunk_ids_partial.json")
        if os.path.exists(partial_emb_path) and os.path.exists(partial_ids_path):
            embeddings = list(np.load(partial_emb_path))
            with open(partial_ids_path) as f:
                chunk_ids = json.load(f)
            print(f"Resuming from index {start_idx} ({len(embeddings)} chunks already done)")

    # --- Load emotion2vec ---
    print("Loading emotion2vec_base...")
    from funasr import AutoModel
    emo_model = AutoModel(model="iic/emotion2vec_base", device="cuda:0")
    print("emotion2vec loaded.")

    # --- Process chunks ---
    failed = 0
    t0 = time.time()

    for i in range(start_idx, len(wav_files)):
        wav_path = wav_files[i]

        if (i - start_idx) % 500 == 0 and i > start_idx:
            elapsed = time.time() - t0
            rate = (i - start_idx) / elapsed
            eta = (len(wav_files) - i) / rate if rate > 0 else 0
            print(f"  Processing {i}/{len(wav_files)}... ({rate:.1f} chunks/s, ETA {eta/60:.0f} min)")

        try:
            audio, sr = sf.read(wav_path, dtype="float32")
            if len(audio) < int(sr * 0.5):
                failed += 1
                continue

            chunk_id = os.path.splitext(os.path.basename(wav_path))[0]

            # --- emotion2vec embedding (GPU, fast) ---
            result = emo_model.generate(
                wav_path,
                granularity="utterance",
                extract_embedding=True,
            )
            emb = result[0]["feats"]
            if isinstance(emb, torch.Tensor):
                emb = emb.cpu().numpy()
            emb = np.array(emb).flatten()

            embeddings.append(emb)
            chunk_ids.append(chunk_id)

        except Exception as e:
            failed += 1
            if failed <= 10:
                print(f"  FAILED {wav_path}: {e}")
            continue

        # --- Save checkpoint every 2000 chunks ---
        if (i + 1) % 2000 == 0:
            _save_partial(OUTPUT_DIR, embeddings, chunk_ids, i + 1, vol)

    print(f"\nProcessed {len(embeddings)}/{len(wav_files)} chunks ({failed} failed)")
    elapsed = time.time() - t0
    print(f"Total time: {elapsed/60:.1f} min ({len(embeddings)/(elapsed+1e-6):.1f} chunks/s)")

    # --- Save final results ---
    embeddings_np = np.array(embeddings, dtype=np.float32)
    np.save(os.path.join(OUTPUT_DIR, "emotion2vec_embeddings.npy"), embeddings_np)

    # Save chunk IDs + text as metadata
    metadata = []
    for cid in chunk_ids:
        metadata.append({
            "chunk_id": cid,
            "text": text_map.get(cid, ""),
        })
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f)

    # Clean up partial files
    for partial in ["emotion2vec_embeddings_partial.npy", "chunk_ids_partial.json", "_progress.json"]:
        p = os.path.join(OUTPUT_DIR, partial)
        if os.path.exists(p):
            os.remove(p)

    print(f"Saved embeddings: {embeddings_np.shape} → {OUTPUT_DIR}/emotion2vec_embeddings.npy")
    print(f"Saved metadata: {len(metadata)} entries → {OUTPUT_DIR}/metadata.json")

    vol.commit()
    return {"n_chunks": len(embeddings), "embedding_dim": embeddings_np.shape[1]}


def _save_partial(output_dir, embeddings, chunk_ids, next_idx, volume):
    """Save checkpoint for resume."""
    import numpy as np
    import json
    import os

    np.save(os.path.join(output_dir, "emotion2vec_embeddings_partial.npy"),
            np.array(embeddings, dtype=np.float32))
    with open(os.path.join(output_dir, "chunk_ids_partial.json"), "w") as f:
        json.dump(chunk_ids, f)
    with open(os.path.join(output_dir, "_progress.json"), "w") as f:
        json.dump({"next_idx": next_idx, "n_done": len(embeddings)}, f)
    volume.commit()
    print(f"    Checkpoint saved: {len(embeddings)} chunks done, next_idx={next_idx}")


@app.local_entrypoint()
def main():
    print("Extracting emotion2vec embeddings + acoustic features...")
    result = extract_embeddings.remote()
    print(f"Done: {result}")
