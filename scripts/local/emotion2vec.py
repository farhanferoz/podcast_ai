"""Extract emotion2vec embeddings from local Carlin chunks (CPU)."""

import numpy as np
import json
import os
import glob
import time

CHUNK_DIR = "data/dan_carlin_training/chunks"
OUTPUT_DIR = "output/style_embeddings"

os.makedirs(OUTPUT_DIR, exist_ok=True)

wav_files = sorted(glob.glob(os.path.join(CHUNK_DIR, "*.wav")))
print(f"Found {len(wav_files)} wav files")

# Load text from training JSONL
text_map = {}
jsonl_path = "data/dan_carlin_training/train_icl.jsonl"
if os.path.exists(jsonl_path):
    with open(jsonl_path) as f:
        for line in f:
            rec = json.loads(line)
            # Map chunk filename to text
            audio = rec.get("audio", "")
            basename = os.path.splitext(os.path.basename(audio))[0]
            text_map[basename] = rec.get("text", "")
    print(f"Loaded text for {len(text_map)} chunks")

print("Loading emotion2vec_base (CPU)...")
from funasr import AutoModel
emo_model = AutoModel(model="iic/emotion2vec_base", device="cpu", disable_update=True)
print("Loaded.")

embeddings = []
chunk_ids = []
failed = 0
t0 = time.time()

for i, wav_path in enumerate(wav_files):
    if i % 100 == 0:
        elapsed = time.time() - t0
        rate = i / elapsed if elapsed > 0 and i > 0 else 0
        eta = (len(wav_files) - i) / rate / 60 if rate > 0 else 0
        print(f"  {i}/{len(wav_files)}  ({rate:.1f} chunks/s, ETA {eta:.0f} min)")

    try:
        result = emo_model.generate(
            wav_path,
            granularity="utterance",
            extract_embedding=True,
        )
        emb = result[0]["feats"]
        emb = np.array(emb).flatten()

        chunk_id = os.path.splitext(os.path.basename(wav_path))[0]
        embeddings.append(emb)
        chunk_ids.append(chunk_id)

    except Exception as e:
        failed += 1
        if failed <= 5:
            print(f"  FAILED {wav_path}: {e}")

elapsed = time.time() - t0
print(f"\nDone: {len(embeddings)}/{len(wav_files)} chunks in {elapsed/60:.1f} min ({failed} failed)")

# Save
embeddings_np = np.array(embeddings, dtype=np.float32)
np.save(os.path.join(OUTPUT_DIR, "emotion2vec_embeddings.npy"), embeddings_np)
print(f"Saved: {embeddings_np.shape} → {OUTPUT_DIR}/emotion2vec_embeddings.npy")

metadata = [{"chunk_id": cid, "text": text_map.get(cid, "")} for cid in chunk_ids]
with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"Saved: {len(metadata)} entries → {OUTPUT_DIR}/metadata.json")
