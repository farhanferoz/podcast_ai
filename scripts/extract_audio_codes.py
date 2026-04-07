"""Extract audio codes from training chunks using Qwen3-TTS tokenizer.

Processes ONE file at a time to avoid OOM. Checkpoints after every file
so progress survives crashes.

Usage:
    uv run python scripts/extract_audio_codes.py

Resumes automatically from last checkpoint.
"""

import gc
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
INPUT_JSONL = REPO_ROOT / "data/dan_carlin_training/train_raw.jsonl"
OUTPUT_JSONL = REPO_ROOT / "data/dan_carlin_training/train_with_codes_v4.jsonl"
CHECKPOINT_FILE = REPO_ROOT / "data/dan_carlin_training/_codes_checkpoint.txt"

DEVICE = "xpu:0"
TOKENIZER_MODEL = "Qwen/Qwen3-TTS-Tokenizer-12Hz"


def main():
    # Load input
    with open(INPUT_JSONL) as f:
        lines = [json.loads(line) for line in f]
    total = len(lines)
    print(f"Total items: {total}")

    # Resume from checkpoint
    done = 0
    if CHECKPOINT_FILE.exists():
        done = int(CHECKPOINT_FILE.read_text().strip())
        print(f"Resuming from checkpoint: {done}/{total} already done")

    if done >= total:
        print("All done already!")
        return

    # Load tokenizer (once)
    import torch
    from qwen_tts import Qwen3TTSTokenizer

    print(f"Loading tokenizer on {DEVICE}...")
    tokenizer = Qwen3TTSTokenizer.from_pretrained(
        TOKENIZER_MODEL, device_map=DEVICE
    )
    print("Tokenizer loaded.")

    # Open output in append mode
    with open(OUTPUT_JSONL, "a") as out_f:
        for i in range(done, total):
            line = lines[i]
            audio_path = line["audio"]

            # Resolve relative path (JSONL has "podcast_ai/data/..." relative to ~/dev/)
            abs_path = audio_path
            if not Path(audio_path).is_absolute():
                abs_path = str(Path("/home/ff235/dev") / audio_path)

            # Encode single file
            enc = tokenizer.encode([abs_path])
            codes = enc.audio_codes[0].cpu().tolist()

            line["audio_codes"] = codes
            out_f.write(json.dumps(line, ensure_ascii=False) + "\n")
            out_f.flush()

            # Update checkpoint
            CHECKPOINT_FILE.write_text(str(i + 1))

            if (i + 1) % 50 == 0 or i == done:
                print(f"  [{i+1}/{total}] encoded {audio_path}")
                # Periodic cleanup
                if hasattr(torch, "xpu"):
                    torch.xpu.empty_cache()
                gc.collect()

    print(f"\nDone! Wrote {total} entries to {OUTPUT_JSONL}")
    # Clean up checkpoint
    CHECKPOINT_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
