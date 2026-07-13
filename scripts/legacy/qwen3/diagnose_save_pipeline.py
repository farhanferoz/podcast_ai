"""Diagnostic: is the save pipeline or training the problem?

Saves the BASE model (zero fine-tuning) with Dan Carlin's speaker embedding
at slot 3000, then generates audio via generate_custom_voice.

- If garbage → save pipeline / normalization is broken
- If sounds like zero-shot clone → save pipeline works, training is the problem

Also tests with and without normalization to isolate that variable.

Run: cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/diagnose_save_pipeline.py
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
REF_AUDIO = REPO_ROOT / "data/dan_carlin_ref/clip_56_200s_15s.wav"
OUTPUT_DIR = REPO_ROOT / "output/diagnose_save_pipeline"
SHORT_TEXT = (
    "Now imagine you're standing on the banks of the Thames in 43 AD. "
    "You've marched from the coast, and this is where we build."
)


def save_base_model_as_custom_voice(normalize: bool, output_dir: Path) -> None:
    """Save base model with Dan Carlin speaker embedding at slot 3000."""
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    from safetensors.torch import save_file

    # Load base model
    print("Loading base model...")
    local_model_path = snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-Base")

    qwen3tts = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device_map="xpu:0",
        dtype=torch.bfloat16,
    )

    # Extract speaker embedding from reference audio using the model's own method
    print("Extracting speaker embedding from ref audio...")
    import soundfile as sf

    ref_data, ref_sr = sf.read(str(REF_AUDIO))
    ref_data = ref_data.astype("float32")
    assert ref_sr == 24000, f"Expected 24kHz, got {ref_sr}"
    speaker_embedding = qwen3tts.model.extract_speaker_embedding(ref_data, ref_sr)
    spk_emb = speaker_embedding.detach().cpu()

    print(f"Speaker embedding norm (raw): {spk_emb.float().norm():.2f}")

    # Get state dict (on CPU)
    state_dict = {k: v.cpu() for k, v in qwen3tts.model.state_dict().items()}

    # Drop speaker encoder
    keys_to_drop = [k for k in state_dict if k.startswith("speaker_encoder")]
    for k in keys_to_drop:
        del state_dict[k]

    # Find codec embedding
    codec_key = None
    for k in state_dict:
        if k.endswith("codec_embedding.weight"):
            codec_key = k
            break

    weight = state_dict[codec_key]
    avg_norm = weight[:3000].float().norm(dim=1).mean()
    print(f"Codec embedding avg norm (first 3000): {avg_norm:.2f}")

    if normalize:
        spk_norm = spk_emb.float().norm()
        scaled = spk_emb * (avg_norm / spk_norm)
        print(f"Normalizing: {spk_norm:.2f} -> {avg_norm:.2f}")
        state_dict[codec_key][3000] = scaled.to(weight.dtype)
    else:
        print("NO normalization — saving raw speaker embedding")
        state_dict[codec_key][3000] = spk_emb.to(weight.dtype)

    # Copy base model files
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(local_model_path, str(output_dir), dirs_exist_ok=True)

    # Update config
    config_file = output_dir / "config.json"
    with open(config_file) as f:
        config_dict = json.load(f)
    config_dict["tts_model_type"] = "custom_voice"
    talker_config = config_dict.get("talker_config", {})
    talker_config["spk_id"] = {"dan_carlin": 3000}
    talker_config["spk_is_dialect"] = {"dan_carlin": False}
    config_dict["talker_config"] = talker_config
    with open(config_file, "w") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)

    # Save weights
    save_file(state_dict, str(output_dir / "model.safetensors"))
    print(f"Saved to {output_dir}")

    # Free GPU
    del qwen3tts
    import torch as _torch
    _torch.xpu.empty_cache()


def generate_from_checkpoint(checkpoint_dir: Path, output_wav: Path) -> float:
    """Generate audio from a custom_voice checkpoint. Returns duration."""
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    print(f"\nLoading checkpoint: {checkpoint_dir.name}")
    model = Qwen3TTSModel.from_pretrained(
        str(checkpoint_dir),
        device_map="xpu:0",
        dtype=torch.bfloat16,
    )

    max_tokens = int(len(SHORT_TEXT) * 2.0)
    print(f"Generating ({len(SHORT_TEXT)} chars, max_new_tokens={max_tokens})...")
    start = time.time()
    wavs, sr = model.generate_custom_voice(
        text=SHORT_TEXT,
        language="English",
        speaker="dan_carlin",
        max_new_tokens=max_tokens,
    )
    elapsed = time.time() - start
    audio = wavs[0]
    sf.write(str(output_wav), audio, sr)
    duration = len(audio) / sr
    print(f"Generated {duration:.1f}s in {elapsed:.1f}s ({len(SHORT_TEXT)/elapsed:.1f} cps)")

    del model
    torch.xpu.empty_cache()
    return duration


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Test 1: Base model + normalized speaker embedding
    print("=" * 60)
    print("TEST 1: Base model + NORMALIZED speaker embedding")
    print("=" * 60)
    ckpt_norm = OUTPUT_DIR / "base_normalized"
    wav_norm = OUTPUT_DIR / "test_base_normalized.wav"
    if not wav_norm.exists():
        save_base_model_as_custom_voice(normalize=True, output_dir=ckpt_norm)
        generate_from_checkpoint(ckpt_norm, wav_norm)
    else:
        print(f"SKIP (cached): {wav_norm}")

    # Test 2: Base model + raw speaker embedding (no normalization)
    print("\n" + "=" * 60)
    print("TEST 2: Base model + RAW speaker embedding (no normalization)")
    print("=" * 60)
    ckpt_raw = OUTPUT_DIR / "base_raw"
    wav_raw = OUTPUT_DIR / "test_base_raw.wav"
    if not wav_raw.exists():
        save_base_model_as_custom_voice(normalize=False, output_dir=ckpt_raw)
        generate_from_checkpoint(ckpt_raw, wav_raw)
    else:
        print(f"SKIP (cached): {wav_raw}")

    print("\n" + "=" * 60)
    print("RESULTS — listen to these files:")
    print(f"  Normalized: {wav_norm}")
    print(f"  Raw:        {wav_raw}")
    print(f"  Zero-shot:  {REPO_ROOT / 'output/dan_carlin_clone/zeroshot_correct_ref.wav'}")
    print("=" * 60)
    print("If BOTH are garbage → save pipeline is broken")
    print("If normalized=garbage, raw=OK → normalization is the problem")
    print("If raw=garbage, normalized=OK → raw embedding overwhelms attention")
    print("If BOTH sound OK → training is the problem, not the save pipeline")


if __name__ == "__main__":
    main()
