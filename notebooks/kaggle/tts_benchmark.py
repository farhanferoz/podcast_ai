"""Podcast AI TTS Benchmark — Kaggle T4 GPU

Tests zero-shot TTS quality for podcast narration using qwen-tts package.
Models: Qwen3-TTS-12Hz-1.7B-CustomVoice, Qwen3-TTS-12Hz-1.7B-Base (voice clone)

Fail-fast: P100 guard (via audio_commons), single sentence before full passage.
State checkpointing for resume on retry.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

# === Install audio_commons + qwen-tts first ===
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "qwen-tts", "soundfile", "psutil",
])

# === P100 Guard (from audio_commons pattern) ===
import torch
from pathlib import Path

WORK = Path("/kaggle/working")
STATE_FILE = WORK / "state.json"
AUDIO_DIR = WORK / "audio"
AUDIO_DIR.mkdir(exist_ok=True)

# Inline P100 guard (audio_commons not pip-installable on Kaggle, so inline the logic)
if not torch.cuda.is_available():
    print("*** ABORT: No GPU available ***")
    STATE_FILE.write_text(json.dumps({"status": "aborted", "reason": "No GPU"}))
    sys.exit(1)

gpu_name = torch.cuda.get_device_properties(0).name
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
cap = torch.cuda.get_device_capability(0)
sm = f"{cap[0]}.{cap[1]}"
print(f"GPU: {gpu_name}, VRAM: {vram_gb:.1f}GB, SM: {sm}")

if cap[0] < 7:
    STATE_FILE.write_text(json.dumps({
        "status": "aborted",
        "reason": f"GPU {gpu_name} incompatible (capability {sm})",
    }))
    print(f"*** ABORT: {gpu_name} SM {sm} < 7.0 ***")
    sys.exit(1)

# flash-attn only on SM >= 8.0 (Ampere+). T4 is 7.5 — use eager attention.
use_flash_attn = cap[0] >= 8
attn_impl = "flash_attention_2" if use_flash_attn else "eager"
print(f"Attention: {attn_impl} (flash_attn={'supported' if use_flash_attn else 'NOT supported on SM ' + sm})")

SCRIPT_START = time.time()
MAX_RUNTIME_S = 50 * 60


def save_state(state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {
        "status": "running",
        "tests_completed": [],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "sm": sm,
        "flash_attn": use_flash_attn,
    }


def check_watchdog(test_name: str) -> bool:
    elapsed = time.time() - SCRIPT_START
    remaining = MAX_RUNTIME_S - elapsed
    if remaining < 5 * 60:
        print(f"*** AUTO-ABORT: <5 min remaining, skipping {test_name} ***")
        return False
    print(f"Watchdog: {remaining/60:.0f} min remaining")
    return True


state = load_state()
save_state(state)

# === Test Passages ===
SINGLE_SENTENCE = "Testing, one two three. This is a voice synthesis test."

BENCHMARK_PASSAGE = (
    "Now imagine you're a Roman legionary, standing on the banks of the Thames "
    "in 43 AD. You've marched from the coast, you've fought your way through "
    "hostile territory, and now you're looking at this river crossing and "
    "thinking — this is it. This is where we build. And you have absolutely "
    "no idea what this place will become. "
    "But here's the thing that I find so fascinating — and again, I'm not a "
    "historian, I'm just a fan of history — the Romans didn't pick this spot "
    "by accident. The historian Cassius Dio writes, and I'm paraphrasing here, "
    "that the river was tidal, and there was a point where it narrowed enough "
    "to bridge. That bridge would become London Bridge. That decision, made by "
    "a military engineer two thousand years ago, would determine the fate of "
    "one of the greatest cities in human history. "
    "What would YOU have done? If you were that engineer, standing in the mud, "
    "with hostile Britons on the other side, would you have seen it?"
)


def generate_audio(model, text: str, output_path: Path, test_label: str) -> dict:
    """Generate audio using Qwen3-TTS and return metrics."""
    import soundfile as sf

    start = time.time()
    torch.cuda.reset_peak_memory_stats()

    # Use CustomVoice model with a built-in speaker for zero-shot
    # (no reference audio needed for initial test)
    wavs, sr = model.generate_custom_voice(
        text=text,
        language="English",
        speaker="aiden",  # Male English narrator voice
    )

    elapsed = time.time() - start
    audio = wavs[0]
    sf.write(str(output_path), audio, sr)

    duration = len(audio) / sr
    cps = len(text) / elapsed if elapsed > 0 else 0
    peak_mem = torch.cuda.max_memory_allocated() / 1e9

    print(f"  [{test_label}] Audio: {duration:.1f}s, Gen: {elapsed:.1f}s, "
          f"Speed: {cps:.0f} cps, VRAM: {peak_mem:.1f}GB")
    print(f"  Saved: {output_path}")

    return {
        "audio_path": str(output_path),
        "audio_duration_s": round(duration, 2),
        "generation_time_s": round(elapsed, 2),
        "chars_per_sec": round(cps, 1),
        "text_length": len(text),
        "peak_vram_gb": round(peak_mem, 2),
        "sample_rate": sr,
    }


# === Run Tests ===
print(f"\n{'='*60}")
print("Podcast AI TTS Benchmark")
print(f"GPU: {gpu_name}, VRAM: {vram_gb:.1f}GB")
print(f"{'='*60}")

# Test 1: Qwen3-TTS CustomVoice (built-in voices, no ref audio needed)
test_name = "qwen3_custom_voice_load"
if test_name not in state["tests_completed"]:
    if check_watchdog(test_name):
        print(f"\nLoading Qwen3-TTS-12Hz-1.7B-CustomVoice...")
        start = time.time()
        try:
            from qwen_tts import Qwen3TTSModel

            custom_model = Qwen3TTSModel.from_pretrained(
                "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                device_map="cuda:0",
                dtype=torch.bfloat16,
            )
            load_time = time.time() - start
            mem_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"Loaded in {load_time:.1f}s, VRAM: {mem_gb:.1f}GB")

            speakers = custom_model.get_supported_speakers()
            print(f"Available speakers: {speakers}")

            state["qwen3_custom_load_time_s"] = round(load_time, 1)
            state["qwen3_custom_vram_gb"] = round(mem_gb, 1)
            state["qwen3_custom_speakers"] = speakers
            state["tests_completed"].append(test_name)
            save_state(state)
        except Exception as e:
            print(f"FAILED to load CustomVoice: {e}")
            state[test_name] = {"error": str(e)}
            save_state(state)
            custom_model = None
else:
    from qwen_tts import Qwen3TTSModel
    custom_model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )

# Test 2: Single sentence (fail-fast)
if custom_model:
    test_name = "qwen3_custom_single"
    if test_name not in state["tests_completed"]:
        if check_watchdog(test_name):
            print(f"\n{'='*60}\nTest: {test_name}")
            try:
                result = generate_audio(
                    custom_model, SINGLE_SENTENCE,
                    AUDIO_DIR / "qwen3_custom_single.wav", test_name,
                )
                state[test_name] = result
                state["tests_completed"].append(test_name)
                save_state(state)
            except Exception as e:
                print(f"FAILED: {e}")
                import traceback; traceback.print_exc()
                state[test_name] = {"error": str(e)}
                save_state(state)

    # Test 3: Full benchmark passage
    test_name = "qwen3_custom_benchmark"
    if test_name not in state["tests_completed"]:
        if check_watchdog(test_name):
            print(f"\n{'='*60}\nTest: {test_name}")
            try:
                result = generate_audio(
                    custom_model, BENCHMARK_PASSAGE,
                    AUDIO_DIR / "qwen3_custom_benchmark.wav", test_name,
                )
                state[test_name] = result
                state["tests_completed"].append(test_name)
                save_state(state)
            except Exception as e:
                print(f"FAILED: {e}")
                import traceback; traceback.print_exc()
                state[test_name] = {"error": str(e)}
                save_state(state)

    # Free memory
    del custom_model
    torch.cuda.empty_cache()

# Test 4: Qwen3-TTS Base model (voice clone capable) — no ref audio, x_vector_only
test_name = "qwen3_base_load"
if test_name not in state["tests_completed"]:
    if check_watchdog(test_name):
        print(f"\nLoading Qwen3-TTS-12Hz-1.7B-Base...")
        start = time.time()
        try:
            from qwen_tts import Qwen3TTSModel

            base_model = Qwen3TTSModel.from_pretrained(
                "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                device_map="cuda:0",
                dtype=torch.bfloat16,
            )
            load_time = time.time() - start
            mem_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"Loaded in {load_time:.1f}s, VRAM: {mem_gb:.1f}GB")

            state["qwen3_base_load_time_s"] = round(load_time, 1)
            state["qwen3_base_vram_gb"] = round(mem_gb, 1)
            state["tests_completed"].append(test_name)
            save_state(state)
        except Exception as e:
            print(f"FAILED to load Base: {e}")
            state[test_name] = {"error": str(e)}
            save_state(state)
            base_model = None
else:
    from qwen_tts import Qwen3TTSModel
    base_model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )

# Test 5: Base model benchmark (no ref audio)
if base_model:
    test_name = "qwen3_base_benchmark"
    if test_name not in state["tests_completed"]:
        if check_watchdog(test_name):
            print(f"\n{'='*60}\nTest: {test_name}")
            try:
                import soundfile as sf

                start = time.time()
                torch.cuda.reset_peak_memory_stats()

                # Use a public reference audio for voice clone test
                ref_url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone.wav"
                ref_text = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."
                wavs, sr = base_model.generate_voice_clone(
                    text=BENCHMARK_PASSAGE,
                    language="English",
                    ref_audio=ref_url,
                    ref_text=ref_text,
                )

                elapsed = time.time() - start
                audio = wavs[0]
                output_path = AUDIO_DIR / "qwen3_base_benchmark.wav"
                sf.write(str(output_path), audio, sr)

                duration = len(audio) / sr
                cps = len(BENCHMARK_PASSAGE) / elapsed if elapsed > 0 else 0
                peak_mem = torch.cuda.max_memory_allocated() / 1e9

                print(f"  Audio: {duration:.1f}s, Gen: {elapsed:.1f}s, "
                      f"Speed: {cps:.0f} cps, VRAM: {peak_mem:.1f}GB")

                state[test_name] = {
                    "audio_path": str(output_path),
                    "audio_duration_s": round(duration, 2),
                    "generation_time_s": round(elapsed, 2),
                    "chars_per_sec": round(cps, 1),
                    "peak_vram_gb": round(peak_mem, 2),
                    "sample_rate": sr,
                }
                state["tests_completed"].append(test_name)
                save_state(state)
            except Exception as e:
                print(f"FAILED: {e}")
                import traceback; traceback.print_exc()
                state[test_name] = {"error": str(e)}
                save_state(state)

# === Final Report ===
state["status"] = "completed"
total_time = time.time() - SCRIPT_START
state["total_time_s"] = round(total_time, 1)
save_state(state)

print(f"\n{'='*60}")
print("RESULTS")
print(f"{'='*60}")
print(json.dumps(state, indent=2))
print(f"\nTotal time: {total_time:.0f}s")
