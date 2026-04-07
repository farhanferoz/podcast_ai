import os
import sys
from pathlib import Path
import torch
import soundfile as sf

# Setup vendor path
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "vendor" / "Qwen3-TTS"))

from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

def demo():
    # Load model from Best Epoch 6
    checkpoint_path = REPO_ROOT / "output/dan_carlin_sft_icl/checkpoint-epoch-6"
    print(f"Loading merged model from: {checkpoint_path}")
    
    # Initialize the model wrapper using the checkpoint directory directly
    # Since model.safetensors (3.8GB) is the full weights
    model_wrapper = Qwen3TTSModel.from_pretrained(
        str(checkpoint_path),
        torch_dtype=torch.bfloat16,
        device_map="xpu" # Use XPU for Intel iGPU
    )
    
    # Ensure it identifies as custom_voice
    model_wrapper.model.tts_model_type = "custom_voice"
    
    text = (
        "Welcome to Hardcore History. Today we are looking at the fall of Rome. "
        "Not the grand, sweeping narrative you might expect, but the small, human moments. "
        "The fear in the eyes of a soldier. The silence of a deserted street. "
        "This is- and I want you to really think about this- this is where history actually happens."
    )
    
    output_path = REPO_ROOT / "output/dan_carlin_pilot_v3.wav"
    print(f"Generating audio to: {output_path}")
    
    # generate_custom_voice is optimized for slow, dramatic speech
    wavs, sr = model_wrapper.generate_custom_voice(
        text=text,
        speaker="dan_carlin",
        language="English",
        max_new_tokens=int(len(text) * 3.0) 
    )
    
    sf.write(str(output_path), wavs[0], sr)
    print("Generation complete!")

if __name__ == "__main__":
    demo()
