import os
import sys
from pathlib import Path
import torch
import soundfile as sf
import gc

# Setup vendor path
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "vendor" / "Qwen3-TTS"))

from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

def test_transition():
    # Load model from Best Epoch 6
    checkpoint_path = REPO_ROOT / "output/dan_carlin_sft_icl/checkpoint-epoch-6"
    print(f"Loading merged model from: {checkpoint_path}")
    
    # Initialize the model wrapper
    # FORCING CPU to bypass iGPU RAM shared-memory locks
    model_wrapper = Qwen3TTSModel.from_pretrained(
        str(checkpoint_path),
        torch_dtype=torch.bfloat16,
        device_map="cpu" 
    )
    # Ensure it identifies as custom_voice
    model_wrapper.model.tts_model_type = "custom_voice"
    
    # EXACT 15-second Reference (Matching training)
    ref_audio = str(REPO_ROOT / "data/dan_carlin_ref/clip_56_200s_15s.wav")
    ref_text = (
        "it's something that's been very popular because even though he was very "
        "unpopular during his own time outside of Macedonia or Macadonia, "
        "we in the west have come to call it Macedonia,"
    )
    
    # Target Text (Dramatic style shift)
    target_text = (
        "BUT THEN... everything changed. The shadows lengthened across the Roman forum. "
        "The silence was broken- and I mean COMPLETELY shattered- by the sound of boots on pavement. "
        "The end was not coming. THE END... WAS... HERE."
    )
    
    output_path = REPO_ROOT / "output/dan_carlin_transition_test.wav"
    print(f"Generating transition test (15s context) on CPU to: {output_path}")
    
    # Force evaluation mode
    model_wrapper.model.eval()
    
    # Generate
    with torch.no_grad():
        wavs, sr = model_wrapper.generate_voice_clone(
            text=target_text,
            language="English",
            ref_audio=ref_audio,
            ref_text=ref_text,
            x_vector_only_mode=False
        )
    
    sf.write(str(output_path), wavs[0], sr)
    print("Transition test complete!")
    
    # Clean up
    del model_wrapper
    gc.collect()

if __name__ == "__main__":
    test_transition()
