"""Phase 4B evaluation — sweep the Carlin-finetuned StyleTTS2 checkpoint.

Loads the downloaded checkpoint from `output/phase4b/run2/` and generates the
same 16-combo sweep as Phase 4A on the 3 Bronze Age passages, this time using
the model FINETUNED on Carlin (vs the zero-shot LibriTTS baseline).

Gate G4B: do low vs high embedding_scale + beta produce audibly distinct
deliveries that ALSO sound like Carlin (not generic audiobook narrator)?

Run:
    uv run python scripts/local/phase4b_eval.py
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
import yaml
import librosa
import soundfile as sf

# Path to StyleTTS2 repo (cloned during Phase 4A on Kaggle, downloaded with output)
STYLETTS2_DIR = Path("/home/ff235/dev/podcast_ai/output/phase4a/StyleTTS2")
CKPT_DIR      = Path("/home/ff235/dev/podcast_ai/output/phase4b")
REF_AUDIO     = Path("/home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav")
OUT_DIR       = Path("/home/ff235/dev/podcast_ai/output/phase4b/eval")

# Sweep parameters (same as Phase 4A for direct comparison)
EMBEDDING_SCALES = [0.5, 1.0, 1.5, 2.0]
BETAS            = [0.3, 0.5, 0.7, 0.9]
ALPHA            = 0.3
DIFFUSION_STEPS  = 5

PASSAGES = {
    "p01_calm": (
        "You know, there's a quality to the Late Bronze Age that I find almost hypnotic to think about. "
        "Around 1250 BCE — roughly three thousand years ago — the eastern Mediterranean wasn't a collection "
        "of isolated tribes scratching in the dirt. It was something far more sophisticated than that. "
        "We're talking about a network of interconnected palace economies, each dependent on the others, "
        "trading copper from Cyprus, tin from distant Anatolia, grain from Egypt, dyed cloth from Canaan. "
        "It was, in many ways, the first truly globalized world. And that detail matters. Because when it "
        "fell apart, it didn't fall apart in a corner. It fell apart everywhere, almost at once."
    ),
    "p02_dramatic": (
        "And then — suddenly — Ugarit burns. "
        "One of the wealthiest port cities in the ancient world. A place where merchants from Egypt, Cyprus, "
        "the Hittite Empire, and the Aegean all jostled each other in the harbor markets. A city that had "
        "been thriving for centuries. And in a single night, or perhaps several nights, it is destroyed so "
        "completely that it will not be inhabited again for three thousand years. "
        "We have the letter. The actual letter. Written on a clay tablet, fired not in a kiln but in the "
        "flames of the city's own destruction. The king of Ugarit writes to the king of Alashiya — Cyprus — "
        "in a tone of barely controlled terror: The enemy ships are already here. They have set fire to my "
        "towns and have done great damage. And then silence. The tablet was never sent. It was found in "
        "the ruins, waiting for us."
    ),
    "p03_transition": (
        "Now here's something that's easy to miss when you read the standard accounts. The Late Bronze Age "
        "collapse didn't happen in a single season. There's evidence — in pollen cores, in grain storage "
        "records from Linear B tablets, in tree rings — that the eastern Mediterranean had been under "
        "climatic stress for decades before the final catastrophe. Droughts. Failed harvests. The kind of "
        "grinding, multi-year food insecurity that doesn't make dramatic headlines but quietly hollows out "
        "the foundations of everything built on top of it. "
        "So when the Sea Peoples arrived — and they did arrive, we have their images carved in stone at "
        "Medinet Habu, warriors in feathered helmets sailing in great fleets — they weren't attacking "
        "a healthy empire. They were hitting a structure that was already cracking from the inside. "
        "The walls were there. The garrisons were still at their posts. The palace scribes were still "
        "writing their tablets. But the thing that held it all together — the trust, the trade, the "
        "surpluses — that was gone. "
        "And once that goes, everything goes."
    ),
}


def log(msg: str = "") -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def die(msg: str) -> None:
    log(f"FATAL: {msg}")
    sys.exit(1)


def find_best_checkpoint() -> Path:
    """Find the latest epoch_*.pth file under the phase4b output dir."""
    candidates = sorted(CKPT_DIR.rglob("epoch_*.pth"))
    if not candidates:
        die(f"No epoch_*.pth checkpoints found under {CKPT_DIR}\n"
            "  → Run training and download first")
    # Last by name = highest epoch
    best = candidates[-1]
    log(f"Using checkpoint: {best}")
    return best


def main() -> None:
    log("=== Phase 4B eval — Carlin-finetuned StyleTTS2 sweep ===")

    if not STYLETTS2_DIR.is_dir():
        die(f"StyleTTS2 repo not found at {STYLETTS2_DIR}\n"
            "  → Make sure Phase 4A outputs are still on disk")
    if not REF_AUDIO.is_file():
        die(f"Reference audio not found: {REF_AUDIO}")

    ckpt_path = find_best_checkpoint()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # PyTorch 2.6 weights_only compat
    _orig = torch.load
    def _patched(*a, **k):
        k.setdefault("weights_only", False)
        return _orig(*a, **k)
    torch.load = _patched

    # Set up StyleTTS2 imports
    sys.path.insert(0, str(STYLETTS2_DIR))
    os.chdir(STYLETTS2_DIR)
    from models import build_model, load_ASR_models, load_F0_models  # type: ignore
    from utils import recursive_munch, length_to_mask                # type: ignore
    from text_utils import TextCleaner                               # type: ignore
    from Modules.diffusion.sampler import (                          # type: ignore
        DiffusionSampler, ADPM2Sampler, KarrasSchedule,
    )
    from Utils.PLBERT.util import load_plbert                        # type: ignore

    # Find a config to use — we need the LibriTTS config since the model architecture is the same
    libritts_config = Path("/home/ff235/dev/podcast_ai/output/phase4a/styletts2_checkpoints/config.yml")
    if not libritts_config.is_file():
        die(f"Need LibriTTS config to load model architecture: {libritts_config}")

    config = yaml.safe_load(open(libritts_config))
    model_params = recursive_munch(config["model_params"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}")

    log("Loading sub-models (ASR/JDC/PLBERT)...")
    text_aligner    = load_ASR_models(config["ASR_path"], config["ASR_config"])
    pitch_extractor = load_F0_models(config["F0_path"])
    plbert          = load_plbert(config["PLBERT_dir"])

    log("Building model skeleton...")
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)
    for k in model:
        model[k].eval()
        model[k].to(device)

    log(f"Loading Carlin-finetuned weights from {ckpt_path}...")
    state = torch.load(str(ckpt_path), map_location="cpu")
    params = state["net"]
    loaded = []
    for k in model:
        if k in params:
            try:
                model[k].load_state_dict(params[k])
                loaded.append(k)
            except Exception:
                from collections import OrderedDict
                sd = OrderedDict(
                    (kk[7:] if kk.startswith("module.") else kk, vv)
                    for kk, vv in params[k].items()
                )
                model[k].load_state_dict(sd, strict=False)
                loaded.append(f"{k}(partial)")
    log(f"Loaded: {loaded}")

    sampler = DiffusionSampler(
        model.diffusion.diffusion,
        sampler=ADPM2Sampler(),
        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
        clamp=False,
    )

    # Text processing pipeline
    textcleaners = TextCleaner()
    from phonemizer.backend import EspeakBackend
    from nltk.tokenize import word_tokenize
    import nltk
    nltk.download("punkt_tab", quiet=True)
    global_phonemizer = EspeakBackend(
        language="en-us", preserve_punctuation=True, with_stress=True
    )

    # Mel preprocessor (matches StyleTTS2 demo)
    to_mel = torchaudio.transforms.MelSpectrogram(
        n_mels=80, n_fft=2048, win_length=1200, hop_length=300,
    )
    MEAN_VAL, STD_VAL = -4.0, 4.0

    def preprocess(wave: np.ndarray) -> torch.Tensor:
        wt = torch.from_numpy(wave).float()
        mel = to_mel(wt)
        return (torch.log(1e-5 + mel).unsqueeze(0) - MEAN_VAL) / STD_VAL

    log("Computing reference style from Dan Carlin clip...")
    wave, _ = librosa.load(str(REF_AUDIO), sr=24000)
    audio, _ = librosa.effects.trim(wave, top_db=30)
    audio = audio[: 24000 * 10]
    mel_tensor = preprocess(audio).to(device)
    with torch.no_grad():
        _ref_s = model.style_encoder(mel_tensor.unsqueeze(1))
        _ref_p = model.predictor_encoder(mel_tensor.unsqueeze(1))
        ref_style = torch.cat([_ref_s, _ref_p], dim=1)
    log(f"  ref_style shape: {tuple(ref_style.shape)}")

    def LFinference(text, s_prev, ref_s, alpha=0.3, beta=0.7, t=0.7,
                    diffusion_steps=5, embedding_scale=1):
        text = text.strip()
        ps = global_phonemizer.phonemize([text])
        ps = word_tokenize(ps[0])
        ps = " ".join(ps).replace("``", '"').replace("''", '"')
        tokens = textcleaners(ps)
        tokens.insert(0, 0)
        tokens = torch.LongTensor(tokens).to(device).unsqueeze(0)

        with torch.no_grad():
            input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
            text_mask = length_to_mask(input_lengths).to(device)
            t_en = model.text_encoder(tokens, input_lengths, text_mask)
            bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
            d_en = model.bert_encoder(bert_dur).transpose(-1, -2)

            s_pred = sampler(
                noise=torch.randn((1, 256)).unsqueeze(1).to(device),
                embedding=bert_dur,
                embedding_scale=embedding_scale,
                features=ref_s,
                num_steps=diffusion_steps,
            ).squeeze(1)

            if s_prev is not None:
                s_pred = t * s_prev + (1 - t) * s_pred

            s   = beta  * s_pred[:, 128:] + (1 - beta)  * ref_s[:, 128:]
            ref = alpha * s_pred[:, :128]  + (1 - alpha) * ref_s[:, :128]
            s_pred = torch.cat([ref, s], dim=-1)

            d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
            x, _ = model.predictor.lstm(d)
            duration = model.predictor.duration_proj(x)
            duration = torch.sigmoid(duration).sum(axis=-1)
            pred_dur = torch.round(duration.squeeze()).clamp(min=1)

            pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
            c_frame = 0
            for i in range(pred_aln_trg.size(0)):
                pred_aln_trg[i, c_frame : c_frame + int(pred_dur[i].data)] = 1
                c_frame += int(pred_dur[i].data)

            en = d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(device)
            if model_params.decoder.type == "hifigan":
                en_new = torch.zeros_like(en)
                en_new[:, :, 0] = en[:, :, 0]
                en_new[:, :, 1:] = en[:, :, :-1]
                en = en_new
            F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
            asr = t_en @ pred_aln_trg.unsqueeze(0).to(device)
            if model_params.decoder.type == "hifigan":
                asr_new = torch.zeros_like(asr)
                asr_new[:, :, 0] = asr[:, :, 0]
                asr_new[:, :, 1:] = asr[:, :, :-1]
                asr = asr_new
            out = model.decoder(asr, F0_pred, N_pred, ref.squeeze().unsqueeze(0))

        return out.squeeze().cpu().numpy()[..., :-100], s_pred

    def generate_passage(text, ref_style, alpha, beta, diffusion_steps, embedding_scale):
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        wavs = []
        s_prev = None
        for sent in sentences:
            wav, s_prev = LFinference(
                sent, s_prev, ref_style,
                alpha=alpha, beta=beta, t=0.7,
                diffusion_steps=diffusion_steps,
                embedding_scale=embedding_scale,
            )
            wavs.append(wav)
        return np.concatenate(wavs)

    n_total = len(PASSAGES) * len(EMBEDDING_SCALES) * len(BETAS)
    log(f"Generating {n_total} audio files into {OUT_DIR}/")
    done = 0
    errors = []
    for passage_name, text in PASSAGES.items():
        log(f"  Passage: {passage_name} ({len(text.split())} words)")
        for es in EMBEDDING_SCALES:
            for beta in BETAS:
                label    = f"es{es}_b{beta}"
                out_name = f"{passage_name}_{label}.wav"
                out_path = OUT_DIR / out_name
                t0 = time.time()
                try:
                    audio = generate_passage(
                        text=text, ref_style=ref_style,
                        alpha=ALPHA, beta=beta,
                        diffusion_steps=DIFFUSION_STEPS,
                        embedding_scale=es,
                    )
                    dur = len(audio) / 24000
                    sf.write(str(out_path), audio, 24000)
                    done += 1
                    log(f"    [{done}/{n_total}] {label}: {dur:.1f}s in {time.time()-t0:.1f}s")
                except Exception as e:
                    errors.append(f"{out_name}: {e}")
                    log(f"    ERROR {out_name}: {e}")

    log(f"=== Done: {done}/{n_total} generated, {len(errors)} errors ===")
    log(f"Output: {OUT_DIR}/")
    log("Key A/B for Gate G4B:")
    log(f"  LOW:  p02_dramatic_es0.5_b0.3.wav")
    log(f"  HIGH: p02_dramatic_es2.0_b0.9.wav")
    log("Compare with Phase 4A baseline at output/phase4a/phase4a_styletts2/")


if __name__ == "__main__":
    main()
