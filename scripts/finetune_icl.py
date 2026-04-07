"""Fine-tune Qwen3-TTS with ICL (In-Context Learning) training.

Context-conditioned fine-tuning: each sample includes a preceding audio chunk
as reference context, so the model learns to generate audio conditioned on
what came before (the VALL-E paradigm applied to Qwen3-TTS).

Based on finetune_dan_carlin.py with these changes:
- ICLDataset replaces TTSDataset — reads ref_text + ref_audio_codes per sample
- Modified collate_fn inserts ICL block (ref_text + ref_codec) between prefix and target
- Forward pass is UNCHANGED — the extended collate_fn produces the same tensor format
- Labels are -100 for prefix + ICL block, actual codec_0 for target only

Layout: [prefix 0-7] [ref_text + target_text + eos / codec_pad] [codec_bos + ref_codec / tts_pad] [target_codec / tts_pad] [codec_eos]

Run: cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/finetune_icl.py \
       --train_jsonl podcast_ai/data/dan_carlin_training/train_icl.jsonl \
       --output_model_path podcast_ai/output/dan_carlin_sft_icl \
       --num_epochs 10 --batch_size 1 --lr 2e-6 --grad_accum 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from typing import List, Tuple, Union

import librosa
import numpy as np
import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig

sys.path.insert(0, str(
    __import__("pathlib").Path(__file__).parent.parent / "vendor" / "Qwen3-TTS"
))
from audio_commons.compute import ComputeTask, auto_select_backend
from audio_commons.fail_fast import CheckpointManager
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

REPO_ROOT = __import__("pathlib").Path(__file__).parent.parent

# Optional monitoring
try:
    from audio_commons.monitoring import HeartbeatProcess, NtfyLogger
    HAS_MONITORING = True
except ImportError:
    HAS_MONITORING = False


# ---------------------------------------------------------------------------
# ICL Dataset
# ---------------------------------------------------------------------------

class ICLDataset(Dataset):
    """TTS dataset with ICL (preceding chunk) context.

    Each sample contains:
    - text / audio_codes: target chunk
    - ref_text / ref_audio_codes: preceding chunk (context for ICL)
    - ref_audio: speaker reference for mel extraction
    """

    def __init__(self, data_list, processor, config):
        self.data_list = data_list
        self.processor = processor
        self.config = config

    def __len__(self):
        return len(self.data_list)

    def _build_assistant_text(self, text: str) -> str:
        return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def _tokenize(self, text: str) -> torch.Tensor:
        """Tokenize text in assistant format, return ids stripped of trailing markers."""
        formatted = self._build_assistant_text(text)
        result = self.processor(text=formatted, return_tensors="pt", padding=True)
        ids = result["input_ids"]
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        return ids[:, :-5]  # Strip trailing <|im_end|>\n<|im_start|>assistant\n

    @torch.inference_mode()
    def _extract_mels(self, audio_path: str) -> torch.Tensor:
        audio, sr = librosa.load(audio_path, sr=None, mono=True)
        assert sr == 24000, f"Expected 24kHz, got {sr}"
        mels = mel_spectrogram(
            torch.from_numpy(audio.astype(np.float32)).unsqueeze(0),
            n_fft=1024, num_mels=128, sampling_rate=24000,
            hop_size=256, win_size=1024, fmin=0, fmax=12000,
        ).transpose(1, 2)
        return mels

    def __getitem__(self, idx):
        item = self.data_list[idx]

        # Target
        text_ids = self._tokenize(item["text"])
        audio_codes = torch.tensor(item["audio_codes"], dtype=torch.long)  # (T, 16)

        # ICL context (preceding chunk)
        ref_text_ids = self._tokenize(item["ref_text"])
        ref_audio_codes = torch.tensor(item["ref_audio_codes"], dtype=torch.long)  # (T_ref, 16)

        # Speaker mel for speaker encoder
        ref_audio_path = item["ref_audio"]
        if ref_audio_path.startswith("podcast_ai/"):
            ref_audio_path = ref_audio_path.replace("podcast_ai/", "", 1)
        
        ref_mel = self._extract_mels(str(REPO_ROOT / ref_audio_path))

        return {
            "text_ids": text_ids,           # (1, T_text) with [im_start, asst, \n, text...]
            "audio_codes": audio_codes,     # (T_codec, 16)
            "ref_text_ids": ref_text_ids,   # (1, T_ref_text) same format
            "ref_audio_codes": ref_audio_codes,  # (T_ref_codec, 16)
            "ref_mel": ref_mel,             # (1, T_mel, 128)
        }

    def collate_fn(self, batch):
        """Build ICL training sequences.

        Layout per sample:
        Pos 0-2:   [im_start, asst, \\n] / [0, 0, 0]                    (chat prefix)
        Pos 3-7:   [tts_pad*4, tts_bos] / [nothink, think_bos, think_eos, speaker, codec_pad]
        Pos 8...:  [ref_text_tokens] / [codec_pad]                       (ICL text part)
        ...:       [target_text_tokens] / [codec_pad]
        ...:       [tts_eos] / [codec_pad]
        ...:       [tts_pad] / [codec_bos]                               (ICL codec part)
        ...:       [tts_pad] / [ref_codec_0]   (+ groups 1-15 in codec_ids)
        ...:       [tts_pad] / [target_codec_0] (+ groups 1-15 in codec_ids)  ← LABELS START
        ...:       [---]     / [codec_eos]                                ← LABEL
        """
        tc = self.config.talker_config  # shorthand

        # Compute max sequence length across batch
        item_lengths = []
        for b in batch:
            ref_text_len = b["ref_text_ids"].shape[1] - 3  # strip chat prefix
            tgt_text_len = b["text_ids"].shape[1] - 3
            ref_codec_len = b["ref_audio_codes"].shape[0]
            tgt_codec_len = b["audio_codes"].shape[0]
            # 8 (prefix) + ref_text + tgt_text + 1 (eos) + 1 (codec_bos) + ref_codec + tgt_codec + 1 (codec_eos)
            total = 8 + ref_text_len + tgt_text_len + 1 + 1 + ref_codec_len + tgt_codec_len + 1
            item_lengths.append(total)

        max_length = max(item_lengths)
        B = len(batch)

        # Allocate tensors
        input_ids = torch.zeros((B, max_length, 2), dtype=torch.long)
        codec_ids = torch.zeros((B, max_length, 16), dtype=torch.long)
        text_embedding_mask = torch.zeros((B, max_length), dtype=torch.bool)
        codec_embedding_mask = torch.zeros((B, max_length), dtype=torch.bool)
        codec_mask = torch.zeros((B, max_length), dtype=torch.bool)
        attention_mask = torch.zeros((B, max_length), dtype=torch.long)
        codec_0_labels = torch.full((B, max_length), -100, dtype=torch.long)

        for i, data in enumerate(batch):
            # Extract inner token sequences (skip chat prefix [0:3])
            ref_text_tokens = data["ref_text_ids"][0, 3:]      # ref text tokens
            tgt_text_tokens = data["text_ids"][0, 3:]           # target text tokens
            ref_codecs = data["ref_audio_codes"]                # (T_ref, 16)
            tgt_codecs = data["audio_codes"]                    # (T_tgt, 16)

            rt_len = ref_text_tokens.shape[0]
            tt_len = tgt_text_tokens.shape[0]
            rc_len = ref_codecs.shape[0]
            tc_len = tgt_codecs.shape[0]

            # -- Prefix (positions 0-7) -- same as vendor collate_fn
            # Text channel
            input_ids[i, :3, 0] = data["text_ids"][0, :3]  # im_start, assistant, \n
            input_ids[i, 3:7, 0] = self.config.tts_pad_token_id
            input_ids[i, 7, 0] = self.config.tts_bos_token_id

            # Codec channel
            input_ids[i, 3:8, 1] = torch.tensor([
                tc.codec_nothink_id,
                tc.codec_think_bos_id,
                tc.codec_think_eos_id,
                0,  # speaker embedding slot
                tc.codec_pad_id,
            ])

            # -- ICL text part (ref_text + target_text + eos) --
            p = 8  # current position
            # ref text tokens
            input_ids[i, p:p + rt_len, 0] = ref_text_tokens
            input_ids[i, p:p + rt_len, 1] = tc.codec_pad_id
            p += rt_len

            # target text tokens
            input_ids[i, p:p + tt_len, 0] = tgt_text_tokens
            input_ids[i, p:p + tt_len, 1] = tc.codec_pad_id
            p += tt_len

            # tts_eos
            input_ids[i, p, 0] = self.config.tts_eos_token_id
            input_ids[i, p, 1] = tc.codec_pad_id
            p += 1

            # -- ICL codec part (codec_bos + ref_codec) --
            # codec_bos
            input_ids[i, p, 0] = self.config.tts_pad_token_id
            input_ids[i, p, 1] = tc.codec_bos_id
            p += 1

            # ref codec (all 16 groups)
            input_ids[i, p:p + rc_len, 0] = self.config.tts_pad_token_id
            input_ids[i, p:p + rc_len, 1] = ref_codecs[:, 0]  # group 0
            codec_ids[i, p:p + rc_len, :] = ref_codecs         # all 16 groups
            codec_mask[i, p:p + rc_len] = True
            p += rc_len

            # -- Target codec --
            tgt_codec_start = p
            input_ids[i, p:p + tc_len, 0] = self.config.tts_pad_token_id
            input_ids[i, p:p + tc_len, 1] = tgt_codecs[:, 0]  # group 0
            codec_ids[i, p:p + tc_len, :] = tgt_codecs         # all 16 groups
            codec_mask[i, p:p + tc_len] = True
            p += tc_len

            # codec_eos
            input_ids[i, p, 1] = tc.codec_eos_token_id
            p += 1

            # -- Labels: only target codec + eos --
            codec_0_labels[i, tgt_codec_start:tgt_codec_start + tc_len] = tgt_codecs[:, 0]
            codec_0_labels[i, tgt_codec_start + tc_len] = tc.codec_eos_token_id

            # -- Masks --
            seq_len = p
            text_embedding_mask[i, :seq_len] = True
            codec_embedding_mask[i, 3:seq_len] = True
            codec_embedding_mask[i, 6] = False  # speaker embedding slot
            attention_mask[i, :seq_len] = True

        ref_mels = torch.cat([data["ref_mel"] for data in batch], dim=0)

        return {
            "input_ids": input_ids,
            "ref_mels": ref_mels,
            "attention_mask": attention_mask,
            "text_embedding_mask": text_embedding_mask.unsqueeze(-1),
            "codec_embedding_mask": codec_embedding_mask.unsqueeze(-1),
            "codec_0_labels": codec_0_labels,
            "codec_ids": codec_ids,
            "codec_mask": codec_mask,
        }


# ---------------------------------------------------------------------------
# Checkpoint saving (same as finetune_dan_carlin.py)
# ---------------------------------------------------------------------------

target_speaker_embedding = None


def save_checkpoint(
    accelerator, model, local_model_path, output_dir, config_dict_template,
    speaker_name, target_spk_emb, use_lora,
):
    """Save a checkpoint with proper speaker embedding normalization."""
    shutil.copytree(local_model_path, output_dir, dirs_exist_ok=True)

    config_file = os.path.join(output_dir, "config.json")
    config_dict = dict(config_dict_template)
    config_dict["tts_model_type"] = "custom_voice"
    talker_config = config_dict.get("talker_config", {})
    talker_config["spk_id"] = {speaker_name: 3000}
    talker_config["spk_is_dialect"] = {speaker_name: False}
    config_dict["talker_config"] = talker_config
    with open(config_file, "w") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)

    unwrapped_model = accelerator.unwrap_model(model)

    if use_lora:
        unwrapped_model.merge_adapter()
        state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}
        unwrapped_model.unmerge_adapter()
        clean_dict = {}
        for k, v in state_dict.items():
            clean_k = k.replace("base_model.model.", "")
            if "lora_A." in clean_k or "lora_B." in clean_k:
                continue
            clean_k = clean_k.replace(".base_layer.weight", ".weight")
            clean_k = clean_k.replace(".base_layer.bias", ".bias")
            clean_dict[clean_k] = v
        state_dict = clean_dict
    else:
        state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}

    # Drop speaker encoder weights
    keys_to_drop = [k for k in state_dict if k.startswith("speaker_encoder")]
    for k in keys_to_drop:
        del state_dict[k]

    # Embed target speaker with normalization
    codec_key = None
    for k in state_dict:
        if k.endswith("codec_embedding.weight"):
            codec_key = k
            break
    if codec_key and target_spk_emb is not None:
        weight = state_dict[codec_key]
        spk_emb = target_spk_emb[0].detach().to(weight.device).to(weight.dtype)
        avg_norm = weight[:3000].float().norm(dim=1).mean()
        spk_norm = spk_emb.float().norm()
        if spk_norm > 0:
            spk_emb = spk_emb * (avg_norm / spk_norm)
            accelerator.print(
                f"Speaker embedding normalized: {spk_norm:.2f} -> {avg_norm:.2f}"
            )
        state_dict[codec_key][3000] = spk_emb

    save_file(state_dict, os.path.join(output_dir, "model.safetensors"))
    accelerator.print(f"Checkpoint saved: {output_dir}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def get_attn_implementation(device: str) -> str:
    if "xpu" in device or "cpu" in device:
        return "eager"
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        if cap[0] >= 8:
            try:
                import flash_attn  # noqa: F401
                return "flash_attention_2"
            except ImportError:
                return "sdpa"
        return "sdpa"
    return "eager"


def train():
    global target_speaker_embedding

    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-TTS with ICL training")
    parser.add_argument("--init_model_path", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--output_model_path", type=str, default="podcast_ai/output/dan_carlin_sft_icl")
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (default 1 for ICL — sequences are ~2x longer)")
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--speaker_name", type=str, default="dan_carlin")
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--ntfy_topic", type=str, default="podcast-ai-train")
    parser.add_argument("--warmup_ratio", type=float, default=0.1)

    # LoRA config
    parser.add_argument("--use_lora", action="store_true", default=True,
                        help="Use LoRA (default True on Meteor Lake iGPU)")
    parser.add_argument("--no_lora", action="store_false", dest="use_lora",
                        help="Disable LoRA")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # code_predictor: unfreezing recommended (vendor uses sub_talker_weight=0.3)
    parser.add_argument("--freeze_code_predictor", action="store_true", default=True)
    parser.add_argument("--no_freeze_code_predictor", dest="freeze_code_predictor",
                        action="store_false")
    parser.add_argument("--sub_talker_weight", type=float, default=0.0)

    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=-1, help="Max steps per epoch (-1 for no limit)")
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        backend = auto_select_backend(ComputeTask.TRAINING)
        device = backend.get_device_name()
    else:
        device = args.device

    attn_impl = get_attn_implementation(device)
    print(f"Device: {device}, Attention: {attn_impl}")

    # Monitoring
    ntfy = None
    heartbeat = None
    if HAS_MONITORING:
        ntfy = NtfyLogger(args.ntfy_topic)
        ntfy.log(f"Starting ICL training: {args.speaker_name}, "
                 f"{args.num_epochs} epochs, lr={args.lr}, bs={args.batch_size}")
        heartbeat = HeartbeatProcess(args.ntfy_topic)
        heartbeat.start()

    # Checkpoint manager
    output_path = __import__("pathlib").Path(args.output_model_path)
    output_path.mkdir(parents=True, exist_ok=True)
    cp = CheckpointManager(output_path / "training_state.json")

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision="bf16",
    )

    # Load model
    print(f"Loading model: {args.init_model_path}")
    from huggingface_hub import snapshot_download
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    local_model_path = snapshot_download(args.init_model_path)
    print(f"Model cached at: {local_model_path}")

    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.init_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    )
    config = AutoConfig.from_pretrained(args.init_model_path)

    with open(os.path.join(local_model_path, "config.json")) as f:
        config_dict_template = json.load(f)

    # Freeze code_predictor
    if args.freeze_code_predictor:
        frozen_count = 0
        for name, param in qwen3tts.model.named_parameters():
            if "code_predictor" in name:
                param.requires_grad = False
                frozen_count += 1
        print(f"Froze {frozen_count} code_predictor parameters")

    # Enable Gradient Checkpointing (Essential for Meteor Lake iGPU)
    qwen3tts.model.gradient_checkpointing_enable()
    print("Gradient checkpointing enabled")

    # LoRA
    if args.use_lora:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=args.lora_dropout, bias="none",
            task_type="CAUSAL_LM", use_rslora=True,
        )
        qwen3tts.model = get_peft_model(qwen3tts.model, lora_config)
        qwen3tts.model.print_trainable_parameters()

    # Dataset
    with open(args.train_jsonl) as f:
        train_data = [json.loads(line) for line in f]
    print(f"Training samples: {len(train_data)}")

    dataset = ICLDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=dataset.collate_fn,
    )

    # Optimizer + scheduler
    optimizer = AdamW(qwen3tts.model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_dataloader) * args.num_epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    print(f"Total steps: {total_steps}, Warmup: {warmup_steps}")

    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    scheduler = SequentialLR(optimizer, [warmup_scheduler, cosine_scheduler],
                             milestones=[warmup_steps])

    model, optimizer, train_dataloader, scheduler = accelerator.prepare(
        qwen3tts.model, optimizer, train_dataloader, scheduler,
    )

    # Training log
    log_path = output_path / "training_log.jsonl"
    log_file = open(log_path, "a")

    model.train()
    start_time = time.time()
    global_step = 0

    for epoch in range(args.num_epochs):
        if cp.is_completed(f"epoch_{epoch}"):
            print(f"Epoch {epoch}: skipped (already done)")
            global_step += len(train_dataloader)
            continue

        epoch_loss = 0.0
        num_steps = 0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                input_ids = batch["input_ids"]
                codec_ids = batch["codec_ids"]
                ref_mels = batch["ref_mels"]
                text_embedding_mask = batch["text_embedding_mask"]
                codec_embedding_mask = batch["codec_embedding_mask"]
                attention_mask = batch["attention_mask"]
                codec_0_labels = batch["codec_0_labels"]
                codec_mask = batch["codec_mask"]

                speaker_embedding = model.speaker_encoder(
                    ref_mels.to(model.device).to(model.dtype)
                ).detach()
                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding

                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]

                # FIX 2: text_projection matches inference
                input_text_embedding = model.talker.text_projection(
                    model.talker.get_text_embeddings()(input_text_ids)
                ) * text_embedding_mask
                input_codec_embedding = (
                    model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                )
                input_codec_embedding[:, 6, :] = speaker_embedding

                input_embeddings = input_text_embedding + input_codec_embedding

                # Add codec groups 1-15
                for gi in range(1, 16):
                    embed_fn = model.talker.code_predictor.get_input_embeddings()[gi - 1]
                    codec_i_embedding = embed_fn(codec_ids[:, :, gi])
                    codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                    input_embeddings = input_embeddings + codec_i_embedding

                # FIX 1: No manual label shift — HF shifts internally
                outputs = model.talker(
                    inputs_embeds=input_embeddings,
                    attention_mask=attention_mask,
                    labels=codec_0_labels,
                    output_hidden_states=True,
                )

                # Sub-talker loss (optional)
                if args.sub_talker_weight > 0:
                    hidden_states = outputs.hidden_states[0][-1]
                    target_codec_mask = codec_mask[:, 1:]
                    talker_hidden_states = hidden_states[:, :-1][target_codec_mask]
                    talker_codec_ids = codec_ids[:, 1:][target_codec_mask]
                    _, sub_talker_loss = model.talker.forward_sub_talker_finetune(
                        talker_codec_ids, talker_hidden_states,
                    )
                    loss = outputs.loss + args.sub_talker_weight * sub_talker_loss
                else:
                    loss = outputs.loss

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_loss += loss.item()
            num_steps += 1
            global_step += 1

            if args.max_steps > 0 and step >= args.max_steps:
                accelerator.print(f"Max steps ({args.max_steps}) reached, stopping epoch early.")
                break

            if step % args.log_every == 0:
                elapsed = time.time() - start_time
                current_lr = scheduler.get_last_lr()[0]
                try:
                    from audio_commons.device_compat import memory_allocated
                    vram_gb = memory_allocated(model.device) / 1024**3
                    vram_str = f" | VRAM: {vram_gb:.1f}GB"
                except Exception:
                    vram_str = ""
                msg = (f"Epoch {epoch}/{args.num_epochs} | Step {step}/{len(train_dataloader)} "
                       f"| Loss: {loss.item():.4f} | LR: {current_lr:.2e}{vram_str} "
                       f"| {elapsed/60:.1f}m")
                accelerator.print(msg)
                if ntfy and step % (args.log_every * 5) == 0:
                    ntfy.log(msg)

                log_entry = {
                    "epoch": epoch, "step": step, "global_step": global_step,
                    "loss": loss.item(), "lr": current_lr,
                    "elapsed_m": round(elapsed / 60, 1),
                }
                log_file.write(json.dumps(log_entry) + "\n")
                log_file.flush()

        avg_loss = epoch_loss / max(num_steps, 1)
        accelerator.print(f"Epoch {epoch} complete | Avg loss: {avg_loss:.4f}")
        if ntfy:
            ntfy.log(f"Epoch {epoch} done | Loss: {avg_loss:.4f}")

        # Save checkpoint
        if accelerator.is_main_process:
            ckpt_dir = os.path.join(args.output_model_path, f"checkpoint-epoch-{epoch}")
            save_checkpoint(
                accelerator, model, local_model_path, ckpt_dir,
                config_dict_template, args.speaker_name,
                target_speaker_embedding, args.use_lora,
            )

        cp.mark_completed(f"epoch_{epoch}")

    log_file.close()
    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time/60:.1f} minutes")

    if ntfy:
        ntfy.log(f"ICL training complete! {total_time/60:.1f}m, {args.num_epochs} epochs",
                 priority="high")
    if heartbeat:
        heartbeat.stop()


if __name__ == "__main__":
    train()
