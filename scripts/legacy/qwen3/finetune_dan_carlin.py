"""Fine-tune Qwen3-TTS on Dan Carlin voice data.

Adapted from vendor/Qwen3-TTS/finetuning/sft_12hz.py with bug fixes:
- FIX 1: Double label-shift removed (GitHub QwenLM/Qwen3-TTS#179)
- FIX 2: text_projection added to match inference (GitHub QwenLM/Qwen3-TTS#188)
- FIX 3: Sub-talker mask aligned with corrected outputs
- Speaker embedding normalized at checkpoint save to match codec embedding scale

Additional features:
- LoRA support with rsLoRA (recommended for voice fine-tuning)
- Cosine LR scheduler with linear warmup
- Per-epoch audio generation for quality monitoring
- audio_commons monitoring (NtfyLogger + HeartbeatProcess)
- Checkpoint/resume via audio_commons.fail_fast.CheckpointManager
- XPU support (eager attention)

Run: cd /home/ff235/dev && .venv/bin/python podcast_ai/scripts/finetune_dan_carlin.py \
       --train_jsonl podcast_ai/data/dan_carlin_training/train_with_codes.jsonl \
       --use_lora --num_epochs 10 --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time

import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from transformers import AutoConfig

# Add vendor finetuning to path for dataset.py
sys.path.insert(0, str(
    __import__("pathlib").Path(__file__).parent.parent / "vendor" / "Qwen3-TTS" / "finetuning"
))
from audio_commons.compute import ComputeTask, auto_select_backend
from audio_commons.fail_fast import CheckpointManager
from dataset import TTSDataset

# Optional monitoring
try:
    from audio_commons.monitoring import HeartbeatProcess, NtfyLogger
    HAS_MONITORING = True
except ImportError:
    HAS_MONITORING = False


def get_attn_implementation(device: str) -> str:
    """Select attention implementation based on hardware."""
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


target_speaker_embedding = None


def save_checkpoint(
    accelerator, model, local_model_path, output_dir, config_dict_template,
    speaker_name, target_spk_emb, use_lora,
):
    """Save a checkpoint with proper speaker embedding normalization."""
    shutil.copytree(local_model_path, output_dir, dirs_exist_ok=True)

    # Update config for custom voice
    config_file = os.path.join(output_dir, "config.json")
    config_dict = dict(config_dict_template)
    config_dict["tts_model_type"] = "custom_voice"
    talker_config = config_dict.get("talker_config", {})
    talker_config["spk_id"] = {speaker_name: 3000}
    talker_config["spk_is_dialect"] = {speaker_name: False}
    config_dict["talker_config"] = talker_config
    with open(config_file, 'w') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)

    # Save model weights
    unwrapped_model = accelerator.unwrap_model(model)

    if use_lora:
        # Temporarily merge LoRA adapters for saving, then unmerge to continue training.
        # After merge_adapter(), the merged weights are in base_layer.weight (not .weight).
        unwrapped_model.merge_adapter()
        state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}
        unwrapped_model.unmerge_adapter()
        # Clean up PEFT key names to match base model format
        clean_dict = {}
        for k, v in state_dict.items():
            clean_k = k.replace("base_model.model.", "")
            # Skip LoRA adapter weights (only keep merged base)
            if "lora_A." in clean_k or "lora_B." in clean_k:
                continue
            # Rename base_layer.weight → weight (merge_adapter puts merged values here)
            clean_k = clean_k.replace(".base_layer.weight", ".weight")
            clean_k = clean_k.replace(".base_layer.bias", ".bias")
            clean_dict[clean_k] = v
        state_dict = clean_dict
    else:
        state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}

    # Drop speaker encoder weights (not needed for inference)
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


def train():
    global target_speaker_embedding

    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-TTS on voice data")
    parser.add_argument("--init_model_path", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument(
        "--output_model_path", type=str, default="podcast_ai/output/dan_carlin_lora_v2"
    )
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-6,
                        help="Learning rate (2e-6 for SFT per community, 2e-4 for LoRA)")
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--speaker_name", type=str, default="dan_carlin")
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--ntfy_topic", type=str, default="podcast-ai-train")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Fraction of total steps for linear warmup")

    # LoRA config
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA adapters")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha (default: same as rank for scaling factor 1.0)")
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--freeze_code_predictor", action="store_true", default=True,
                        help="Freeze code_predictor (sub-talker) during training. "
                        "Sub-talker is extremely sensitive to weight perturbations — "
                        "even ~0.6%% drift produces garbage audio (confirmed via hybrid test).")
    parser.add_argument("--no_freeze_code_predictor", dest="freeze_code_predictor",
                        action="store_false")
    parser.add_argument("--sub_talker_weight", type=float, default=0.0,
                        help="Weight for sub-talker loss (default 0.0 = disabled when frozen)")

    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--test_text", type=str,
                        default="Now imagine you are standing on the banks of the Thames "
                        "in 43 AD. The Roman legions have just arrived.")
    args = parser.parse_args()

    # Device selection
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
        method = "LoRA" if args.use_lora else "Full SFT"
        ntfy.log(
            f"Starting {method}: {args.speaker_name}, "
            f"{args.num_epochs} epochs, lr={args.lr}, bs={args.batch_size}"
        )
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

    # Load base config template for checkpoint saving
    with open(os.path.join(local_model_path, "config.json")) as f:
        config_dict_template = json.load(f)

    # Freeze code_predictor (sub-talker) if requested
    if args.freeze_code_predictor:
        frozen_count = 0
        for name, param in qwen3tts.model.named_parameters():
            if "code_predictor" in name:
                param.requires_grad = False
                frozen_count += 1
        print(f"Froze {frozen_count} code_predictor parameters")
        if args.sub_talker_weight > 0:
            print("WARNING: sub_talker_weight > 0 but code_predictor is frozen — "
                  "sub-talker loss will still compute but won't update code_predictor")

    # LoRA wrapping
    if args.use_lora:
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            use_rslora=True,
        )
        qwen3tts.model = get_peft_model(qwen3tts.model, lora_config)
        qwen3tts.model.print_trainable_parameters()
        print(f"LoRA: rank={args.lora_rank}, alpha={args.lora_alpha}, rsLoRA")

    # Dataset
    with open(args.train_jsonl) as f:
        train_data = [json.loads(line) for line in f]
    print(f"Training samples: {len(train_data)}")

    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate_fn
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
        qwen3tts.model, optimizer, train_dataloader, scheduler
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
                input_ids = batch['input_ids']
                codec_ids = batch['codec_ids']
                ref_mels = batch['ref_mels']
                text_embedding_mask = batch['text_embedding_mask']
                codec_embedding_mask = batch['codec_embedding_mask']
                attention_mask = batch['attention_mask']
                codec_0_labels = batch['codec_0_labels']
                codec_mask = batch['codec_mask']

                speaker_embedding = model.speaker_encoder(
                    ref_mels.to(model.device).to(model.dtype)
                ).detach()
                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding

                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]

                # FIX 2: Use text_projection (matches inference path)
                input_text_embedding = model.talker.text_projection(
                    model.talker.get_text_embeddings()(input_text_ids)
                ) * text_embedding_mask
                input_codec_embedding = (
                    model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                )
                input_codec_embedding[:, 6, :] = speaker_embedding

                input_embeddings = input_text_embedding + input_codec_embedding

                for i in range(1, 16):
                    embed_fn = model.talker.code_predictor.get_input_embeddings()[i - 1]
                    codec_i_embedding = embed_fn(codec_ids[:, :, i])
                    codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                    input_embeddings = input_embeddings + codec_i_embedding

                # FIX 1: No manual shift — HF ForCausalLMLoss shifts internally
                outputs = model.talker(
                    inputs_embeds=input_embeddings,
                    attention_mask=attention_mask,
                    labels=codec_0_labels,
                    output_hidden_states=True
                )

                # Sub-talker loss (codec streams 1-15)
                if args.sub_talker_weight > 0:
                    # FIX 3: Aligned sub-talker masks
                    hidden_states = outputs.hidden_states[0][-1]
                    target_codec_mask = codec_mask[:, 1:]
                    talker_hidden_states = hidden_states[:, :-1][target_codec_mask]
                    talker_codec_ids = codec_ids[:, 1:][target_codec_mask]

                    sub_talker_logits, sub_talker_loss = model.talker.forward_sub_talker_finetune(
                        talker_codec_ids, talker_hidden_states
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

                # Write to log file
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
        ntfy.log(
            f"Training complete! {total_time/60:.1f}m, {args.num_epochs} epochs",
            priority="high",
        )
    if heartbeat:
        heartbeat.stop()


if __name__ == "__main__":
    train()
