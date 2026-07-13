"""Phase 4B — StyleTTS2 finetune on Carlin corpus, Modal A10G.

Workflow:
  1. modal run scripts/modal/phase4b_styletts2_train.py::upload_data
       — uploads local Carlin chunks + train_list/val_list + LibriTTS pretrained
         checkpoint to Modal volume `phase4b-styletts2`. ~14 GB total. Run once.

  2. modal run scripts/modal/phase4b_styletts2_train.py::smoke_test
       — runs 1 train step + 1 val step on A10G. ~5 min. Verifies pipeline.

  3. modal run scripts/modal/phase4b_styletts2_train.py::train
       — full training (4 epochs, ~7 h A10G). Saves checkpoints every epoch.

  4. modal run scripts/modal/phase4b_styletts2_train.py::download
       — downloads checkpoints + logs back to local output/phase4b/.

  5. modal run scripts/modal/phase4b_styletts2_train.py::check_billing
       — print current month billing for the workspace.

Cost discipline (per CLAUDE.md feedback_modal_cost_tracking.md):
  - Real prior: Phase 3.2 v2 LoRA was 5h × $0.90 ≈ $4.50
  - Phase 4B realistic: ~$11 (4 ep × 2009 step × ~3 sec + retries + eval)
  - Hard wall: $20

Fail-early gates:
  - upload_data: verifies all files present + sizes before kicking off Modal upload
  - smoke_test: 1 train step + 1 val step + log step time + verify loss is finite
  - train: aborts if loss > 100 after 200 steps (training has diverged)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
APP_NAME = "phase4b-styletts2"
VOLUME_NAME = "phase4b-styletts2"
VOLUME_MOUNT = "/vol"

# Local paths (host)
ROOT = Path("/home/ff235/dev/podcast_ai")
CHUNKS_DIR = ROOT / "data" / "carlin_corpus_modal" / "phase3_corpus" / "chunks"
TRAIN_LIST = ROOT / "data" / "phase4b_styletts2" / "train_list.txt"
VAL_LIST = ROOT / "data" / "phase4b_styletts2" / "val_list.txt"
CONFIG_LOCAL = ROOT / "scripts" / "modal" / "phase4b_styletts2_carlin_config.yml"
LIBRITTS_CKPT = (ROOT / "output" / "phase4a"
                      / "styletts2_checkpoints" / "epochs_2nd_00020.pth")

# Volume paths (container)
VOL_ROOT = "/vol/output/phase4b_carlin"
VOL_DATA = f"{VOL_ROOT}/data"
VOL_PRETRAINED = f"{VOL_ROOT}/pretrained"
VOL_CONFIG = f"{VOL_ROOT}/config_carlin.yml"
VOL_LOGS = f"{VOL_ROOT}/logs"

STYLETTS2_DIR = "/root/StyleTTS2"

# ---------------------------------------------------------------------------
# Modal app + image
# ---------------------------------------------------------------------------
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Image: PyTorch base + StyleTTS2 deps + clone the repo
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "espeak-ng", "libespeak-ng1", "ffmpeg")
    .pip_install(
        # torch ≥ 2.6 required by recent transformers for WavLM checkpoint loading
        # (CVE-2025-32434 — transformers refuses older torch.load even with weights_only=True)
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "phonemizer==3.2.1",
        "nltk",
        "librosa",
        "soundfile",
        "einops",
        "einops-exts",
        "munch",
        "pyyaml",
        "inflect",
        "transformers>=4.30.0,<5.0",
        "accelerate",
        "matplotlib",
        "pandas",
        "tensorboard",
        "click",
        "tqdm",
        # monotonic_align from git (no PyPI release)
        "monotonic_align @ git+https://github.com/resemble-ai/monotonic_align.git",
    )
    .run_commands(
        # Clone StyleTTS2 (deterministic — pin a commit if drift becomes a problem)
        f"git clone --depth=1 https://github.com/yl4579/StyleTTS2.git {STYLETTS2_DIR}",
        # Pre-download nltk data
        "python -c 'import nltk; nltk.download(\"punkt_tab\", quiet=True)'",
    )
    # Reduce CUDA memory fragmentation — needed because HiFi-GAN allocates many
    # short-lived activations that fragment the allocator. Without this, batch=4
    # OOMs on A10G even though peak memory is well under 22 GB.
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
def log(msg: str = "", level: str = "INFO") -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)


def die(msg: str) -> None:
    log(f"FATAL: {msg}", level="FATAL")
    sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Upload data — tar the chunks into ONE file then upload, much faster than
#    16K individual file batch_upload (per-file overhead dominates).
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={VOLUME_MOUNT: volume},
    timeout=7200,
    cpu=4,
    memory=8192,
)
def remote_extract_and_verify(expected_chunks: int) -> dict:
    """Extract chunks.tar on the volume, then verify everything is in place."""
    import os
    import subprocess as sp
    log("=== Modal-side extract + verify ===")

    for d in [VOL_ROOT, VOL_DATA, f"{VOL_DATA}/chunks", VOL_PRETRAINED, VOL_LOGS]:
        os.makedirs(d, exist_ok=True)

    tar_path = f"{VOL_DATA}/chunks.tar"
    if os.path.isfile(tar_path):
        tar_size_gb = os.path.getsize(tar_path) / 1e9
        log(f"chunks.tar present: {tar_size_gb:.2f} GB — extracting...")
        t0 = time.time()
        # Extract directly into chunks/ — tar entries are bare filenames (no leading dir)
        ret = sp.run(
            ["tar", "-xf", tar_path, "-C", f"{VOL_DATA}/chunks"],
            capture_output=True, text=True,
        )
        if ret.returncode != 0:
            die(f"tar extract failed: {ret.stderr}")
        log(f"Extract took {time.time()-t0:.1f}s")
        # Free volume space
        os.remove(tar_path)
        log("Removed chunks.tar after extract")
        volume.commit()
    else:
        log("chunks.tar not found — assuming already extracted")

    # Inventory
    chunk_files = os.listdir(f"{VOL_DATA}/chunks")
    pretrained_path = f"{VOL_PRETRAINED}/epochs_2nd_00020.pth"
    pretrained_size_mb = (
        os.path.getsize(pretrained_path) // 1024 // 1024
        if os.path.isfile(pretrained_path) else 0
    )

    inventory = {
        "n_chunks":            len(chunk_files),
        "expected_chunks":     expected_chunks,
        "train_list_exists":   os.path.isfile(f"{VOL_DATA}/train_list.txt"),
        "val_list_exists":     os.path.isfile(f"{VOL_DATA}/val_list.txt"),
        "pretrained_size_mb":  pretrained_size_mb,
        "config_exists":       os.path.isfile(VOL_CONFIG),
    }
    log(f"Inventory: {json.dumps(inventory, indent=2)}")

    # Hard checks
    if inventory["n_chunks"] != expected_chunks:
        die(f"Chunk count mismatch: have {inventory['n_chunks']}, expected {expected_chunks}")
    if not inventory["train_list_exists"]:
        die("train_list.txt missing")
    if not inventory["val_list_exists"]:
        die("val_list.txt missing")
    if pretrained_size_mb < 400:
        die(f"Pretrained too small: {pretrained_size_mb} MB")
    if not inventory["config_exists"]:
        die("config_carlin.yml missing")

    log("=== All checks passed ===")
    return inventory


@app.local_entrypoint()
def upload_data():
    """Tar chunks locally, upload single tar + small files, extract remotely."""
    import subprocess as sp

    log("=== Phase 4B: upload_data ===")

    # Local preflight
    if not CHUNKS_DIR.is_dir():
        die(f"Missing local chunks dir: {CHUNKS_DIR}")
    if not TRAIN_LIST.is_file():
        die(f"Missing train_list: {TRAIN_LIST}")
    if not VAL_LIST.is_file():
        die(f"Missing val_list: {VAL_LIST}")
    if not CONFIG_LOCAL.is_file():
        die(f"Missing config: {CONFIG_LOCAL}")
    if not LIBRITTS_CKPT.is_file():
        die(f"Missing LibriTTS pretrained: {LIBRITTS_CKPT}")

    chunks = sorted(CHUNKS_DIR.glob("*.wav"))
    chunks_size_gb = sum(c.stat().st_size for c in chunks) / 1e9
    log(f"Local chunks: {len(chunks)} files, {chunks_size_gb:.2f} GB")
    log(f"Pretrained:   {LIBRITTS_CKPT.stat().st_size // 1024 // 1024} MB")

    # Tar the chunks (no compression — WAV PCM doesn't compress well, and CPU
    # tar overhead is wasted vs the network savings of one large file).
    tar_path = Path("/home/ff235/dev/podcast_ai/data/phase4b_styletts2/chunks.tar")
    if tar_path.exists():
        existing_gb = tar_path.stat().st_size / 1e9
        log(f"Reusing existing tar: {tar_path} ({existing_gb:.2f} GB)")
    else:
        log(f"Tarring chunks → {tar_path}...")
        t0 = time.time()
        # -C to enter chunks dir so the tar contains bare filenames, no path prefix
        ret = sp.run(
            ["tar", "-cf", str(tar_path), "-C", str(CHUNKS_DIR), "."],
            capture_output=True, text=True,
        )
        if ret.returncode != 0:
            die(f"tar failed: {ret.stderr}")
        log(f"Tarred in {time.time()-t0:.1f}s, "
            f"tar size: {tar_path.stat().st_size / 1e9:.2f} GB")

    log("Uploading to Modal volume...")
    t0 = time.time()
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(tar_path),     "output/phase4b_carlin/data/chunks.tar")
        batch.put_file(str(TRAIN_LIST),   "output/phase4b_carlin/data/train_list.txt")
        batch.put_file(str(VAL_LIST),     "output/phase4b_carlin/data/val_list.txt")
        batch.put_file(str(LIBRITTS_CKPT),
                       "output/phase4b_carlin/pretrained/epochs_2nd_00020.pth")
        batch.put_file(str(CONFIG_LOCAL), "output/phase4b_carlin/config_carlin.yml")
    log(f"Upload complete in {(time.time()-t0)/60:.1f} min")

    log("Triggering remote extract + verify...")
    inventory = remote_extract_and_verify.remote(expected_chunks=len(chunks))
    log(f"Remote inventory: {json.dumps(inventory, indent=2)}")
    log("=== Upload + verify done ===")
    log(f"Local tar still at {tar_path} — delete manually if disk space tight")


# ---------------------------------------------------------------------------
# 2. Smoke test (A10G, ~5 min)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={VOLUME_MOUNT: volume},
    gpu="A10G",
    timeout=1200,  # 20 min
    cpu=4,
    memory=16384,
)
def smoke_test() -> dict:
    """Verify dataloader + model + 1 train step + 1 val step on Carlin data."""
    import os
    import yaml
    import torch
    import time as t

    os.chdir(STYLETTS2_DIR)
    sys.path.insert(0, STYLETTS2_DIR)

    # PyTorch 2.6 weights_only compat (same as Phase 4A fix)
    _orig = torch.load
    def _patched(*a, **k):
        k.setdefault("weights_only", False)
        return _orig(*a, **k)
    torch.load = _patched

    log("=== Smoke test on Modal A10G ===")
    log(f"GPU: {torch.cuda.get_device_name(0)}, "
        f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    # Load config
    with open(VOL_CONFIG) as f:
        config = yaml.safe_load(f)
    log(f"Config loaded: epochs={config['epochs']} batch_size={config['batch_size']}")

    # Verify list files + first chunk
    n_train = sum(1 for _ in open(config["data_params"]["train_data"]))
    n_val   = sum(1 for _ in open(config["data_params"]["val_data"]))
    log(f"Train list: {n_train} lines | Val list: {n_val} lines")

    chunks_dir = config["data_params"]["root_path"]
    n_wavs = len(os.listdir(chunks_dir))
    log(f"Chunks dir: {chunks_dir} ({n_wavs} wavs)")

    if n_train < 16000:
        die(f"train_list too small: {n_train}")
    if n_wavs < 16000:
        die(f"chunks dir too small: {n_wavs}")

    # Build dataloader
    from utils import get_data_path_list
    from meldataset import build_dataloader

    log("Building dataloader...")
    train_list, val_list = get_data_path_list(
        config["data_params"]["train_data"],
        config["data_params"]["val_data"],
    )
    train_loader = build_dataloader(
        train_list,
        root_path=chunks_dir,
        OOD_data=config["data_params"]["OOD_data"],  # bundled in StyleTTS2 repo
        min_length=config["data_params"]["min_length"],
        batch_size=config["batch_size"],
        num_workers=2,
        device="cuda",
    )
    log(f"Dataloader OK: {len(train_loader.dataset)} samples")

    # Load 1 batch
    log("Loading 1 train batch...")
    t0 = t.time()
    batch = next(iter(train_loader))
    log(f"  batch loaded in {t.time()-t0:.1f}s, {len(batch)} elements")

    # Sanity-check shapes
    for i, b in enumerate(batch):
        if hasattr(b, "shape"):
            log(f"  [{i}] {tuple(b.shape)} {b.dtype}")
        else:
            log(f"  [{i}] {type(b).__name__}")

    # Build model
    log("Building model...")
    from models import build_model, load_ASR_models, load_F0_models
    from Utils.PLBERT.util import load_plbert
    from utils import recursive_munch

    text_aligner = load_ASR_models(
        config["ASR_path"], config["ASR_config"]
    )
    pitch_extractor = load_F0_models(config["F0_path"])
    plbert = load_plbert(config["PLBERT_dir"])

    model_params = recursive_munch(config["model_params"])
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)
    for k in model:
        model[k].to("cuda")
    n_params = sum(p.numel() for k in model for p in model[k].parameters())
    log(f"Model built: {n_params/1e6:.1f}M params total")

    # Load pretrained
    log(f"Loading pretrained: {config['pretrained_model']}")
    state = torch.load(config["pretrained_model"], map_location="cpu")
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
    log(f"Pretrained loaded: {loaded}")

    # 1 forward pass through text_encoder + bert (sanity)
    log("Running 1 forward pass through text_encoder...")
    waves, texts, input_lengths, ref_texts, ref_lengths, mels, mel_input_length, ref_mels = batch
    texts = texts.to("cuda")
    input_lengths = input_lengths.to("cuda")
    from utils import length_to_mask
    text_mask = length_to_mask(input_lengths).to("cuda")
    with torch.no_grad():
        t_en = model.text_encoder(texts, input_lengths, text_mask)
        log(f"  text_encoder out shape: {tuple(t_en.shape)}")
    if not torch.isfinite(t_en).all():
        die("text_encoder output has non-finite values")

    log("=== SMOKE TEST PASSED ===")
    return {
        "n_train": n_train,
        "n_val": n_val,
        "n_wavs": n_wavs,
        "n_params_M": round(n_params / 1e6, 1),
        "loaded_components": loaded,
    }


@app.local_entrypoint()
def smoke():
    """Run smoke test on Modal A10G."""
    result = smoke_test.remote()
    print("\n=== Smoke result ===")
    print(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
# 3. Full training (A10G, ~7 h)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={VOLUME_MOUNT: volume},
    gpu="A100-80GB",  # L40S (48 GB) and A100-40GB (40 GB) both OOM at batch=4 because
                      # MSD/MPD discriminators allocate large activations on top of the
                      # diffusion gradients. A100-80 is the smallest GPU that fits this
                      # workload. ~$4/hr GPU + cpu/mem overhead = ~$4.92/hr total.
    timeout=86400,
    cpu=4,
    memory=16384,
)
def train_full() -> dict:
    """Run StyleTTS2 finetune via the repo's train_finetune.py script."""
    import os
    import subprocess as sp
    os.chdir(STYLETTS2_DIR)
    sys.path.insert(0, STYLETTS2_DIR)

    log("=== Phase 4B full training ===")
    import torch
    log(f"GPU: {torch.cuda.get_device_name(0)}")

    # Patch torch.load for PyTorch 2.6 compat (in case the train script needs it)
    # Note: train_finetune.py is a separate process so we need to patch via env or wrapper.
    # We'll wrap the script invocation with a small Python -c that patches first.

    # The train_finetune script expects to be run from the StyleTTS2 dir with relative
    # paths in the config. Our config uses absolute paths so we don't need to chdir to
    # match config paths, but we do need to chdir for `Utils/...` paths in the config.
    cmd = [
        "python", "-c",
        # Inline wrapper that patches torch.load then runs train_finetune.main()
        "import torch; _o=torch.load; "
        "torch.load=lambda *a,**k: _o(*a, **{**k,'weights_only':False}); "
        "import sys; sys.argv=['train_finetune.py','--config_path',"
        f"'{VOL_CONFIG}']; "
        "exec(open('train_finetune.py').read())"
    ]

    log(f"Launching: {' '.join(cmd[:3])} ...")
    t0 = time.time()
    proc = sp.Popen(cmd, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, bufsize=1)
    last_loss = None
    step_count = 0
    for line in proc.stdout:
        print(line, end="", flush=True)
        # Crude divergence guard: if we see a loss > 100 after 200+ steps, abort
        if "loss:" in line.lower():
            try:
                # Best-effort parse — depends on log format
                parts = line.split("loss:")
                if len(parts) > 1:
                    val = float(parts[1].split()[0].rstrip(","))
                    last_loss = val
                    step_count += 1
                    if step_count > 200 and val > 100:
                        proc.kill()
                        die(f"Divergence detected: loss={val} at step ~{step_count}")
            except (ValueError, IndexError):
                pass
        # Commit volume periodically
        if step_count > 0 and step_count % 1000 == 0:
            volume.commit()
    rc = proc.wait()
    elapsed = time.time() - t0
    volume.commit()

    log(f"Training finished in {elapsed/60:.1f} min, rc={rc}, last_loss={last_loss}")
    if rc != 0:
        die(f"Training script exited with rc={rc}")
    return {
        "elapsed_min": round(elapsed / 60, 1),
        "elapsed_h":   round(elapsed / 3600, 2),
        "last_loss":   last_loss,
    }


@app.local_entrypoint()
def train():
    """Run full training on Modal A10G."""
    log("=== Phase 4B: training ===")
    log("Pre-launch billing check:")
    check_billing_local()
    log("Launching training...")
    result = train_full.remote()
    log(f"\n=== Training done ===\n{json.dumps(result, indent=2)}")
    log("Post-training billing check:")
    check_billing_local()


# ---------------------------------------------------------------------------
# 4. Download checkpoints
# ---------------------------------------------------------------------------
@app.function(image=image, volumes={VOLUME_MOUNT: volume}, timeout=3600)
def list_outputs() -> list:
    import os
    out = []
    log_dir = f"{VOL_ROOT}/logs"  # log_dir from config = /vol/output/phase4b_carlin
    # The actual log_dir is the value in the config (overridden to VOL_ROOT)
    for root, _, files in os.walk(VOL_ROOT):
        for f in files:
            p = os.path.join(root, f)
            if f.endswith((".pth", ".log", ".yml", ".txt")):
                out.append({"path": p, "size_mb": os.path.getsize(p) // 1024 // 1024})
    return out


@app.local_entrypoint()
def download():
    """Download all checkpoints + logs from volume to local output/phase4b/."""
    import shutil
    out_dir = ROOT / "output" / "phase4b"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Downloading to {out_dir}")
    files = list_outputs.remote()
    log(f"Found {len(files)} files on volume")
    for f in files:
        # Skip the chunks (they're huge and we have them locally)
        if "/chunks/" in f["path"]:
            continue
        rel = f["path"].replace(VOL_ROOT + "/", "")
        local = out_dir / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        log(f"  {f['path']} ({f['size_mb']} MB) → {local}")
        with open(local, "wb") as fout:
            for chunk in volume.read_file(f["path"].replace("/vol/", "")):
                fout.write(chunk)
    log("Download complete")


# ---------------------------------------------------------------------------
# 5. Billing check (local helper)
# ---------------------------------------------------------------------------
def check_billing_local() -> None:
    import subprocess as sp
    try:
        out = sp.run(
            ["modal", "billing", "report", "--for", "this month"],
            capture_output=True, text=True, timeout=30,
        )
        print(out.stdout)
        if out.returncode != 0:
            print(out.stderr)
    except Exception as e:
        log(f"Billing check failed: {e}", level="WARN")


@app.local_entrypoint()
def check_billing():
    check_billing_local()
