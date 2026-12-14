"""Configuration, reproducibility, portable checkpoints and artifact IO."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random

import numpy as np
import PIL
import torch

from .model import EXPERIMENTS, FluorescenceUNet


DEFAULTS = dict(experiment="E0", input_size=512, epochs=100, batch_size=4,
                learning_rate=1e-4, seed=2022, num_workers=0,
                horizontal_flip=True, bce_weight=1.0, dice_weight=1.0,
                lr_patience=3, lr_factor=0.5, min_lr=1e-7,
                threshold=0.5, cpu_threads=4)


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        supplied = json.load(handle)
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError("Unknown configuration key or non-object JSON")
    config = {**DEFAULTS, **supplied}
    if config["experiment"] not in EXPERIMENTS:
        raise ValueError("experiment must be E0/E1/E2/E1b")
    for key in ("input_size", "epochs", "batch_size", "lr_patience", "cpu_threads"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["input_size"] < 16 or type(config["num_workers"]) is not int or config["num_workers"] < 0:
        raise ValueError("input_size >=16 and num_workers >=0 required")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(config["horizontal_flip"]) is not bool:
        raise ValueError("horizontal_flip must be boolean")
    for key in ("learning_rate", "min_lr", "bce_weight", "dice_weight", "threshold", "lr_factor"):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]):
            raise ValueError(f"{key} must be finite")
    if config["learning_rate"] <= 0 or not 0 < config["min_lr"] <= config["learning_rate"]:
        raise ValueError("0 < min_lr <= learning_rate required")
    if min(config["bce_weight"], config["dice_weight"]) < 0 or config["bce_weight"] + config["dice_weight"] <= 0:
        raise ValueError("Loss weights must be nonnegative and sum to >0")
    if not 0 < config["threshold"] < 1 or not 0 < config["lr_factor"] < 1:
        raise ValueError("threshold and lr_factor must lie strictly between 0 and 1")
    return config


def seed_everything(seed):
    # https://docs.pytorch.org/docs/2.4/notes/randomness.html
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu or install the GPU build on your server")
    return device


def environment(device):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "numpy": np.__version__, "pillow": PIL.__version__,
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gpu_memory_bytes": torch.cuda.get_device_properties(device).total_memory
            if device.type == "cuda" else None,
            "reproducibility": "Seeds fixed; bitwise equality across devices/versions is not guaranteed"}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fresh_directory(path):
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Choose an empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def fingerprint(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def atomic_checkpoint(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def load_checkpoint(path):
    # Explicit weights_only avoids loading arbitrary Python model objects.
    # https://docs.pytorch.org/docs/2.4/notes/serialization.html
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    return checkpoint


def load_model(path, device):
    checkpoint = load_checkpoint(path)
    model = FluorescenceUNet(checkpoint["config"]["experiment"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint
