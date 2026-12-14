"""Predict raw fluorescence masks/probabilities in original-image coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from fluorescence.data import file_sha256, load_rgb
from fluorescence.inference import predict_rgb
from fluorescence.metrics import opening3, overlay
from fluorescence.runtime import fresh_directory, get_device, load_model, write_json


def predict(checkpoint_path, input_path, output, device_name="auto", settings_path=None):
    device = get_device(device_name)
    model, checkpoint = load_model(checkpoint_path, device)
    config = checkpoint["config"]
    torch.set_num_threads(config["cpu_threads"])
    threshold, opening = config["threshold"], False
    checkpoint_hash = file_sha256(checkpoint_path)
    if settings_path:
        settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
        if settings.get("checkpoint_sha256") != checkpoint_hash or settings.get("source_split") != "val":
            raise ValueError("Settings must come from validation of this exact checkpoint")
        threshold, opening = settings["threshold"], settings["opening3"]
    if not np.isfinite(threshold) or not 0 < threshold < 1 or type(opening) is not bool:
        raise ValueError("Invalid saved inference settings")
    input_path = Path(input_path).resolve()
    files = sorted(p for p in input_path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")) if input_path.is_dir() else [input_path]
    if not files or any(not p.is_file() for p in files):
        raise ValueError("No input image files")
    output = fresh_directory(output)
    images = []
    for index, path in enumerate(files):
        rgb = load_rgb(path)
        probability, geometry = predict_rgb(model, rgb, config["input_size"], device)
        raw = probability >= threshold
        prefix = f"{index:05d}"
        np.save(output / f"{prefix}_probability.npy", probability)
        variants = {"raw": raw}
        if opening:
            variants["opening3"] = opening3(raw)
        for variant, mask in variants.items():
            Image.fromarray(mask.astype(np.uint8) * 255).save(output / f"{prefix}_{variant}_mask.png")
            overlay(rgb, mask).save(output / f"{prefix}_{variant}_overlay.png")
        images.append(dict(input=str(path), file_prefix=prefix, **geometry))
    write_json(output / "predictions.json", dict(images=images, threshold=threshold, opening3=opening,
                                                checkpoint_sha256=checkpoint_hash,
                                                synthetic=checkpoint["synthetic"],
                                                task="visible purple-red tooth-surface fluorescence only"))
    print(f"Saved {len(images)} predictions to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="One RGB image or a directory (nonrecursive)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--settings", help="Use threshold/postprocessing selected on validation")
    args = parser.parse_args()
    predict(args.checkpoint, args.input, args.output, args.device, args.settings)


if __name__ == "__main__":
    main()
