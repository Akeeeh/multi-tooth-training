"""Original-image evaluation; test uses settings previously evaluated on validation."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from fluorescence.data import file_sha256, load_pair, read_manifest, validate_files
from fluorescence.inference import predict_rgb
from fluorescence.metrics import binary_metrics, opening3, overlay, summarize
from fluorescence.runtime import fresh_directory, get_device, load_model, write_csv, write_json


def evaluate(checkpoint_path, manifest, output, split="val", device_name="auto",
             threshold=None, opening=False, settings_path=None):
    device = get_device(device_name)
    model, checkpoint = load_model(checkpoint_path, device)
    config = checkpoint["config"]
    torch.set_num_threads(config["cpu_threads"])
    checkpoint_hash = file_sha256(checkpoint_path)
    if settings_path:
        if threshold is not None or opening:
            raise ValueError("Do not override threshold/opening when using saved settings")
        settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
        if settings.get("checkpoint_sha256") != checkpoint_hash or settings.get("source_split") != "val":
            raise ValueError("Settings must come from validation of this exact checkpoint")
        threshold, opening = settings["threshold"], settings["opening3"]
    elif split == "test":
        raise ValueError("Test requires --settings from a validation run; select threshold on validation first")
    else:
        threshold = config["threshold"] if threshold is None else threshold
    if not np.isfinite(threshold) or not 0 < threshold < 1 or type(opening) is not bool:
        raise ValueError("threshold must be in (0,1); opening3 must be boolean")
    rows = [r for r in read_manifest(manifest) if r["split"] == split]
    if not rows:
        raise ValueError(f"No {split} samples")
    records = validate_files(manifest, rows)
    inventory = checkpoint["data_inventory"]
    known_patients = {r["patient_id"] for r in inventory}
    known_pixels = {r["pixel_sha256"] for r in inventory}
    known_ids = {r["image_id"] for r in inventory}
    validation = {r["image_id"]: r for r in inventory if r["split"] == "val"}
    for record in records:
        if split == "test" and (record["patient_id"] in known_patients
                                or record["pixel_sha256"] in known_pixels
                                or record["image_id"] in known_ids):
            raise ValueError(f"Test sample overlaps training/validation: {record['image_id']}")
        if split == "val" and validation.get(record["image_id"]) != record:
            raise ValueError(f"Validation sample/label differs from training manifest: {record['image_id']}")
    output = fresh_directory(output)
    root = Path(manifest).resolve().parent
    metric_rows, geometries = [], []
    for index, row in enumerate(rows):
        rgb, mask = load_pair(root, row)
        probability, geometry = predict_rgb(model, rgb, config["input_size"], device)
        truth, raw = mask > 0, probability >= threshold
        prefix = f"{index:05d}"
        np.save(output / f"{prefix}_probability.npy", probability)
        variants = {"raw": raw}
        if opening:
            variants["opening3"] = opening3(raw)
        for variant, prediction in variants.items():
            Image.fromarray(prediction.astype(np.uint8) * 255).save(output / f"{prefix}_{variant}_mask.png")
            overlay(rgb, prediction, truth).save(output / f"{prefix}_{variant}_overlay.png")
            metric_rows.append(dict(image_id=row["image_id"], patient_id=row["patient_id"],
                                    session_id=row["session_id"], scene=row.get("scene", "unknown"),
                                    label_version=row["label_version"], variant=variant,
                                    threshold=threshold, **binary_metrics(prediction, truth)))
        geometries.append(dict(image_id=row["image_id"], file_prefix=prefix, **geometry))
    summary, patients = {}, {}
    for variant in ("raw", "opening3") if opening else ("raw",):
        summary[variant], patients[variant] = summarize([r for r in metric_rows if r["variant"] == variant])
    report = dict(split=split, checkpoint_sha256=checkpoint_hash, threshold=threshold,
                  primary_variant="opening3" if opening else "raw", synthetic=checkpoint["synthetic"],
                  task="visible purple-red fluorescence on tooth surfaces, not all plaque",
                  empty_policy="Negative labels excluded from positive Dice/IoU; undefined metrics are null",
                  overlay_colors="TP green; FP red; FN cyan", metrics=summary)
    write_json(output / "report.json", report)
    write_json(output / "per_patient.json", patients)
    write_csv(output / "per_image.csv", metric_rows)
    write_json(output / "geometry.json", geometries)
    write_json(output / "data_inventory.json", records)
    if split == "val":
        write_json(output / "settings.json", dict(source_split="val", checkpoint_sha256=checkpoint_hash,
                                                  threshold=threshold, opening3=opening,
                                                  validation_data_fingerprint=checkpoint["data_fingerprint"],
                                                  note="Manually selected validation candidate; no automatic threshold optimization"))
    print(json.dumps({"split": split, "synthetic": checkpoint["synthetic"], "metrics": summary}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float, help="Validation only; default checkpoint value")
    parser.add_argument("--opening", action="store_true", help="Also evaluate 3x3 opening; keep raw outputs")
    parser.add_argument("--settings", help="Validation settings.json; required for test")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.manifest, args.output, args.split, args.device,
             args.threshold, args.opening, args.settings)


if __name__ == "__main__":
    main()
