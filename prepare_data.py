"""Inspect labels, split by patient, and compare development-image target retention."""

import argparse
from collections import Counter
from pathlib import Path
import random

import numpy as np
from PIL import Image

from fluorescence.data import letterbox, load_pair, read_manifest, validate_files
from fluorescence.runtime import fresh_directory, write_csv, write_json


def split_manifest(manifest, output, seed, ratios):
    rows = read_manifest(manifest, require_split=False)
    if any(row["split"] for row in rows):
        raise ValueError("Input already has assigned splits; do not silently reshuffle a locked test group")
    patients = sorted({row["patient_id"] for row in rows})
    if len(patients) < 3:
        raise ValueError("At least 3 patients are required for three nonempty groups")
    if any(not np.isfinite(r) or r <= 0 for r in ratios) or not np.isclose(sum(ratios), 1):
        raise ValueError("Three positive ratios summing to 1 are required")
    random.Random(seed).shuffle(patients)
    n = len(patients)
    n_val, n_test = max(1, round(n * ratios[1])), max(1, round(n * ratios[2]))
    if n_val + n_test >= n:
        raise ValueError("Too few patients for the requested ratios")
    assignment = {p: "test" if i < n_test else "val" if i < n_test + n_val else "train"
                  for i, p in enumerate(patients)}
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    if output.exists() or output.with_suffix(".split.json").exists():
        raise FileExistsError("Split output already exists")
    # Rebase paths so moving the CSV does not break image/label lookup.
    import os
    for row in rows:
        row["split"] = assignment[row["patient_id"]]
        for key in ("image", "mask"):
            absolute = (manifest.parent / row[key]).resolve()
            try:
                row[key] = Path(os.path.relpath(absolute, output.parent)).as_posix()
            except ValueError:  # different Windows drives
                row[key] = str(absolute)
    write_csv(output, rows)
    read_manifest(output)
    report = dict(seed=seed, requested_patient_ratios=ratios,
                  patient_counts=dict(Counter(assignment.values())),
                  image_counts=dict(Counter(row["split"] for row in rows)),
                  patient_assignment=assignment,
                  note="Random patient split, not automatic clinical/scene stratification; review before locking")
    write_json(output.with_suffix(".split.json"), report)
    print(report)


def validate(manifest, report):
    rows = read_manifest(manifest)
    records = validate_files(manifest, rows)
    summary = {}
    for split in ("train", "val", "test"):
        items = [r for r in records if r["split"] == split]
        summary[split] = dict(images=len(items), patients=len({r["patient_id"] for r in items}),
                              positive_images=sum(r["foreground_pixels"] > 0 for r in items),
                              negative_images=sum(r["foreground_pixels"] == 0 for r in items))
    write_json(report, {"summary": summary, "records": records,
                        "warning": "This command audits test labels for data integrity only; do not use test characteristics to tune the model"})
    print(summary)


def sizes(manifest, output, candidates):
    rows = [r for r in read_manifest(manifest) if r["split"] == "train"]
    if not rows:
        raise ValueError("No training images")
    if any(size < 16 for size in candidates):
        raise ValueError("sizes must be >=16")
    output = fresh_directory(output)
    root = Path(manifest).resolve().parent
    results = []
    for index, row in enumerate(rows):
        rgb, mask = load_pair(root, row)
        for size in candidates:
            x, y, valid, geometry = letterbox(rgb, size, mask)
            original_area = int((mask > 0).sum())
            resized_area = int((y > 0).sum())
            expected = original_area * geometry["scale_x"] * geometry["scale_y"]
            results.append(dict(image_id=row["image_id"], size=size,
                                original_target_pixels=original_area, resized_target_pixels=resized_area,
                                scaled_area_ratio=resized_area / expected if expected else None,
                                entire_target_lost=original_area > 0 and resized_area == 0,
                                valid_fraction=float(valid.mean())))
            Image.fromarray((x.transpose(1, 2, 0) * 255).astype(np.uint8)).save(output / f"{index:05d}_{size}_image.png")
            Image.fromarray((y[0] * 255).astype(np.uint8)).save(output / f"{index:05d}_{size}_mask.png")
    write_csv(output / "size_comparison.csv", results)
    write_json(output / "notes.json", {"split": "train", "note": "Area check only: inspect previews for loss of individual small regions; no size is selected automatically"})
    print(f"Saved {len(results)} comparisons to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    split = subparsers.add_parser("split")
    split.add_argument("--manifest", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--seed", type=int, default=2022)
    split.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    check = subparsers.add_parser("validate")
    check.add_argument("--manifest", required=True)
    check.add_argument("--report", required=True)
    size = subparsers.add_parser("sizes")
    size.add_argument("--manifest", required=True)
    size.add_argument("--output", required=True)
    size.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    args = parser.parse_args()
    if args.command == "split":
        split_manifest(args.manifest, args.output, args.seed, args.ratios)
    elif args.command == "validate":
        validate(args.manifest, args.report)
    else:
        sizes(args.manifest, args.output, args.sizes)


if __name__ == "__main__":
    main()
