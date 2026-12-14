"""Manifest validation, RGB/label contract, letterbox and inverse mapping."""

import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


REQUIRED = ("image_id", "patient_id", "session_id", "image", "mask", "label_version", "split")
SPLITS = ("train", "val", "test")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path, require_split=True):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = set(REQUIRED) - set(fields)
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    patients, images, identities, parents = {}, set(), {}, {}
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed CSV row; check the number of columns")
        row.update({key: value.strip() for key, value in row.items()})
        for key in REQUIRED:
            if key == "split" and not require_split:
                continue
            if not row[key] or (key in ("image_id", "patient_id", "session_id", "label_version")
                                and row[key].lower() == "unknown"):
                raise ValueError(f"Missing identity/label field: {key}")
        image_id, patient, split = row["image_id"], row["patient_id"], row["split"]
        if image_id in identities:
            raise ValueError(f"Duplicate image_id: {image_id}")
        identities[image_id] = (patient, split)
        if require_split and split not in SPLITS:
            raise ValueError(f"Invalid split: {split}")
        if require_split and patient in patients and patients[patient] != split:
            raise ValueError(f"Patient leakage: {patient}")
        patients[patient] = split
        image_path = (path.parent / row["image"]).resolve()
        if image_path in images:
            raise ValueError(f"Duplicate image path: {image_path}")
        images.add(image_path)
        parent = row.get("parent_image_id", "")
        if parent and parent != "unknown":
            if any(not row.get(k) or row[k] == "unknown"
                   for k in ("crop_x", "crop_y", "crop_width", "crop_height")):
                raise ValueError("Derived crops require parent_image_id and crop coordinates")
            coords = [int(row[k]) for k in ("crop_x", "crop_y", "crop_width", "crop_height")]
            if min(coords[:2]) < 0 or min(coords[2:]) <= 0:
                raise ValueError("Invalid crop coordinates")
            identity = (patient, split if require_split else "")
            if parent in parents and parents[parent] != identity:
                raise ValueError(f"Parent image leakage: {parent}")
            parents[parent] = identity
    for parent, identity in parents.items():
        if parent in identities:
            expected = identities[parent] if require_split else (identities[parent][0], "")
            if identity != expected:
                raise ValueError(f"Parent/child identity mismatch: {parent}")
    return rows


def load_rgb(path):
    with Image.open(path) as image:
        # Auto EXIF transpose would silently break mask coordinates.
        if image.getexif().get(274, 1) not in (None, 1):
            raise ValueError(f"Normalize EXIF orientation before labeling: {path}")
        if image.mode != "RGB":
            raise ValueError(f"Expected 8-bit RGB image, got {image.mode}: {path}")
        return np.array(image)


def load_pair(root, row):
    rgb = load_rgb(root / row["image"])
    with Image.open(root / row["mask"]) as image:
        if image.format != "PNG" or image.mode != "L":
            raise ValueError(f"Mask must be 8-bit grayscale PNG: {row['mask']}")
        mask = np.array(image)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"Image/mask size mismatch: {row['image_id']}")
    if not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Mask values must be 0/255; ignore labels not supported: {row['mask']}")
    for key, actual in (("width", rgb.shape[1]), ("height", rgb.shape[0])):
        if row.get(key, "") not in ("", "unknown") and int(row[key]) != actual:
            raise ValueError(f"Recorded {key} disagrees with image: {row['image_id']}")
    return rgb, mask


def letterbox(rgb, size, mask=None):
    if not isinstance(size, int) or size < 16:
        raise ValueError("input_size must be an integer >=16")
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - rw) // 2, (size - rh) // 2
    x = np.zeros((size, size, 3), dtype=np.float32)
    x[top:top + rh, left:left + rw] = np.asarray(
        Image.fromarray(rgb).resize((rw, rh), Image.Resampling.BILINEAR),
        dtype=np.float32) / 255.0
    valid = np.zeros((size, size), dtype=np.float32)
    valid[top:top + rh, left:left + rw] = 1
    target = np.zeros_like(valid)
    if mask is not None:
        target[top:top + rh, left:left + rw] = np.asarray(
            Image.fromarray(mask).resize((rw, rh), Image.Resampling.NEAREST)) / 255.0
    geometry = dict(original_height=h, original_width=w, resized_height=rh,
                    resized_width=rw, top=top, left=left, input_size=size,
                    scale_x=rw / w, scale_y=rh / h)
    return x.transpose(2, 0, 1).copy(), target[None], valid[None], geometry


def restore_probability(probability, geometry):
    if probability.shape != (geometry["input_size"], geometry["input_size"]):
        raise ValueError("Probability and letterbox geometry disagree")
    top, left = geometry["top"], geometry["left"]
    crop = probability[top:top + geometry["resized_height"],
                       left:left + geometry["resized_width"]]
    restored = Image.fromarray(crop.astype(np.float32)).resize(
        (geometry["original_width"], geometry["original_height"]), Image.Resampling.BILINEAR)
    return np.clip(np.asarray(restored), 0, 1)


def validate_files(manifest, rows):
    """Validate selected rows and fingerprint pixels; training passes train/val only."""
    root = Path(manifest).resolve().parent
    seen_pixels, records = {}, []
    for row in rows:
        rgb, mask = load_pair(root, row)
        pixel_hash = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        if pixel_hash in seen_pixels and seen_pixels[pixel_hash] != row["split"]:
            raise ValueError(f"Identical image pixels across splits: {row['image_id']}")
        seen_pixels[pixel_hash] = row["split"]
        records.append({"image_id": row["image_id"], "patient_id": row["patient_id"],
                        "split": row["split"], "label_version": row["label_version"],
                        "image_sha256": file_sha256(root / row["image"]),
                        "mask_sha256": file_sha256(root / row["mask"]),
                        "pixel_sha256": pixel_hash, "width": rgb.shape[1],
                        "height": rgb.shape[0], "foreground_pixels": int((mask > 0).sum())})
    return records


class FluorescenceDataset(Dataset):
    def __init__(self, manifest, split, size=512, augment=False, rows=None):
        self.root = Path(manifest).resolve().parent
        rows = read_manifest(manifest) if rows is None else rows
        self.rows = [row for row in rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No samples for {split}")
        self.size, self.augment = size, augment and split == "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rgb, mask = load_pair(self.root, self.rows[index])
        x, y, valid, _ = letterbox(rgb, self.size, mask)
        if self.augment and torch.rand(()).item() < 0.5:
            x, y, valid = x[..., ::-1], y[..., ::-1], valid[..., ::-1]
        return tuple(torch.from_numpy(array.copy()) for array in (x, y, valid))
