"""Original-coordinate metrics with explicit empty-label behavior."""

from collections import defaultdict

import numpy as np
from PIL import Image, ImageFilter


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def binary_metrics(prediction, truth):
    prediction, truth = np.asarray(prediction, bool), np.asarray(truth, bool)
    if prediction.shape != truth.shape or prediction.size == 0:
        raise ValueError("Nonempty prediction/truth must have the same shape")
    tp = int((prediction & truth).sum())
    fp = int((prediction & ~truth).sum())
    fn = int((~prediction & truth).sum())
    positive = bool(truth.any())
    return dict(tp=tp, fp=fp, fn=fn, valid_pixels=truth.size,
                truth_positive=positive, prediction_positive=bool(prediction.any()),
                dice=ratio(2 * tp, 2 * tp + fp + fn) if positive else None,
                iou=ratio(tp, tp + fp + fn) if positive else None,
                precision=ratio(tp, tp + fp) if positive else None,
                recall=ratio(tp, tp + fn) if positive else None,
                negative_fp_fraction=ratio(fp, truth.size) if not positive else None,
                negative_any_fp=int(fp > 0) if not positive else None,
                both_empty=not positive and not prediction.any())


def mean_stat(values):
    values = [float(value) for value in values if value is not None]
    return {"mean": sum(values) / len(values) if values else None, "n": len(values)}


def aggregate(rows):
    patients = defaultdict(list)
    for row in rows:
        patients[row["patient_id"]].append(row)
    positive = [row for row in rows if row["truth_positive"]]
    negative = [row for row in rows if not row["truth_positive"]]
    keys = ("dice", "iou", "precision", "recall", "negative_fp_fraction", "negative_any_fp")
    per_patient = []
    for patient, items in sorted(patients.items()):
        entry = {"patient_id": patient, "images": len(items)}
        for key in keys:
            entry[key] = mean_stat([item[key] for item in items])
        per_patient.append(entry)
    summary = {
        "images": len(rows), "patients": len(patients),
        "positive_images": len(positive), "negative_images": len(negative),
        "both_empty_images": sum(bool(row["both_empty"]) for row in rows),
        "positive_image_macro": {key: mean_stat([r[key] for r in positive])
                                 for key in keys[:4]},
        "negative_image_macro": {key: mean_stat([r[key] for r in negative])
                                 for key in keys[4:]},
        "patient_macro": {key: mean_stat([r[key]["mean"] for r in per_patient])
                          for key in keys},
        "negative_pooled_fp_fraction": ratio(sum(r["fp"] for r in negative),
                                             sum(r["valid_pixels"] for r in negative)),
        "patient_aggregation": "mean of within-patient image means; NA excluded per metric",
    }
    return summary, per_patient


def summarize(rows):
    summary, per_patient = aggregate(rows)
    strata = defaultdict(list)
    for row in rows:
        strata[row.get("scene", "unknown") or "unknown"].append(row)
    summary["scenes"] = {scene: aggregate(items)[0] for scene, items in sorted(strata.items())}
    return summary, per_patient


def opening3(mask):
    """3x3 erosion then dilation; constant background outside image."""
    padded = np.pad(np.asarray(mask, np.uint8) * 255, 2)
    image = Image.fromarray(padded).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    return np.asarray(image)[2:-2, 2:-2] > 0


def overlay(rgb, prediction, truth=None):
    """Prediction-only: magenta. Evaluation: TP green, FP red, FN cyan."""
    output = rgb.astype(np.float32).copy()
    regions = [(prediction, (255, 0, 180))] if truth is None else [
        (prediction & truth, (0, 255, 0)),
        (prediction & ~truth, (255, 0, 0)),
        (~prediction & truth, (0, 180, 255)),
    ]
    for region, color in regions:
        output[region] = output[region] * 0.55 + np.array(color) * 0.45
    return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8))
