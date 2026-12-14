"""Synthetic engineering checks. Generated weights are NOT a trained plaque detector."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from fluorescence.runtime import DEFAULTS, fresh_directory, load_checkpoint, write_csv, write_json


def run_smoke(output):
    output = fresh_directory(output)
    source = Path(__file__).resolve().parent
    results = []

    def run(name, arguments, expected_success=True):
        command = [sys.executable, *[str(arg) for arg in arguments]]
        process = subprocess.run(command, cwd=source, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace")
        (output / f"{name}.log").write_text(process.stdout + process.stderr, encoding="utf-8")
        success = (process.returncode == 0) == expected_success
        results.append({"check": name, "passed": success, "exit_code": process.returncode})
        print(f"{'PASS' if success else 'FAIL'}: {name}", flush=True)
        if not success:
            raise RuntimeError(f"{name} failed:\n{process.stdout}\n{process.stderr}")

    run("unit_tests", ["-m", "unittest", "discover", "-s", "tests", "-v"])
    data = output / "synthetic_data"
    data.mkdir()
    rows = []
    rng = np.random.default_rng(2022)
    for patient, split in enumerate(("train", "val", "test")):
        for sample in range(2):
            h, w = 45 + patient * 2, 83 + sample * 2
            rgb = rng.integers(5, 40, (h, w, 3), dtype=np.uint8)
            mask = np.zeros((h, w), np.uint8)
            rgb[2:9, 4:35] = [150, 30, 35]  # unlabelled red background confounder
            if sample == 0:
                mask[17:30, 25:48] = 255
                rgb[mask > 0] = [220, 30, 160]
            name = f"synthetic_p{patient}_{sample}"
            Image.fromarray(rgb).save(data / f"{name}.png")
            Image.fromarray(mask).save(data / f"{name}_mask.png")
            rows.append(dict(image_id=name, patient_id=f"synthetic_p{patient}", session_id="synthetic_s1",
                             image=f"{name}.png", mask=f"{name}_mask.png", split=split,
                             label_version="synthetic_v1", scene="synthetic_red_background",
                             dataset_kind="synthetic"))
    manifest = data / "manifest.csv"
    write_csv(manifest, rows)
    config = {**DEFAULTS, "experiment": "E2", "input_size": 64, "epochs": 1, "batch_size": 2,
              "cpu_threads": 2}
    config_path = output / "synthetic_config.json"
    write_json(config_path, config)
    run("data_validation", ["prepare_data.py", "validate", "--manifest", manifest,
                            "--report", output / "data_check.json"])
    run("size_comparison", ["prepare_data.py", "sizes", "--manifest", manifest,
                            "--output", output / "size_comparison"])
    run("train_one_epoch", ["train.py", "--config", config_path, "--manifest", manifest,
                            "--output", output / "train", "--device", "cpu"])
    run("resume_second_epoch", ["train.py", "--config", config_path, "--manifest", manifest,
                                "--output", output / "resumed", "--device", "cpu", "--epochs", 2,
                                "--resume", output / "train/last.pt"])
    run("train_uninterrupted", ["train.py", "--config", config_path, "--manifest", manifest,
                                "--output", output / "uninterrupted", "--device", "cpu", "--epochs", 2])
    resumed, uninterrupted = (load_checkpoint(output / p) for p in ("resumed/last.pt", "uninterrupted/last.pt"))
    for name, tensor in resumed["model"].items():
        torch.testing.assert_close(tensor, uninterrupted["model"][name], rtol=0, atol=0)
    results.append({"check": "resume_matches_uninterrupted_cpu_weights", "passed": True})
    print("PASS: resume_matches_uninterrupted_cpu_weights", flush=True)
    checkpoint = output / "resumed/best.pt"
    run("validation", ["evaluate.py", "--checkpoint", checkpoint, "--manifest", manifest,
                       "--split", "val", "--opening", "--output", output / "val", "--device", "cpu"])
    run("test_requires_locked_settings", ["evaluate.py", "--checkpoint", checkpoint, "--manifest", manifest,
                                          "--split", "test", "--output", output / "should_not_exist"], False)
    run("independent_test", ["evaluate.py", "--checkpoint", checkpoint, "--manifest", manifest,
                             "--split", "test", "--settings", output / "val/settings.json",
                             "--output", output / "test", "--device", "cpu"])
    run("prediction", ["predict.py", "--checkpoint", checkpoint, "--input", data / rows[-1]["image"],
                       "--settings", output / "val/settings.json", "--output", output / "predict", "--device", "cpu"])
    probability = np.load(output / "predict/00000_probability.npy")
    expected_shape = np.array(Image.open(data / rows[-1]["image"])).shape[:2]
    if probability.shape != expected_shape or not np.isfinite(probability).all():
        raise AssertionError("Prediction did not restore original coordinates")
    report = json.loads((output / "test/report.json").read_text(encoding="utf-8"))
    if not report["synthetic"] or report["metrics"]["raw"]["positive_images"] != 1 or report["metrics"]["raw"]["negative_images"] != 1:
        raise AssertionError("Synthetic/empty-mask reporting incorrect")
    results.append({"check": "original_size_and_positive_negative_report", "passed": True})
    write_json(output / "summary.json", {"synthetic_only": True, "checks": results,
                                          "warning": "Engineering checks only; no real-image accuracy or clinical validation"})
    print(f"PASS: synthetic workflow complete; report={output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    run_smoke(parser.parse_args().output)
