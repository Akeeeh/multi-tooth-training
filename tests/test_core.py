import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from fluorescence.data import (FluorescenceDataset, letterbox, load_pair, read_manifest,
                               restore_probability, validate_files)
from fluorescence.metrics import binary_metrics, opening3, summarize
from fluorescence.model import ChannelAttention, FluorescenceUNet, segmentation_loss
from fluorescence.runtime import DEFAULTS, load_config, write_json
from prepare_data import split_manifest


torch.set_num_threads(2)


class NetworkTests(unittest.TestCase):
    def test_all_ablations_forward_backward_odd_dimensions(self):
        for experiment in ("E0", "E1", "E2", "E1b"):
            with self.subTest(experiment=experiment):
                torch.manual_seed(2)
                model = FluorescenceUNet(experiment)
                logits = model(torch.rand(2, 3, 33, 49))
                self.assertEqual(logits.shape, (2, 1, 33, 49))
                target = torch.zeros_like(logits)
                target[0, :, 8:24, 12:30] = 1
                loss = segmentation_loss(logits, target, torch.ones_like(logits))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_full_model_256_and_512_backward(self):
        for size in (256, 512):
            with self.subTest(size=size):
                model = FluorescenceUNet("E2")
                logits = model(torch.rand(1, 3, size, size))
                loss = segmentation_loss(logits, torch.zeros_like(logits), torch.ones_like(logits))
                loss.backward()
                self.assertEqual(logits.shape, (1, 1, size, size))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_red_gate_matches_probability_product(self):
        model, outputs = FluorescenceUNet("E2"), {}
        def record(name):
            def hook(_module, _args, output):
                outputs[name] = output
            return hook
        model.head.register_forward_hook(record("head"))
        model.red.register_forward_hook(record("red"))
        logits = model(torch.rand(1, 3, 32, 32))
        torch.testing.assert_close(logits.sigmoid(), outputs["head"].sigmoid() * outputs["red"].sigmoid())

    def test_se_excludes_max_pool(self):
        x = torch.tensor([1.0, 3.0]).reshape(1, 1, 1, 2).repeat(1, 16, 1, 1)
        y = torch.full_like(x, 2)
        se, cbam = ChannelAttention(16, "se"), ChannelAttention(16, "cbam")
        for model in (se, cbam):
            for parameter in model.parameters():
                torch.nn.init.constant_(parameter, 0.05)
        torch.testing.assert_close(se(x) / x, se(y) / y)
        self.assertFalse(torch.allclose(cbam(x) / x, cbam(y) / y))

    def test_downsample_uses_unweighted_feature(self):
        model, observed = FluorescenceUNet("E1"), {}
        def output_hook(_module, _args, output):
            observed["raw"] = output.detach()
        def input_hook(_module, args):
            observed["next"] = args[0].detach()
        model.encoder[0].register_forward_hook(output_hook)
        model.encoder[1].register_forward_pre_hook(input_hook)
        model(torch.rand(1, 3, 32, 32))
        torch.testing.assert_close(observed["next"], torch.nn.functional.max_pool2d(observed["raw"], 2))

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            FluorescenceUNet()(torch.rand(1, 1, 32, 32))

    def test_padding_does_not_change_loss_or_receive_gradient(self):
        logits = torch.randn(2, 1, 10, 12)
        truth = (torch.rand_like(logits) > 0.7).float()
        base = segmentation_loss(logits, truth, torch.ones_like(truth))
        padded = torch.randn(2, 1, 16, 20, requires_grad=True)
        with torch.no_grad():
            padded[:, :, 3:13, 4:16] = logits
        y, valid = torch.zeros_like(padded), torch.zeros_like(padded)
        y[:, :, 3:13, 4:16], valid[:, :, 3:13, 4:16] = truth, 1
        loss = segmentation_loss(padded, y, valid)
        torch.testing.assert_close(loss, base)
        loss.backward()
        self.assertTrue((padded.grad[valid == 0] == 0).all())
        self.assertGreater(padded.grad[valid == 1].abs().sum().item(), 0)

    def test_negative_labels_and_no_valid_pixels(self):
        empty = torch.zeros(1, 1, 8, 8)
        valid = torch.ones_like(empty)
        self.assertLess(segmentation_loss(empty - 8, empty, valid),
                        segmentation_loss(empty + 8, empty, valid))
        with self.assertRaises(ValueError):
            segmentation_loss(empty, empty, empty)


class GeometryAndMetricTests(unittest.TestCase):
    def test_letterbox_and_restore_exclude_padding(self):
        rgb = np.full((31, 97, 3), 128, np.uint8)
        for size in (256, 512):
            x, target, valid, geometry = letterbox(rgb, size, np.zeros((31, 97), np.uint8))
            self.assertEqual(x.shape, (3, size, size))
            self.assertLess(valid.sum(), size * size)
            restored = restore_probability(1 - valid[0], geometry)
            self.assertEqual(restored.shape, (31, 97))
            self.assertEqual(float(restored.max()), 0)
            np.testing.assert_allclose(x[:, valid[0] > 0], 128 / 255)
            self.assertEqual(float(target.max()), 0)

    def test_nearest_labels_stay_binary_and_alignment_is_recorded(self):
        mask = np.zeros((41, 67), np.uint8)
        mask[8:31, 15:50] = 255
        rgb = np.repeat(mask[:, :, None], 3, axis=2)
        x, y, valid, geometry = letterbox(rgb, 128, mask)
        self.assertTrue(set(np.unique(y)).issubset({0.0, 1.0}))
        restored = restore_probability(y[0], geometry) >= 0.5
        self.assertGreater(binary_metrics(restored, mask > 0)["iou"], 0.95)
        self.assertTrue((y[valid == 0] == 0).all())

    def test_positive_miss_and_perfect_match(self):
        truth = np.zeros((10, 10), bool)
        truth[2:4, 3:6] = True
        result = binary_metrics(np.zeros_like(truth), truth)
        self.assertEqual((result["dice"], result["iou"], result["recall"]), (0, 0, 0))
        self.assertIsNone(result["precision"])
        self.assertEqual(binary_metrics(truth, truth)["dice"], 1)

    def test_negative_images_are_separate(self):
        empty = np.zeros((10, 10), bool)
        result = binary_metrics(empty, empty)
        self.assertIsNone(result["dice"])
        self.assertTrue(result["both_empty"])
        prediction = empty.copy()
        prediction[0, 0] = True
        result = binary_metrics(prediction, empty)
        self.assertEqual(result["negative_fp_fraction"], 0.01)
        self.assertEqual(result["negative_any_fp"], 1)

    def test_patient_means_do_not_weight_prolific_patients_more(self):
        truth = np.ones((2, 2), bool)
        miss = binary_metrics(~truth, truth)
        hit = binary_metrics(truth, truth)
        rows = [dict(patient_id="A", **miss), dict(patient_id="A", **miss), dict(patient_id="B", **hit)]
        result, patients = summarize(rows)
        self.assertAlmostEqual(result["positive_image_macro"]["dice"]["mean"], 1 / 3)
        self.assertEqual(result["patient_macro"]["dice"]["mean"], 0.5)
        self.assertEqual(result["positive_image_macro"]["precision"]["n"], 1)
        self.assertEqual(len(patients), 2)

    def test_opening_keeps_large_target_and_removes_single_pixel(self):
        mask = np.zeros((20, 20), bool)
        mask[5:15, 5:15] = True
        mask[1, 1] = True
        clean = opening3(mask)
        self.assertEqual(int(clean.sum()), 100)
        self.assertTrue(opening3(np.ones((10, 10), bool)).all())


class DataContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.csv"
        self.rows = []
        for index, split in enumerate(("train", "val", "test")):
            rgb = np.full((20, 30, 3), 30 + index, np.uint8)
            mask = np.zeros((20, 30), np.uint8)
            mask[5:10, 8:15] = 255
            Image.fromarray(rgb).save(self.root / f"{index}.png")
            Image.fromarray(mask).save(self.root / f"{index}_mask.png")
            self.rows.append(dict(image_id=f"i{index}", patient_id=f"p{index}", session_id="s1",
                                  image=f"{index}.png", mask=f"{index}_mask.png", split=split, label_version="v1"))
        self.write()

    def write(self):
        with self.manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def test_valid_dataset_and_synchronous_flip(self):
        rows = read_manifest(self.manifest)
        self.assertEqual(len(validate_files(self.manifest, rows)), 3)
        normal = FluorescenceDataset(self.manifest, "train", 32, False)[0]
        dataset = FluorescenceDataset(self.manifest, "train", 32, True)
        torch.manual_seed(0)  # first torch.rand < 0.5
        flipped = dataset[0]
        for before, after in zip(normal, flipped):
            torch.testing.assert_close(before.flip(-1), after)
        self.assertFalse(FluorescenceDataset(self.manifest, "val", 32, True).augment)

    def test_patient_leakage_rejected(self):
        self.rows[1]["patient_id"] = "p0"
        self.write()
        with self.assertRaisesRegex(ValueError, "Patient leakage"):
            read_manifest(self.manifest)

    def test_duplicate_pixels_across_splits_rejected(self):
        Image.open(self.root / "0.png").save(self.root / "1.png")
        with self.assertRaisesRegex(ValueError, "Identical image"):
            validate_files(self.manifest, read_manifest(self.manifest))

    def test_label_values_mode_and_alignment_rejected(self):
        for bad in (np.ones((20, 30), np.uint8), np.zeros((20, 30, 3), np.uint8),
                    np.zeros((10, 10), np.uint8)):
            Image.fromarray(bad).save(self.root / "0_mask.png")
            with self.assertRaises(ValueError):
                load_pair(self.root, self.rows[0])

    def test_negative_label_valid(self):
        Image.fromarray(np.zeros((20, 30), np.uint8)).save(self.root / "0_mask.png")
        self.assertEqual(validate_files(self.manifest, [self.rows[0]])[0]["foreground_pixels"], 0)

    def test_parent_crop_leakage_rejected(self):
        for row in self.rows:
            row.update(parent_image_id="same_parent", crop_x="0", crop_y="0", crop_width="30", crop_height="20")
        self.write()
        with self.assertRaisesRegex(ValueError, "Parent image leakage"):
            read_manifest(self.manifest)

    def test_split_rebases_paths_and_refuses_resplitting(self):
        for row in self.rows:
            row["split"] = ""
        self.write()
        target = self.root / "nested" / "split.csv"
        split_manifest(self.manifest, target, 2022, [0.7, 0.15, 0.15])
        rows = read_manifest(target)
        self.assertEqual({r["split"] for r in rows}, {"train", "val", "test"})
        self.assertEqual(len(validate_files(target, rows)), 3)
        with self.assertRaisesRegex(ValueError, "assigned splits"):
            split_manifest(target, self.root / "another.csv", 2022, [0.7, 0.15, 0.15])

    def test_unknown_config_field_rejected(self):
        path = self.root / "config.json"
        write_json(path, {**DEFAULTS, "input_szie": 256})
        with self.assertRaises(ValueError):
            load_config(path)


if __name__ == "__main__":
    unittest.main()
