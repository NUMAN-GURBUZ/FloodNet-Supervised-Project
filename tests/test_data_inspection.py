"""Veri inceleme araçları için birim testleri.

Gerçek veri seti olmadan, FloodNet'e benzer küçük SENTETİK bir klasör yapısı
oluşturularak kodun doğruluğu test edilir (veri seti sonuçları için değil).
Çalıştırma:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.discovery import detect_split, normalize_stem, pair_files, scan_directories
from src.data.inspect_dataset import run
from src.data.mask_stats import aggregate, analyze_pair


def _img(path: Path, w=40, h=30):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.randint(0, 255, (h, w, 3), np.uint8)).save(path, quality=90)


def _mask(path: Path, values, w=40, h=30):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((h, w), np.uint8)
    for i, v in enumerate(values):  # her değer için yatay bir şerit
        arr[i * (h // len(values)):(i + 1) * (h // len(values)), :] = v
    Image.fromarray(arr, mode="L").save(path)
    return arr


class SyntheticDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "FloodNet-Supervised_v1.0"
        r = self.root
        _img(r / "train/train-org-img/1.jpg"); _mask(r / "train/train-label-img/1_lab.png", [0, 1, 3])
        _img(r / "train/train-org-img/2.jpg"); _mask(r / "train/train-label-img/2_lab.png", [5, 9])
        _img(r / "train/train-org-img/3.jpg")                                   # maskesiz görüntü
        _mask(r / "train/train-label-img/99_lab.png", [0])                      # görüntüsüz maske
        _img(r / "val/val-org-img/10.jpg"); _mask(r / "val/val-label-img/10_lab.png", [2, 4], w=20)  # boyut farkı
        _img(r / "test/test-org-img/20.jpg"); _mask(r / "test/test-label-img/20_lab.png", [6, 7, 8, 12])

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_and_stem(self):
        self.assertEqual(detect_split(self.root / "val/val-org-img", self.root), "val")
        self.assertEqual(detect_split(self.root / "Validation", self.root), "val")
        self.assertEqual(detect_split(self.root / "misc", self.root), "unknown")
        self.assertEqual(normalize_stem("6467_lab"), "6467")
        self.assertEqual(normalize_stem("6467"), "6467")

    def test_scan_roles(self):
        dirs = {d.path.name: d for d in scan_directories(self.root)}
        self.assertEqual(dirs["train-org-img"].role, "image")
        self.assertEqual(dirs["train-label-img"].role, "mask")
        self.assertEqual(dirs["train-label-img"].sample_mode, "L")
        self.assertFalse(any(d.conflict for d in dirs.values()))

    def test_pairing(self):
        sp = pair_files(scan_directories(self.root))
        self.assertEqual(len(sp["train"].pairs), 2)
        self.assertEqual([p.name for p in sp["train"].images_without_mask], ["3.jpg"])
        self.assertEqual([p.name for p in sp["train"].masks_without_image], ["99_lab.png"])
        self.assertEqual(len(sp["val"].pairs), 1)

    def test_mask_stats(self):
        r = self.root
        res = analyze_pair((str(r / "train/train-org-img/1.jpg"), str(r / "train/train-label-img/1_lab.png")))
        self.assertTrue(res.size_match)
        self.assertEqual(int(res.counts.sum()), 40 * 30)
        self.assertEqual(set(np.nonzero(res.counts)[0]), {0, 1, 3})
        bad = analyze_pair((str(r / "val/val-org-img/10.jpg"), str(r / "val/val-label-img/10_lab.png")))
        self.assertFalse(bad.size_match)
        agg = aggregate([res, bad])
        self.assertEqual(len(agg["size_mismatch"]), 1)
        self.assertEqual(agg["image_presence"][1], 1)

    def test_full_run(self):
        out = Path(self.tmp.name) / "out"
        stats = run(self.root, out / "reports", out / "figs", workers=1, n_samples=2, progress=False,
                    splits_dir=out / "splits")
        self.assertEqual(stats["pairing"]["train"]["pairs"], 2)
        self.assertIn(12, stats["splits"]["test"]["observed_values"])
        self.assertTrue(any("dışında" in n for n in stats["assessment"]))  # 12 aralık dışı
        for f in ["dataset_stats.json", "class_distribution.csv", "file_issues.csv", "inspection_summary.md"]:
            self.assertTrue((out / "reports" / f).exists(), f)
        for f in ["samples_train.png", "samples_val.png", "samples_test.png", "class_distribution.png"]:
            self.assertTrue((out / "figs" / f).exists(), f)
        with open(out / "reports" / "file_issues.csv", encoding="utf-8") as fh:
            issues = {row["issue"] for row in csv.DictReader(fh)}
        self.assertTrue({"image_without_mask", "mask_without_image", "size_mismatch"} <= issues)
        with open(out / "splits" / "train_pairs.csv", encoding="utf-8") as fh:
            self.assertEqual(len(list(csv.DictReader(fh))), 2)
        json.loads((out / "reports" / "dataset_stats.json").read_text(encoding="utf-8"))
        # sınıf örnekleri: per-image CSV'den her gözlenen değer için bir görsel
        from src.data.class_examples import densest_window, main as class_main
        rc = class_main(["--data-root", str(self.root), "--csv", str(out / "reports" / "per_image_class_pixels.csv"),
                         "--out", str(out / "cls")])
        self.assertEqual(rc, 0)
        self.assertEqual(len(list((out / "cls").glob("class_*.png"))), 11)  # 0-9 + 12
        b = np.zeros((400, 400), bool); b[300:340, 200:240] = True
        y, x = densest_window(b, 64)
        self.assertTrue(300 - 64 <= y <= 300 and 200 - 64 <= x <= 200)


if __name__ == "__main__":
    unittest.main()
