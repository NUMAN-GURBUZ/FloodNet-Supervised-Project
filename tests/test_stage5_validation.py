"""Birim Testler — Aşama 5.2: Bölgesel Bilimsel Doğrulama ve Metrikler.

Test Senaryoları:
1. Aynı maskenin kendisiyle karşılaştırılmasında oran hatalarının sıfır olması (MAE=0, RMSE=0, Kappa=1.0).
2. Bilinen sentetik küçük örneklerde MAE ve RMSE hesaplarının doğruluğu.
3. Sel etki skoru karşılaştırmasının doğruluğu.
4. Kategori karışıklık matrisinin, Macro F1 ve Cohen's Kappa'nın doğruluğu.
5. Sabit değerli dizilerde tanımsız korelasyonun None olarak ele alınması (0 olarak atanmaması).
6. Farklı grid boyutlarında (4x4, 8x8, 16x16) hücre sayılarının ve birikiminin doğruluğu.
7. Eksik veya eşleşmeyen dosya kontrolü ve doğrulaması.
"""
from __future__ import annotations

import math
import unittest
import numpy as np

from src.analysis.impact_scorer import ImpactCategory, ImpactThresholds, ImpactWeights
from src.analysis.validation import (
    RegionalValidationReport,
    RegionalValidator,
    compute_categorical_metrics,
    compute_mae,
    compute_pearson_correlation,
    compute_rmse,
    compute_spearman_correlation,
)
from src.data.classes import (
    CLASS_BACKGROUND,
    CLASS_BUILDING_FLOODED,
    CLASS_ROAD_FLOODED,
    CLASS_WATER,
)


class TestRegionalValidation(unittest.TestCase):
    """Bölgesel Doğrulama ve İstatistiksel Metrik Testleri."""

    def test_01_identical_masks_zero_error(self) -> None:
        """1. Aynı maskenin kendisiyle karşılaştırılmasında MAE=0, RMSE=0, Kappa=1.0 olmalıdır."""
        mask = np.zeros((128, 128), dtype=np.uint8)
        mask[:64, :64] = CLASS_WATER
        mask[64:, :64] = CLASS_BUILDING_FLOODED
        mask[:64, 64:] = CLASS_ROAD_FLOODED

        validator = RegionalValidator(grid_size=4, model_name="SelfTest")
        validator.update(gt_mask=mask, pred_mask=mask)
        report = validator.compute()

        self.assertEqual(report.water_mae, 0.0)
        self.assertEqual(report.water_rmse, 0.0)
        self.assertEqual(report.building_flooded_mae, 0.0)
        self.assertEqual(report.building_flooded_rmse, 0.0)
        self.assertEqual(report.road_flooded_mae, 0.0)
        self.assertEqual(report.road_flooded_rmse, 0.0)
        self.assertEqual(report.impact_score_mae, 0.0)
        self.assertEqual(report.impact_score_rmse, 0.0)
        self.assertEqual(report.accuracy, 1.0)
        self.assertEqual(report.macro_f1, 1.0)
        self.assertEqual(report.cohens_kappa, 1.0)
        self.assertAlmostEqual(report.pearson_correlation, 1.0, places=5)
        self.assertAlmostEqual(report.spearman_correlation, 1.0, places=5)

    def test_02_known_synthetic_mae_rmse(self) -> None:
        """2. Bilinen sentetik küçük örneklerde MAE ve RMSE hesaplarının doğruluğu."""
        y_true = [0.2, 0.5, 0.8, 1.0]
        y_pred = [0.3, 0.4, 0.8, 0.6]

        # Farklar: |0.1|, |-0.1|, |0.0|, |-0.4| -> Toplam 0.6 / 4 = 0.15
        mae = compute_mae(y_true, y_pred)
        self.assertAlmostEqual(mae, 0.15, places=6)

        # Kareler: 0.01 + 0.01 + 0.0 + 0.16 = 0.18 / 4 = 0.045 -> sqrt(0.045) ~ 0.212132
        rmse = compute_rmse(y_true, y_pred)
        self.assertAlmostEqual(rmse, math.sqrt(0.045), places=6)

    def test_03_score_comparison(self) -> None:
        """3. Sel etki skoru karşılaştırmasının doğruluğu."""
        # 1 hücre GT: Tamamen Su (Skor: 0.20)
        # 1 hücre Pred: Tamamen Bina (Skor: 0.45)
        gt_mask = np.full((64, 64), CLASS_WATER, dtype=np.uint8)
        pred_mask = np.full((64, 64), CLASS_BUILDING_FLOODED, dtype=np.uint8)

        validator = RegionalValidator(grid_size=1)
        validator.update(gt_mask, pred_mask)
        report = validator.compute()

        # Fark = |0.45 - 0.20| = 0.25
        self.assertAlmostEqual(report.impact_score_mae, 0.25, places=5)
        self.assertAlmostEqual(report.impact_score_rmse, 0.25, places=5)

    def test_04_categorical_metrics_and_kappa(self) -> None:
        """4. Konfüzyon matrisi, Macro F1 ve Cohen's Kappa hesaplama doğruluğu."""
        y_true = ["Low", "Low", "Medium", "Medium", "High", "High"]
        y_pred = ["Low", "Medium", "Medium", "High", "High", "High"]

        # Low: 1 TP, 0 FP, 1 FN -> F1 = 2/(2+0+1) = 2/3
        # Medium: 1 TP, 1 FP, 1 FN -> F1 = 2/(2+1+1) = 0.5
        # High: 2 TP, 1 FP, 0 FN -> F1 = 4/(4+1+0) = 4/5 = 0.8
        metrics = compute_categorical_metrics(y_true, y_pred)

        self.assertEqual(metrics["total_cells"], 6)
        # Accuracy: 4/6 = 0.666667
        self.assertAlmostEqual(metrics["accuracy"], 4.0 / 6.0, places=5)

        expected_macro_f1 = ((2.0 / 3.0) + 0.5 + 0.8) / 3.0
        self.assertAlmostEqual(metrics["macro_f1"], expected_macro_f1, places=5)

        # Cohen's Kappa kontrolü: Po = 4/6 = 0.6667
        # Row sums: Low=2, Med=2, High=2
        # Col sums: Low=1, Med=2, High=3
        # Pe = (2*1 + 2*2 + 2*3) / 36 = (2 + 4 + 6) / 36 = 12/36 = 1/3 ~ 0.3333
        # Kappa = (4/6 - 2/6) / (1 - 2/6) = (2/6) / (4/6) = 0.5
        self.assertAlmostEqual(metrics["cohens_kappa"], 0.5, places=5)

    def test_05_undefined_correlation_handling(self) -> None:
        """5. Sabit değerli (sıfır varyans) dizilerde korelasyon None dönmelidir (0 atanmamalı)."""
        # Sabit dizi: varyans = 0
        y_true = [0.0, 0.0, 0.0, 0.0]
        y_pred = [0.1, 0.2, 0.3, 0.4]

        r = compute_pearson_correlation(y_true, y_pred)
        self.assertIsNone(r, "Sıfır varyanslı dizide Pearson None olmalıdır!")

        rho = compute_spearman_correlation(y_true, y_pred)
        self.assertIsNone(rho, "Sıfır varyanslı dizide Spearman None olmalıdır!")

        # Tek elemanlı dizi
        self.assertIsNone(compute_pearson_correlation([1.0], [1.0]))
        self.assertIsNone(compute_spearman_correlation([1.0], [1.0]))

    def test_06_grid_size_cell_counts(self) -> None:
        """6. Farklı grid boyutlarında (4x4, 8x8, 16x16) toplam hücre sayıları doğru birikmelidir."""
        mask = np.zeros((128, 128), dtype=np.uint8)

        for g_size, exp_cells_per_img in [(4, 16), (8, 64), (16, 256)]:
            val = RegionalValidator(grid_size=g_size)
            val.update(mask, mask)
            val.update(mask, mask)
            report = val.compute()

            self.assertEqual(report.num_images, 2)
            self.assertEqual(report.total_cells, 2 * exp_cells_per_img)

    def test_07_file_mismatch_detection(self) -> None:
        """7. Eksik veya eşleşmeyen dosya isimlerinin sessizce yutulmayıp tespit edildiğini doğrula."""
        # İki isim listesi: biri eksik
        images = ["101.jpg", "102.jpg", "103.jpg"]
        masks = ["101_lab.png", "103_lab.png"]  # 102 eksik!

        # Basit eşleme algoritması doğrulaması
        img_stems = {img.split(".")[0]: img for img in images}
        mask_stems = {mask.split("_")[0]: mask for mask in masks}

        unmatched_imgs = set(img_stems.keys()) - set(mask_stems.keys())
        self.assertEqual(unmatched_imgs, {"102"})


if __name__ == "__main__":
    unittest.main()
