"""Birim Testler — Aşama 5.1: Grid Analiz Motoru ve Sel Etki Skoru.

Test Senaryoları (Standart unittest.TestCase):
1. Tamamen Background olan maske.
2. Tamamen Water olan maske.
3. Tamamen Building-Flooded olan maske.
4. Tamamen Road-Flooded olan maske.
5. Birden fazla sınıfın bulunduğu maske.
6. 4x4, 8x8 ve 16x16 grid boyutları.
7. Grid hücrelerinin bütün görüntüyü kapsaması (toplam piksel doğrulaması).
8. Görüntü boyutunun grid boyutuna tam bölünmediği durum (kalan piksellerin güvenli paylaşımı).
9. Geçersiz grid boyutu (0, negatif veya geçersiz tip).
10. Ağırlıkların toplamının 1 olmaması veya negatif olması (ValueError).
11. Risk eşiklerinin sınır değerleri (Low, Medium, High geçişleri ve geçersiz eşikler).
12. Ground Truth ve tahmin maskeleri için aynı hesaplamanın uygulanabilmesi.
"""
from __future__ import annotations

import json
import unittest
import numpy as np
import torch

from src.analysis.grid import CellData, GridAnalysisResult, GridAnalyzer
from src.analysis.impact_scorer import (
    ImpactCategory,
    ImpactScorer,
    ImpactThresholds,
    ImpactWeights,
)
from src.data.classes import (
    CLASS_BACKGROUND,
    CLASS_BUILDING_FLOODED,
    CLASS_ROAD_FLOODED,
    CLASS_WATER,
)


class TestGridAnalysisEngine(unittest.TestCase):
    """Izgara Bölümleme ve Hücre İstatistikleri Testleri."""

    def test_01_all_background_mask(self) -> None:
        """1. Tamamen Background olan maskede sel oranları ve etki skoru 0 olmalıdır."""
        mask = np.full((512, 512), CLASS_BACKGROUND, dtype=np.uint8)
        analyzer = GridAnalyzer(grid_size=8)
        scorer = ImpactScorer()

        res = analyzer.analyze(mask)
        scorer.score_grid(res)

        self.assertEqual(len(res.cells), 64)
        for cell in res.cells:
            self.assertEqual(cell.water_count, 0)
            self.assertEqual(cell.water_fraction, 0.0)
            self.assertEqual(cell.building_flooded_count, 0)
            self.assertEqual(cell.building_flooded_fraction, 0.0)
            self.assertEqual(cell.road_flooded_count, 0)
            self.assertEqual(cell.road_flooded_fraction, 0.0)
            self.assertEqual(cell.impact_score, 0.0)
            self.assertEqual(cell.impact_category, ImpactCategory.LOW.value)

    def test_02_all_water_mask(self) -> None:
        """2. Tamamen Water olan maskede su oranı 1.0, etki skoru 0.20 ve kategori Medium olmalıdır."""
        mask = np.full((512, 512), CLASS_WATER, dtype=np.uint8)
        analyzer = GridAnalyzer(grid_size=8)
        scorer = ImpactScorer()

        res = analyzer.analyze(mask)
        scorer.score_grid(res)

        for cell in res.cells:
            self.assertEqual(cell.water_fraction, 1.0)
            self.assertEqual(cell.building_flooded_fraction, 0.0)
            self.assertEqual(cell.road_flooded_fraction, 0.0)
            self.assertAlmostEqual(cell.impact_score, 0.20, places=5)
            # 0.15 <= 0.20 < 0.40 -> Medium
            self.assertEqual(cell.impact_category, ImpactCategory.MEDIUM.value)

    def test_03_all_building_flooded_mask(self) -> None:
        """3. Tamamen Building-Flooded maskede oran 1.0, etki skoru 0.45 ve kategori High olmalıdır."""
        mask = np.full((512, 512), CLASS_BUILDING_FLOODED, dtype=np.uint8)
        analyzer = GridAnalyzer(grid_size=8)
        scorer = ImpactScorer()

        res = analyzer.analyze(mask)
        scorer.score_grid(res)

        for cell in res.cells:
            self.assertEqual(cell.building_flooded_fraction, 1.0)
            self.assertAlmostEqual(cell.impact_score, 0.45, places=5)
            # 0.45 >= 0.40 -> High
            self.assertEqual(cell.impact_category, ImpactCategory.HIGH.value)

    def test_04_all_road_flooded_mask(self) -> None:
        """4. Tamamen Road-Flooded maskede oran 1.0, etki skoru 0.35 ve kategori Medium olmalıdır."""
        mask = np.full((512, 512), CLASS_ROAD_FLOODED, dtype=np.uint8)
        analyzer = GridAnalyzer(grid_size=8)
        scorer = ImpactScorer()

        res = analyzer.analyze(mask)
        scorer.score_grid(res)

        for cell in res.cells:
            self.assertEqual(cell.road_flooded_fraction, 1.0)
            self.assertAlmostEqual(cell.impact_score, 0.35, places=5)
            # 0.15 <= 0.35 < 0.40 -> Medium
            self.assertEqual(cell.impact_category, ImpactCategory.MEDIUM.value)

    def test_05_multiple_classes_mask(self) -> None:
        """5. Birden fazla sınıfın bulunduğu maskede oranlar ve skorlar hassas doğrulanmalıdır."""
        # 64x64 tek hücrelik bölge simülasyonu: 50% Su, 25% Sel Binası, 25% Sel Yolu
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[:32, :] = CLASS_WATER                    # 2048 piksel (%50)
        mask[32:, :32] = CLASS_BUILDING_FLOODED        # 1024 piksel (%25)
        mask[32:, 32:] = CLASS_ROAD_FLOODED            # 1024 piksel (%25)

        analyzer = GridAnalyzer(grid_size=1)
        scorer = ImpactScorer()

        res = analyzer.analyze(mask)
        scorer.score_grid(res)

        cell = res.get_cell(0, 0)
        self.assertEqual(cell.pixel_count, 4096)
        self.assertAlmostEqual(cell.water_fraction, 0.50, places=5)
        self.assertAlmostEqual(cell.building_flooded_fraction, 0.25, places=5)
        self.assertAlmostEqual(cell.road_flooded_fraction, 0.25, places=5)

        # Beklenen skor = 0.20*0.50 + 0.45*0.25 + 0.35*0.25 = 0.10 + 0.1125 + 0.0875 = 0.30
        expected_score = 0.20 * 0.50 + 0.45 * 0.25 + 0.35 * 0.25
        self.assertAlmostEqual(cell.impact_score, expected_score, places=5)
        self.assertEqual(cell.impact_category, ImpactCategory.MEDIUM.value)

    def test_06_supported_grid_sizes(self) -> None:
        """6. 4x4, 8x8 ve 16x16 grid boyutları doğru sayıda hücre üretmelidir."""
        mask = np.zeros((512, 512), dtype=np.uint8)
        for grid_n, expected_cells in [(4, 16), (8, 64), (16, 256)]:
            analyzer = GridAnalyzer(grid_size=grid_n, strict_size=True)
            res = analyzer.analyze(mask)
            self.assertEqual(res.grid_size, (grid_n, grid_n))
            self.assertEqual(len(res.cells), expected_cells)
            self.assertEqual(res.total_pixels, 512 * 512)

    def test_07_full_image_coverage_no_overlap(self) -> None:
        """7. Hücreler görüntünün tamamını örtüşmeden ve boşluk bırakmadan kapsamalıdır."""
        h, w = 512, 512
        mask = np.arange(h * w, dtype=np.int32).reshape((h, w))
        analyzer = GridAnalyzer(grid_size=8)
        res = analyzer.analyze(mask)

        # Her pikselin tam 1 kez sayıldığını doğrulamak için bir kapsama matrisi
        coverage = np.zeros((h, w), dtype=np.int32)
        total_cell_pixels = 0

        for cell in res.cells:
            y_min, y_max, x_min, x_max = cell.bounds
            coverage[y_min:y_max, x_min:x_max] += 1
            total_cell_pixels += cell.pixel_count

        self.assertTrue(np.all(coverage == 1), "Bazı pikseller birden fazla kez sayıldı ya da atlandı!")
        self.assertEqual(total_cell_pixels, h * w)

    def test_08_non_divisible_dimensions_support(self) -> None:
        """8. Görüntü boyutu grid boyutuna bölünmediğinde de tüm pikseller eksiksiz kapsanmalıdır."""
        test_cases = [
            ((500, 500), 16),   # 500 / 16 = 31.25 (kalanlı)
            ((513, 513), 8),    # 513 / 8 = 64.125 (kalanlı)
            ((300, 450), 8),    # Dikdörtgen görüntü
            ((137, 219), 4),    # Asal sayı boyutlar
        ]
        for img_shape, grid_size in test_cases:
            h, w = img_shape
            mask = np.random.randint(0, 10, size=(h, w), dtype=np.uint8)
            analyzer = GridAnalyzer(grid_size=grid_size)
            res = analyzer.analyze(mask)

            total_pixels = sum(c.pixel_count for c in res.cells)
            self.assertEqual(total_pixels, h * w)
            self.assertEqual(res.total_pixels, h * w)

            # Sınırların geçerli olduğunu ve hiçbir hücrenin boş olmadığını doğrula
            for c in res.cells:
                y_min, y_max, x_min, x_max = c.bounds
                self.assertGreater(y_max, y_min)
                self.assertGreater(x_max, x_min)
                self.assertEqual(c.pixel_count, (y_max - y_min) * (x_max - x_min))

    def test_09_invalid_grid_size(self) -> None:
        """9. Geçersiz grid boyutlarında (0, negatif, desteklenmeyen katı boyut) ValueError verilmelidir."""
        with self.assertRaises(ValueError):
            GridAnalyzer(grid_size=0)

        with self.assertRaises(ValueError):
            GridAnalyzer(grid_size=-4)

        with self.assertRaises(ValueError):
            GridAnalyzer(grid_size=7, strict_size=True)

        with self.assertRaises(ValueError):
            # 10 piksel yüksekliğindeki görüntüyü 16'ya bölemez
            analyzer = GridAnalyzer(grid_size=16)
            analyzer.analyze(np.zeros((10, 10), dtype=np.uint8))


class TestImpactScorer(unittest.TestCase):
    """Sel Etki Skoru ve Risk Sınıflandırması Testleri."""

    def test_10_weights_validation(self) -> None:
        """10. Ağırlıkların toplamı 1.0 olmadığında veya negatif olduğunda ValueError fırlatılmalıdır."""
        # Toplam != 1.0
        with self.assertRaises(ValueError):
            ImpactWeights(w_water=0.3, w_bld_flood=0.4, w_road_flood=0.5)

        # Negatif ağırlık
        with self.assertRaises(ValueError):
            ImpactWeights(w_water=-0.1, w_bld_flood=0.6, w_road_flood=0.5)

        # Geçerli özel ağırlık
        valid_weights = ImpactWeights(w_water=0.1, w_bld_flood=0.6, w_road_flood=0.3)
        scorer = ImpactScorer(weights=valid_weights)
        score = scorer.compute_score(water_fraction=1.0, building_flooded_fraction=0.0, road_flooded_fraction=0.0)
        self.assertAlmostEqual(score, 0.1, places=5)

    def test_11_risk_threshold_boundaries(self) -> None:
        """11. Risk eşiklerinin sınır değerlerinde (0.15, 0.40) kategori geçişleri test edilmelidir."""
        scorer = ImpactScorer(
            thresholds=ImpactThresholds(low_threshold=0.15, high_threshold=0.40)
        )

        # Low sınırları
        self.assertEqual(scorer.categorize(0.0), ImpactCategory.LOW.value)
        self.assertEqual(scorer.categorize(0.149999), ImpactCategory.LOW.value)

        # Medium sınırları (0.15 dahil)
        self.assertEqual(scorer.categorize(0.15), ImpactCategory.MEDIUM.value)
        self.assertEqual(scorer.categorize(0.25), ImpactCategory.MEDIUM.value)
        self.assertEqual(scorer.categorize(0.399999), ImpactCategory.MEDIUM.value)

        # High sınırları (0.40 dahil)
        self.assertEqual(scorer.categorize(0.40), ImpactCategory.HIGH.value)
        self.assertEqual(scorer.categorize(0.85), ImpactCategory.HIGH.value)
        self.assertEqual(scorer.categorize(1.0), ImpactCategory.HIGH.value)

        # Geçersiz eşik aralığı (low > high)
        with self.assertRaises(ValueError):
            ImpactThresholds(low_threshold=0.6, high_threshold=0.4)

        # 0..1 aralığı dışı
        with self.assertRaises(ValueError):
            ImpactThresholds(low_threshold=-0.1, high_threshold=0.5)

    def test_12_ground_truth_and_pred_compatibility(self) -> None:
        """12. Ground Truth ve Tahmin maskeleri için aynı analiz akışı hatasız çalışmalıdır."""
        # Sentetik GT ve Prediction maskeleri
        gt_mask = np.zeros((512, 512), dtype=np.uint8)
        gt_mask[:256, :] = CLASS_WATER
        gt_mask[256:, :256] = CLASS_BUILDING_FLOODED

        pred_mask = torch.from_numpy(gt_mask.copy())
        # Tahmin maskesinde ufak bir gürültü / hata ekleyelim
        pred_mask[250:260, 250:260] = CLASS_ROAD_FLOODED

        analyzer = GridAnalyzer(grid_size=4)
        scorer = ImpactScorer()

        res_gt = analyzer.analyze(gt_mask)
        scorer.score_grid(res_gt)

        res_pred = analyzer.analyze(pred_mask)
        scorer.score_grid(res_pred)

        self.assertEqual(res_gt.grid_size, (4, 4))
        self.assertEqual(res_pred.grid_size, (4, 4))
        self.assertEqual(len(res_gt.cells), 16)
        self.assertEqual(len(res_pred.cells), 16)

        # JSON serileştirme kontrolü
        gt_json = res_gt.to_json()
        pred_json = res_pred.to_json()
        self.assertIsInstance(json.loads(gt_json), dict)
        self.assertIsInstance(json.loads(pred_json), dict)

        # Matris çıktılarının doğruluğu
        score_mat_gt = res_gt.impact_score_matrix
        score_mat_pred = res_pred.impact_score_matrix
        self.assertEqual(score_mat_gt.shape, (4, 4))
        self.assertEqual(score_mat_pred.shape, (4, 4))
        self.assertFalse(np.isnan(score_mat_gt).any())
        self.assertFalse(np.isnan(score_mat_pred).any())


if __name__ == "__main__":
    unittest.main()
