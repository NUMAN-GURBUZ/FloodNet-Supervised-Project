"""Birim Testler — Aşama 5.3: İnteraktif Arayüz ve Çıkarım (Inference) Modülleri.

Test Senaryoları:
1. FloodNetInferenceEngine başlatılması ve cihaz (CUDA/CPU) kontrolü.
2. U-Net v2 ve DeepLabV3+ modellerinin yüklenmesi ve önbellek (cache) testi.
3. Görüntü ön işleme tensör boyutları ([1, 3, 512, 512]) ve normalizasyon kontrolü.
4. Tekli tahmin (predict) fonksiyonunun [512, 512] uint8 maske üretimi.
5. predict_both fonksiyonunun her iki model için eşzamanlı maske üretmesi.
6. Test kümesi örneklerinin (448 görüntü) listelenmesi ve stem doğrulaması.
7. Test kümesinden örnek okuma (görüntü + GT maskesi).
8. colorize_segmentation_mask fonksiyonunun [512, 512, 3] RGB palet üretimi.
9. create_impact_overlay fonksiyonunun şeffaf kaplama üretimi.
10. create_delta_impact_overlay fonksiyonunun modeller arası fark haritası üretimi.
11. Geçersiz görüntü boyutlarında ve tiplerinde uygun hata yönetimi.
12. Bilinmeyen model adında açıklayıcı ValueError fırlatılması.
"""
from __future__ import annotations

import unittest
import numpy as np
import torch

from src.analysis.grid import GridAnalyzer
from src.analysis.impact_scorer import ImpactScorer
from src.inference.predictor import FloodNetInferenceEngine, get_inference_engine
from src.visualization.overlay import (
    colorize_segmentation_mask,
    create_delta_impact_overlay,
    create_impact_overlay,
    generate_diff_map,
)


class TestStage5UIAndInference(unittest.TestCase):
    """Arayüz, Çıkarım ve Görselleştirme Test Paketi."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = get_inference_engine()

    def test_01_engine_initialization(self) -> None:
        """1. Çıkarım motorunun başarıyla başlatıldığını ve checkpoint yollarını doğrula."""
        self.assertIsNotNone(self.engine)
        self.assertTrue(self.engine.unet_path.exists(), f"U-Net checkpoint eksik: {self.engine.unet_path}")
        self.assertTrue(self.engine.deeplab_path.exists(), f"DeepLabV3+ checkpoint eksik: {self.engine.deeplab_path}")

    def test_02_model_caching(self) -> None:
        """2. Modellerin belleğe yüklendiğini ve önbelleğin (cache) aynı nesneyi döndürdüğünü doğrula."""
        m1 = self.engine.load_model("U-Net v2")
        m2 = self.engine.load_model("U-Net v2")
        self.assertIs(m1, m2, "U-Net v2 önbellekten gelmedi!")
        self.assertFalse(m1.training, "Model eval modunda olmalıdır!")

        d1 = self.engine.load_model("DeepLabV3+")
        d2 = self.engine.load_model("DeepLabV3+")
        self.assertIs(d1, d2, "DeepLabV3+ önbellekten gelmedi!")
        self.assertFalse(d1.training, "Model eval modunda olmalıdır!")

    def test_03_preprocess_image(self) -> None:
        """3. Görüntü ön işlemenin [1, 3, 512, 512] boyutunda float tensör ürettiğini doğrula."""
        dummy_img = np.random.randint(0, 256, (256, 300, 3), dtype=np.uint8)
        tensor = self.engine.preprocess_image(dummy_img)

        self.assertEqual(tensor.shape, (1, 3, 512, 512))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_04_predict_single_model(self) -> None:
        """4. predict fonksiyonunun [512, 512] uint8 boyutunda maske ürettiğini doğrula."""
        dummy_img = np.zeros((512, 512, 3), dtype=np.uint8)
        pred = self.engine.predict(dummy_img, model_name="DeepLabV3+")

        self.assertEqual(pred.shape, (512, 512))
        self.assertEqual(pred.dtype, np.uint8)
        self.assertTrue((pred >= 0).all() and (pred <= 9).all())

    def test_05_predict_both_models(self) -> None:
        """5. predict_both fonksiyonunun her iki model için maske ürettiğini doğrula."""
        dummy_img = np.zeros((512, 512, 3), dtype=np.uint8)
        p_u, p_d = self.engine.predict_both(dummy_img)

        self.assertEqual(p_u.shape, (512, 512))
        self.assertEqual(p_d.shape, (512, 512))

    def test_06_list_test_samples(self) -> None:
        """6. Test kümesindeki görüntülerin 448 adet olduğunu doğrula."""
        samples = self.engine.list_test_samples()
        self.assertEqual(len(samples), 448, f"448 yerine {len(samples)} örnek bulundu!")

    def test_07_load_test_sample(self) -> None:
        """7. Test kümesinden bir örnek görüntünün ve GT maskesinin hatasız okunduğunu doğrula."""
        samples = self.engine.list_test_samples()
        first_stem = samples[0]
        img, gt = self.engine.load_test_sample(first_stem)

        self.assertEqual(img.shape, (512, 512, 3))
        self.assertIsNotNone(gt)
        self.assertEqual(gt.shape, (512, 512))

    def test_08_colorize_segmentation_mask(self) -> None:
        """8. colorize_segmentation_mask fonksiyonunun [512, 512, 3] RGB harita ürettiğini doğrula."""
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[:100, :] = 5  # Water
        color_mask = colorize_segmentation_mask(mask)

        self.assertEqual(color_mask.shape, (512, 512, 3))
        self.assertEqual(color_mask.dtype, np.uint8)
        # Su rengi doğrulaması (61, 230, 250)
        self.assertEqual(tuple(color_mask[50, 50]), (61, 230, 250))

    def test_09_create_impact_overlay(self) -> None:
        """9. create_impact_overlay fonksiyonunun şeffaf kaplama ürettiğini doğrula."""
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[200:300, 200:300] = 1  # Building flooded

        analyzer = GridAnalyzer(grid_size=8)
        res = analyzer.analyze(mask)
        scorer = ImpactScorer()
        scorer.score_grid(res)

        overlay = create_impact_overlay(img, res, alpha=0.4, show_grid=True, show_labels=True)
        self.assertEqual(overlay.shape, (512, 512, 3))
        self.assertEqual(overlay.dtype, np.uint8)

    def test_10_create_delta_impact_overlay(self) -> None:
        """10. create_delta_impact_overlay fonksiyonunun fark haritası ürettiğini doğrula."""
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        mask_u = np.zeros((512, 512), dtype=np.uint8)
        mask_d = np.zeros((512, 512), dtype=np.uint8)
        mask_d[100:200, 100:200] = 3  # Road flooded in DeepLab

        analyzer = GridAnalyzer(grid_size=4)
        res_u = scorer = ImpactScorer().score_grid(analyzer.analyze(mask_u))
        res_d = ImpactScorer().score_grid(analyzer.analyze(mask_d))

        delta_img = create_delta_impact_overlay(img, res_u, res_d)
        self.assertEqual(delta_img.shape, (512, 512, 3))

    def test_11_invalid_image_inputs(self) -> None:
        """11. Geçersiz girdi tiplerinde veya boyutlarında hata denetimini doğrula."""
        with self.assertRaises(TypeError):
            self.engine.preprocess_image("not an array")

        with self.assertRaises(ValueError):
            # 2 boyutlu gri görüntü verilirse hata
            self.engine.preprocess_image(np.zeros((512, 512), dtype=np.uint8))

    def test_12_invalid_model_name(self) -> None:
        """12. Bilinmeyen model adında ValueError fırlatıldığını doğrula."""
        with self.assertRaises(ValueError):
            self.engine.load_model("ResNet101_Unknown")

    def test_13_get_top_critical_cells(self) -> None:
        """13. get_top_critical_cells fonksiyonunun skora göre azalan sıraladığını doğrula."""
        from src.visualization.ui_components import get_top_critical_cells

        mask = np.zeros((512, 512), dtype=np.uint8)
        # 8x8 ızgarada: her hücre 64x64 piksel
        # Hücre (1, 1): Building-Flooded (ağırlık 0.45)
        mask[64:128, 64:128] = 1
        # Hücre (2, 2): Road-Flooded (ağırlık 0.35)
        mask[128:192, 128:192] = 3
        # Hücre (3, 3): Water (ağırlık 0.20)
        mask[192:256, 192:256] = 5

        analyzer = GridAnalyzer(grid_size=8)
        res = analyzer.analyze(mask)
        scorer = ImpactScorer()
        scorer.score_grid(res)

        top_cells = get_top_critical_cells(res, top_k=3)
        self.assertEqual(len(top_cells), 3)
        # Sıralama: Building-Flooded (0.45) > Road-Flooded (0.35) > Water (0.20)
        self.assertAlmostEqual(top_cells[0].impact_score, 0.45, places=3)
        self.assertAlmostEqual(top_cells[1].impact_score, 0.35, places=3)
        self.assertAlmostEqual(top_cells[2].impact_score, 0.20, places=3)
        self.assertEqual((top_cells[0].row, top_cells[0].col), (1, 1))

    def test_14_render_cell_telemetry_card(self) -> None:
        """14. render_cell_telemetry_card fonksiyonunun geçerli HTML kartı ürettiğini doğrula."""
        from src.visualization.ui_components import render_cell_telemetry_card

        mask = np.ones((512, 512), dtype=np.uint8) * 1  # All building flooded
        analyzer = GridAnalyzer(grid_size=4)
        res = analyzer.analyze(mask)
        ImpactScorer().score_grid(res)

        cell = res.get_cell(0, 0)
        card_html = render_cell_telemetry_card(cell)
        self.assertIn("studio-card", card_html)
        self.assertIn("badge-high", card_html)
        self.assertIn("0.4500", card_html)

    def test_15_create_impact_overlay_with_highlight(self) -> None:
        """15. create_impact_overlay fonksiyonunun highlight_cell ile hatasız çalıştığını doğrula."""
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[64:128, 64:128] = 1

        analyzer = GridAnalyzer(grid_size=8)
        res = analyzer.analyze(mask)
        ImpactScorer().score_grid(res)

        # Highlight cell (1, 1)
        overlay = create_impact_overlay(img, res, highlight_cell=(1, 1))
        self.assertEqual(overlay.shape, (512, 512, 3))
        # Vurgulama çerçevesi piksel kontrolü (cyan: (56, 189, 248))
        self.assertTrue((overlay[:, :, 0] > 0).any() or (overlay[:, :, 2] > 0).any())

    def test_16_get_studio_css(self) -> None:
        """16. get_studio_css fonksiyonunun gerekli CSS sınıflarını içerdiğini doğrula."""
        from src.visualization.ui_components import get_studio_css

        css = get_studio_css()
        self.assertIn("studio-header", css)
        self.assertIn("studio-card", css)
        self.assertIn("#0F172A", css)



if __name__ == "__main__":
    unittest.main()
