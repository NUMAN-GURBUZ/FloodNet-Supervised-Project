r"""Aşama 3: U-Net Mimarisi, Kayıp Fonksiyonları ve Metrik Birim Testleri.

Çalıştırma:
    C:\FloodNet_env\Scripts\python.exe -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import unittest
import numpy as np
import torch

from models.unet.unet import UNet, build_unet
from src.training.losses import CombinedLoss, MultiClassDiceLoss, get_default_class_weights
from src.training.metrics import SegmentationMetrics


class TestUNetArchitecture(unittest.TestCase):
    def test_unet_output_shape_and_parameters(self):
        """U-Net çıkış tensör boyutlarını ve parametre sayısını doğrula."""
        model = build_unet(in_channels=3, num_classes=10, init_features=32, bilinear=True)
        params = model.count_parameters()

        # ~4.32 milyon parametre kontrolü (bilinear upsampling ile optimize)
        self.assertGreater(params, 3_500_000)
        self.assertLess(params, 6_000_000)

        # Forward pass kontrolü
        x = torch.randn(2, 3, 512, 512)
        out = model(x)
        self.assertEqual(out.shape, (2, 10, 512, 512), "U-Net çıkış tensör boyutu hatalı!")

    def test_unet_backward_and_gradients(self):
        """U-Net geriye yayılımının çalıştığını ve gradyanların hesaplandığını doğrula."""
        model = build_unet(in_channels=3, num_classes=10, init_features=16)
        x = torch.randn(2, 3, 128, 128)
        y = torch.randint(0, 10, (2, 128, 128))

        criterion = CombinedLoss()
        logits = model(x)
        loss, details = criterion(logits, y)

        loss.backward()

        self.assertFalse(torch.isnan(loss))
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                self.assertFalse(torch.isnan(p.grad).any())

    def test_dice_and_combined_loss(self):
        """MultiClassDiceLoss ve CombinedLoss fonksiyonlarını doğrula."""
        logits = torch.randn(2, 10, 64, 64)
        targets = torch.randint(0, 10, (2, 64, 64))

        dice_fn = MultiClassDiceLoss()
        d_loss = dice_fn(logits, targets)
        self.assertGreaterEqual(d_loss.item(), 0.0)

        weights = get_default_class_weights()
        self.assertEqual(weights.shape[0], 10)

        comb_fn = CombinedLoss(weights=weights)
        total_loss, details = comb_fn(logits, targets)

        self.assertIn("loss_total", details)
        self.assertIn("loss_ce", details)
        self.assertIn("loss_dice", details)
        self.assertGreater(total_loss.item(), 0.0)

    def test_metrics_computation(self):
        """SegmentationMetrics sınıfının mIoU ve per-class metrik hesaplarını test et."""
        tracker = SegmentationMetrics(num_classes=10)

        # Mükemmel tahmin durumu (tahmin == gerçek)
        targets = np.random.randint(0, 10, (2, 64, 64))
        preds = targets.copy()

        tracker.update(preds, targets)
        res = tracker.compute()

        self.assertAlmostEqual(res["overall_accuracy"], 1.0, places=4)
        self.assertAlmostEqual(res["mIoU"], 1.0, places=4)
        self.assertAlmostEqual(res["mDice"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
