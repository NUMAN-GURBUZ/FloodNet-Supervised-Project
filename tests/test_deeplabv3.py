"""DeepLabV3+ Mimari ve Fonksiyonel Birim Testleri."""
import unittest
import torch
import torch.nn as nn

from models.deeplabv3.deeplabv3 import (
    DeepLabV3Plus,
    ASPP,
    build_deeplabv3plus,
    count_parameters,
)


class TestDeepLabV3Plus(unittest.TestCase):
    """DeepLabV3+ mimarisi, tensör boyutları ve gradyan akışı testleri."""

    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_deeplabv3plus(
            num_classes=10,
            pretrained_backbone=False,
            output_stride=16,
        ).to(self.device)
        self.model.eval()

    def test_output_tensor_shape(self):
        """Girdi [B, 3, 512, 512] -> Çıktı [B, 10, 512, 512] olmalı."""
        x = torch.randn(2, 3, 512, 512, device=self.device)
        with torch.no_grad():
            out = self.model(x)
        self.assertEqual(out.shape, (2, 10, 512, 512))

    def test_aspp_output_shape(self):
        """ASPP modülü 2048 kanallı girdiyi 256 kanala dönüştürmeli."""
        aspp = ASPP(in_channels=2048, atrous_rates=(6, 12, 18), out_channels=256).to(self.device)
        x = torch.randn(2, 2048, 32, 32, device=self.device)
        out = aspp(x)
        self.assertEqual(out.shape, (2, 256, 32, 32))

    def test_arbitrary_image_size(self):
        """Farklı girdi boyutlarında (örn. 256x256) çıkış boyutu girişle eşleşmeli."""
        x = torch.randn(1, 3, 256, 256, device=self.device)
        with torch.no_grad():
            out = self.model(x)
        self.assertEqual(out.shape, (1, 10, 256, 256))

    def test_gradient_flow_backward(self):
        """Forward + Backward pass sırasında gradyanların sorunsuz aktığını doğrula."""
        model = build_deeplabv3plus(num_classes=10, pretrained_backbone=False).to(self.device)
        model.train()
        x = torch.randn(2, 3, 128, 128, device=self.device)
        target = torch.randint(0, 10, (2, 128, 128), dtype=torch.long, device=self.device)

        out = model(x)
        criterion = nn.CrossEntropyLoss()
        loss = criterion(out, target)
        loss.backward()

        # Stem ve Decoder gradyanlarını kontrol et
        self.assertIsNotNone(model.stem[0].weight.grad)
        self.assertIsNotNone(model.decoder.classifier[-1].weight.grad)
        self.assertFalse(torch.isnan(loss))

    def test_parameter_counts(self):
        """Parametre sayım fonksiyonu doğru çalışmalı ve mantıklı aralıkta olmalı."""
        counts = count_parameters(self.model)
        self.assertIn("total", counts)
        self.assertIn("trainable", counts)
        self.assertIn("backbone", counts)
        self.assertIn("aspp_decoder_head", counts)
        # ResNet-50 ~23.5M + ASPP & Decoder ~16.5M = ~40M parametre
        self.assertGreater(counts["total"], 30_000_000)
        self.assertLess(counts["total"], 50_000_000)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA mevcut değil")
    def test_cuda_and_amp_forward(self):
        """RTX 3050 üzerinde FP16 AMP ile forward pass ve bellek tüketimi kontrolü."""
        device = torch.device("cuda")
        model = self.model.to(device)
        x = torch.randn(2, 3, 512, 512, device=device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                out = model(x)

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        self.assertEqual(out.shape, (2, 10, 512, 512))
        # 4 GB VRAM kısıtında tek batch forward geçişi 1.5 GB'ın çok altında olmalı
        self.assertLess(peak_vram_mb, 1500)
        print(f"\n[DeepLabV3+ CUDA AMP Test] Peak VRAM: {peak_vram_mb:.1f} MB")


if __name__ == "__main__":
    unittest.main()
