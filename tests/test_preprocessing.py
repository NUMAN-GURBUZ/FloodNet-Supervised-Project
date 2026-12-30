r"""Aşama 2: Ön İşleme, Augmentasyon ve Veri Yükleyici Birim Testleri.

Çalıştırma:
    C:\FloodNet_env\Scripts\python.exe -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from src.config import PROJECT_ROOT, SPLITS_DIR, get_dataset_root
from src.data.dataloader import get_dataloaders, verify_batch_transfer
from src.data.dataset import FloodNetDataset
from src.preprocessing.augmentation import (
    denormalize_image,
    get_training_augmentation,
    get_validation_augmentation,
)
from src.preprocessing.preprocessing import (
    compute_class_weights_from_counts,
    extract_patches_512,
    stitch_patches,
)


class TestPreprocessingAndAugmentation(unittest.TestCase):
    def setUp(self):
        self.data_root = get_dataset_root()

    def test_augmentation_preserves_integer_classes(self):
        """Augmentation sonrası maske değerlerinin strictly [0, 9] integer kaldığını doğrula."""
        # Sentetik bir görüntü ve bilinen tüm 0..9 sınıflarını içeren maske oluştur
        h, w = 1000, 1000
        image = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        for i in range(10):
            mask[i * 100:(i + 1) * 100, :] = i

        aug = get_training_augmentation(img_size=(512, 512), crop_mode="resize")
        augmented = aug(image=image, mask=mask)

        aug_img = augmented["image"]
        aug_mask = augmented["mask"]

        # Tensor tip ve boyut kontrolü
        self.assertEqual(aug_img.shape, (3, 512, 512))
        self.assertEqual(aug_mask.shape, (512, 512))
        self.assertEqual(aug_img.dtype, torch.float32)

        # Maske değerlerinin bozulmadan 0..9 aralığında kaldığını doğrula (nearest neighbor kontrolü)
        unique_vals = np.unique(aug_mask.numpy()).tolist()
        for v in unique_vals:
            self.assertIn(v, list(range(10)), f"Maskede yabancı ara piksel değeri oluştu: {v}")

    def test_dataset_splits_and_leakage(self):
        """Train, Val ve Test ayrımlarının korunduğunu ve sızıntı olmadığını doğrula."""
        train_ds = FloodNetDataset(split="train", data_root=self.data_root)
        val_ds = FloodNetDataset(split="val", data_root=self.data_root)
        test_ds = FloodNetDataset(split="test", data_root=self.data_root)

        # Veri seti boyutları
        self.assertEqual(len(train_ds), 1445)
        self.assertEqual(len(val_ds), 450)
        self.assertEqual(len(test_ds), 448)

        # Sızıntı kontrolü (Ortak dosya adı var mı?)
        train_stems = {p[0].stem for p in train_ds.pairs}
        val_stems = {p[0].stem for p in val_ds.pairs}
        test_stems = {p[0].stem for p in test_ds.pairs}

        self.assertEqual(len(train_stems & val_stems), 0, "Train ve Val arasında ortak dosya saptandı!")
        self.assertEqual(len(train_stems & test_stems), 0, "Train ve Test arasında ortak dosya saptandı!")
        self.assertEqual(len(val_stems & test_stems), 0, "Val ve Test arasında ortak dosya saptandı!")

    def test_dataloader_batch_generation(self):
        """DataLoader'ın boş olmayan, doğru tip ve boyutta batch ürettiğini doğrula."""
        loaders = get_dataloaders(
            data_root=self.data_root,
            batch_size=2,
            val_batch_size=2,
            num_workers=0,
            img_size=(512, 512),
        )

        train_loader = loaders["train"]
        images, masks = next(iter(train_loader))

        self.assertEqual(images.shape, (2, 3, 512, 512))
        self.assertEqual(masks.shape, (2, 512, 512))
        self.assertEqual(images.dtype, torch.float32)
        self.assertEqual(masks.dtype, torch.int64)

        # Maske değer kontrolü
        vals = torch.unique(masks).tolist()
        self.assertTrue(all(0 <= v <= 9 for v in vals))

    def test_gpu_transfer_and_vram(self):
        """GPU'ya aktarımın ve VRAM ölçümünün çalıştığını doğrula."""
        loaders = get_dataloaders(
            data_root=self.data_root,
            batch_size=2,
            img_size=(512, 512),
            num_workers=0,
        )
        res = verify_batch_transfer(loaders["train"], device="cuda" if torch.cuda.is_available() else "cpu")

        self.assertEqual(res["batch_size"], 2)
        self.assertEqual(res["image_shape"], [2, 3, 512, 512])
        self.assertEqual(res["mask_shape"], [2, 512, 512])
        self.assertTrue(res["valid_class_range"])

        if torch.cuda.is_available():
            self.assertEqual(res["device"], "cuda")
            self.assertGreater(res["peak_vram_mib"], 0.0)
            # 2 batch 512x512 için VRAM < 2000 MiB olmalı (4 GB VRAM sınırı)
            self.assertLess(res["peak_vram_mib"], 2000.0)

    def test_class_weights_calculation(self):
        """Sınıf ağırlığı hesaplama fonksiyonunun doğruluğunu test et."""
        # 10 sınıflı yapay piksel dağılımı
        counts = {0: 1000, 1: 50, 2: 200, 3: 80, 4: 500, 5: 300, 6: 400, 7: 10, 8: 20, 9: 5000}
        res = compute_class_weights_from_counts(counts, num_classes=10, method="median_frequency")

        weights = res["normalized_weights"]
        self.assertEqual(len(weights), 10)
        # En nadir sınıfın ağırlığı en yüksek olmalı (7: Araç)
        self.assertEqual(np.argmax(weights), 7)
        # En baskın sınıfın ağırlığı en düşük olmalı (9: Çim)
        self.assertEqual(np.argmin(weights), 9)

    def test_extract_and_stitch_patches(self):
        """512x512 yama çıkarma ve birleştirme tutarlılığını test et."""
        canvas = np.zeros((1024, 1024), dtype=np.uint8)
        canvas[200:400, 200:400] = 3  # Yol sınıfı

        patches = extract_patches_512(canvas, patch_size=512, stride=512)
        self.assertEqual(len(patches), 4)

        stitched = stitch_patches(patches, target_shape=(1024, 1024), num_classes=10)
        self.assertTrue(np.array_equal(canvas, stitched))


if __name__ == "__main__":
    unittest.main()
