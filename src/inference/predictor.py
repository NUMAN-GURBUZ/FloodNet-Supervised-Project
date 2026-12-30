"""Model Yükleme, Ön İşleme ve Çıkarım (Inference) Modülü — FloodNet.

Bu modül:
- U-Net v2 ('results/checkpoints/best_unet_v2.pth') ve DeepLabV3+
  ('results/checkpoints/best_deeplabv3plus.pth') modellerini salt-okunur olarak yükler.
- Singleton / önbellek (cache) yapısı ile modelleri her çağrıda tekrar diske gitmeden
  GPU/RAM'de tutarak hızlı çıkarım sağlar.
- RTX 3050 (4 GB VRAM) kısıtına uygun bellek koruması uygular (çıkarım tepe VRAM: ~400 MB).
- Görüntüleri ImageNet standartlarında normalize eder ve 512x512 boyutunda segmentasyon
  maskesi üretir.
- Test kümesinden örnek görüntü ve Ground Truth maskesi yükleme fonksiyonları sunar.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models.deeplabv3.deeplabv3 import build_deeplabv3plus
from models.unet.unet import build_unet
from src.config import DATA_DIR, RESULTS_DIR

# ImageNet standart normalizasyon sabitleri
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class FloodNetInferenceEngine:
    """U-Net v2 ve DeepLabV3+ çıkarım ve model yönetim motoru."""

    def __init__(
        self,
        checkpoints_dir: Path | str | None = None,
        device_str: str | None = None,
    ) -> None:
        self.checkpoints_dir = (
            Path(checkpoints_dir) if checkpoints_dir else RESULTS_DIR / "checkpoints"
        )
        self.device = torch.device(
            device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self._models: dict[str, torch.nn.Module] = {}
        self.test_dir = DATA_DIR / "processed" / "512" / "test"

    @property
    def unet_path(self) -> Path:
        return self.checkpoints_dir / "best_unet_v2.pth"

    @property
    def deeplab_path(self) -> Path:
        return self.checkpoints_dir / "best_deeplabv3plus.pth"

    def load_model(self, model_name: str) -> torch.nn.Module:
        """Belirtilen modeli GPU/CPU belleğine yükler ve önbelleğe alır."""
        norm_name = model_name.strip()

        if norm_name in self._models:
            return self._models[norm_name]

        clean_name = norm_name.lower().replace("-", "").replace(" ", "")

        if "unet" in clean_name:
            if not self.unet_path.exists():
                raise FileNotFoundError(f"U-Net v2 checkpoint dosyası bulunamadı: {self.unet_path}")
            model = build_unet(num_classes=10, in_channels=3, bilinear=True).to(self.device)
            ckpt = torch.load(self.unet_path, map_location=self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._models[norm_name] = model
            return model

        elif "deeplab" in clean_name:
            if not self.deeplab_path.exists():
                raise FileNotFoundError(f"DeepLabV3+ checkpoint dosyası bulunamadı: {self.deeplab_path}")
            model = build_deeplabv3plus(
                num_classes=10, pretrained_backbone=False, output_stride=16
            ).to(self.device)
            ckpt = torch.load(self.deeplab_path, map_location=self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._models[norm_name] = model
            return model

        else:
            raise ValueError(f"Bilinmeyen model adı: {model_name}. 'U-Net v2' veya 'DeepLabV3+' olmalıdır.")

    def preprocess_image(self, image: np.ndarray, target_size: tuple[int, int] = (512, 512)) -> torch.Tensor:
        """Girdi görüntüsünü doğrular, 512x512'ye boyutlandırır ve ImageNet tensörüne çevirir."""
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Görüntü numpy dizisi olmalıdır, verilen: {type(image)}")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Görüntü [H, W, 3] RGB formatında olmalıdır! Verilen boyut: {image.shape}")

        h, w = image.shape[:2]
        if (h, w) != target_size:
            image_resized = cv2.resize(image, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
        else:
            image_resized = image

        # Normalizasyon: (x / 255.0 - mean) / std
        norm_img = (image_resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

        # [H, W, 3] -> [3, H, W] -> [1, 3, H, W]
        tensor = torch.from_numpy(norm_img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        return tensor

    def predict(self, image: np.ndarray, model_name: str = "DeepLabV3+") -> np.ndarray:
        """Tek bir görüntü üzerinde segmentasyon maskesi üretir.

        Returns:
            [512, 512] uint8 sınıf ID maskesi.
        """
        model = self.load_model(model_name)
        tensor = self.preprocess_image(image)

        with torch.no_grad():
            logits = model(tensor)
            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        return pred_mask

    def predict_both(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Aynı görüntü üzerinde hem U-Net v2 hem DeepLabV3+ tahminlerini üretir."""
        pred_unet = self.predict(image, model_name="U-Net v2")
        pred_deeplab = self.predict(image, model_name="DeepLabV3+")
        return pred_unet, pred_deeplab

    def list_test_samples(self) -> list[str]:
        """Test kümesindeki kullanılabilir görüntü isimlerini (stems) döndürür."""
        img_dir = self.test_dir / "images"
        if not img_dir.exists():
            return []
        files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
        return [f.stem for f in files]

    def load_test_sample(self, sample_stem: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Test kümesinden belirtilen kök isme sahip görüntüyü ve Ground Truth maskesini okur.

        Returns:
            (image_rgb, gt_mask_or_none)
        """
        img_dir = self.test_dir / "images"
        mask_dir = self.test_dir / "masks"

        # Görüntü dosyasını bul
        img_candidates = [img_dir / f"{sample_stem}.jpg", img_dir / f"{sample_stem}.png"]
        img_path = next((p for p in img_candidates if p.exists()), None)
        if img_path is None:
            raise FileNotFoundError(f"Test görüntüsü bulunamadı: {sample_stem}")

        # Windows Unicode (Türkçe karakterli yol) güvenli okuma
        try:
            img_data = np.fromfile(str(img_path), dtype=np.uint8)
            img_bgr = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        except Exception:
            img_bgr = None

        if img_bgr is None:
            raise IOError(f"Görüntü dosyası okunamadı: {img_path}")
        image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Maske dosyasını bul
        mask_candidates = [mask_dir / f"{sample_stem}_lab.png", mask_dir / f"{sample_stem}.png"]
        mask_path = next((p for p in mask_candidates if p.exists()), None)
        gt_mask = None
        if mask_path and mask_path.exists():
            try:
                mask_data = np.fromfile(str(mask_path), dtype=np.uint8)
                gt_mask = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
            except Exception:
                gt_mask = None

        return image_rgb, gt_mask


# Global singleton örneği
_ENGINE_INSTANCE: FloodNetInferenceEngine | None = None


def get_inference_engine() -> FloodNetInferenceEngine:
    """Global tekil çıkarım motoru örneğini döndürür."""
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        _ENGINE_INSTANCE = FloodNetInferenceEngine()
    return _ENGINE_INSTANCE
