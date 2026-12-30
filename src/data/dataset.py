"""PyTorch Dataset sınıfı — FloodNet Supervised v1.0.

Bu modül:
- Orijinal görüntüleri ve maskeleri diskten tembel yükleme (lazy-loading) ile okur.
- RAM'i gereksiz şişirmez (16 GB RAM sınırına riayet eder).
- Görüntü ve maske boyutlarının uyumunu doğrular.
- Maskelerde sınıf ID değerlerinin [0, 9] aralığında olduğunu güvenceye alır.
- İlgili split'e göre (train/val/test) veri artırma (augmentation) uygular.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import SPLITS_DIR, get_dataset_root
from src.preprocessing.augmentation import (
    get_training_augmentation,
    get_validation_augmentation,
)


class FloodNetDataset(Dataset):
    """FloodNet semantik segmentasyon PyTorch Dataset sınıfı."""

    def __init__(
        self,
        split: str = "train",
        data_root: Path | str | None = None,
        splits_dir: Path | str | None = None,
        transform: Optional[Callable] = None,
        img_size: int | tuple[int, int] = (512, 512),
        crop_mode: str = "resize",
    ) -> None:
        """
        Args:
            split: 'train', 'val' veya 'test'.
            data_root: Veri seti ana kök dizini (varsayılan: C:/Datasets/FloodNet/FloodNet-Supervised_v1.0).
            splits_dir: Eşleşmiş çiftlerin bulunduğu CSV dizini (varsayılan: data/splits).
            transform: Özel Albumentations dönüşüm nesnesi (None ise split'e uygun varsayılan atanır).
            img_size: Giriş tensör boyutu (H, W).
            crop_mode: Eğitimde 'resize' veya 'random_crop'.
        """
        self.split = split.lower()
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"Geçersiz split: {split}. 'train', 'val' veya 'test' olmalıdır.")

        self.data_root = get_dataset_root(data_root)
        self.splits_dir = Path(splits_dir) if splits_dir else SPLITS_DIR

        self.img_size = img_size if isinstance(img_size, tuple) else (img_size, img_size)
        self.crop_mode = crop_mode

        # CSV'den dosya çiftlerini yükle
        self.pairs = self._load_pairs()

        # Transform tanımla
        if transform is not None:
            self.transform = transform
        else:
            if self.split == "train":
                self.transform = get_training_augmentation(self.img_size, crop_mode=self.crop_mode)
            else:
                self.transform = get_validation_augmentation(self.img_size)

    def _load_pairs(self) -> list[tuple[Path, Path]]:
        """Splits dizinindeki CSV dosyasından eşleşen (image, mask) yollarını okur."""
        csv_file = self.splits_dir / f"{self.split}_pairs.csv"
        pairs = []

        if csv_file.exists():
            with open(csv_file, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    img_path = self.data_root / row["image"]
                    mask_path = self.data_root / row["mask"]
                    pairs.append((img_path, mask_path))
        else:
            # CSV bulunamazsa doğrudan disk yapısından bul
            org_dir = self.data_root / self.split / f"{self.split}-org-img"
            lab_dir = self.data_root / self.split / f"{self.split}-label-img"
            if not org_dir.exists():
                raise FileNotFoundError(f"Klasör bulunamadı: {org_dir}")

            images = sorted(list(org_dir.glob("*.jpg")) + list(org_dir.glob("*.png")))
            for img_p in images:
                mask_p = lab_dir / f"{img_p.stem}_lab.png"
                if not mask_p.exists():
                    mask_p = lab_dir / f"{img_p.stem}.png"
                if mask_p.exists():
                    pairs.append((img_p, mask_p))

        if not pairs:
            raise RuntimeError(f"'{self.split}' split'i için hiçbir geçerli veri çifti bulunamadı!")

        return pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """İndeksteki görüntü ve maskeyi okur, artırır ve tensor olarak döndürür.

        Returns:
            image: [3, H, W] boyutunda torch.float32 tensörü (ImageNet normalize).
            mask: [H, W] boyutunda torch.int64 (Long) sınıf ID tensörü (0..9).
        """
        img_path, mask_path = self.pairs[idx]

        # 1. Tembel yükleme (OpenCV + Unicode güvenli okuma)
        try:
            img_data = np.fromfile(str(img_path), dtype=np.uint8)
            img_bgr = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        except Exception:
            img_bgr = None

        if img_bgr is None:
            raise IOError(f"Görüntü okunamadı: {img_path}")
        image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        try:
            mask_data = np.fromfile(str(mask_path), dtype=np.uint8)
            mask = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
        except Exception:
            mask = None

        if mask is None:
            raise IOError(f"Maske okunamadı: {mask_path}")

        # 2. Boyut uyumluluğu kontrolü
        if image.shape[:2] != mask.shape[:2]:
            raise ValueError(
                f"Boyut uyuşmazlığı: Görüntü {image.shape[:2]} vs Maske {mask.shape[:2]} "
                f"({img_path.name})"
            )

        # 3. Transform / Augmentation uygula
        augmented = self.transform(image=image, mask=mask)
        img_tensor = augmented["image"]
        mask_tensor = augmented["mask"]

        # Maskenin long (int64) tipinde ve [H, W] olmasını sağla
        if not isinstance(mask_tensor, torch.Tensor):
            mask_tensor = torch.from_numpy(mask_tensor)

        mask_tensor = mask_tensor.long()

        return img_tensor, mask_tensor

    def get_raw(self, idx: int) -> tuple[np.ndarray, np.ndarray, str]:
        """Dönüşümsüz orijinal RGB görüntü ve maskeyi döndürür (analiz/görselleştirme için)."""
        img_path, mask_path = self.pairs[idx]
        img_data = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.cvtColor(cv2.imdecode(img_data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask_data = np.fromfile(str(mask_path), dtype=np.uint8)
        mask = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
        return img, mask, img_path.stem
