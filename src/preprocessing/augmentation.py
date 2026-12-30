"""Data Augmentation modülü — FloodNet Semantik Segmentasyon.

Bu modül, hava görüntüleri ve piksel bazlı etiket maskeleri için eş zamanlı
ve geometrik açıdan tutarlı veri artırma (augmentation) işlemlerini yürütür.

Önemli Kurallar:
1. Görüntü ve maske AYNI geometrik dönüşümlere (çevirme, döndürme, kırpma) tabi tutulur.
2. Maskeler KESİNLİKLE en yakın komşu (nearest-neighbor) interpolasyonuyla işlenir.
   Bilinear/bicubic interpolasyon uygulanmaz; 0-9 sınıf ID değerleri korunur.
3. Fotometrik dönüşümler (parlaklık, kontrast, hafif renk değişimleri) YALNIZCA
   görüntüye uygulanır, maske piksellerini değiştirmez.
4. Validation ve test kümelerine rastgele artırma uygulanmaz (deterministik boyutlandırma ve normalizasyon).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False

# ImageNet standart ortalama ve standart sapma değerleri (RGB)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_training_augmentation(
    img_size: int | tuple[int, int] = (512, 512),
    crop_mode: str = "resize",
) -> A.Compose:
    """Eğitim kümesi için veri artırma pipeline'ı oluşturur.

    Args:
        img_size: Hedef (yükseklik, genişlik) veya tek kare boyut.
        crop_mode: 'resize' (doğrudan boyutlandırma) veya 'random_crop' (büyük görüntüden 512x512 kırpma).

    Returns:
        albumentations.Compose pipeline nesnesi.
    """
    if isinstance(img_size, int):
        h, w = img_size, img_size
    else:
        h, w = img_size

    transforms = []

    # 1. Geometrik boyutlandırma / kırpma (Maske için KESİNLİKLE NEAREST)
    if crop_mode == "random_crop":
        # 4000x3000 orijinal boyuttan rastgele 512x512 kesit
        transforms.append(A.RandomCrop(height=h, width=w, p=1.0))
    else:
        # Standart 512x512 boyutlandırma (görüntü bilinear, maske nearest)
        transforms.append(A.Resize(height=h, width=w, interpolation=cv2.INTER_LINEAR, p=1.0))

    # 2. Geometrik Artırmalar (Hava görüntüleri için 4 yönlü izotropik simetri)
    transforms.extend([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ])

    # 3. Kontrollü Fotometrik Artırmalar (Yalnızca görüntü piksellerine, su/çim tonunu bozmayacak ölçüde)
    transforms.extend([
        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.4
        ),
        A.HueSaturationValue(
            hue_shift_limit=8,
            sat_shift_limit=15,
            val_shift_limit=10,
            p=0.3
        ),
    ])

    # 4. Normalizasyon ve PyTorch Tensor formatına dönüştürme
    transforms.extend([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0, p=1.0),
        ToTensorV2(transpose_mask=False),
    ])

    return A.Compose(transforms)


def get_validation_augmentation(
    img_size: int | tuple[int, int] = (512, 512),
) -> A.Compose:
    """Validation ve test kümeleri için deterministik pipeline oluşturur.
    Hiçbir rastgele artırma uygulanmaz.

    Args:
        img_size: Hedef (yükseklik, genişlik).

    Returns:
        albumentations.Compose pipeline nesnesi.
    """
    if isinstance(img_size, int):
        h, w = img_size, img_size
    else:
        h, w = img_size

    transforms = [
        # Maske için NEAREST interpolation
        A.Resize(height=h, width=w, interpolation=cv2.INTER_LINEAR, p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0, p=1.0),
        ToTensorV2(transpose_mask=False),
    ]

    return A.Compose(transforms)


def denormalize_image(
    tensor: torch.Tensor | np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Normalize edilmiş tensorü [0, 255] aralığında RGB uint8 numpy dizisine çevirir."""
    if isinstance(tensor, torch.Tensor):
        # [C, H, W] -> [H, W, C]
        arr = tensor.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
    else:
        arr = tensor.copy()
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))

    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    arr = (arr * std + mean) * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)
