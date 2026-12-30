"""Veri Ön İşleme ve Sınıf Dengesizliği (Class Imbalance) Modülü.

Bu modül:
1. Gerçek eğitim maskelerinden piksel bazlı sınıf ağırlıklarını hesaplar
   (Median Frequency Balancing, ENet Logaritmik ve Ters Frekans).
2. 4000x3000 boyutundaki büyük hava görüntüleri için 512x512 patch/tile çıkarma
   ve birleştirme (tiling & stitching) fonksiyonlarını sunar.
3. Ön işleme doğrulamaları ve normalizasyon kontrollerini gerçekleştirir.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from src.config import REPORTS_DIR
from src.data.classes import README_CLASS_ORDER


def compute_class_weights_from_counts(
    pixel_counts: dict[int, int],
    num_classes: int = 10,
    method: str = "median_frequency",
    c: float = 1.02,
) -> dict[str, list[float] | dict[int, float]]:
    """Eğitim kümesi piksel sayılarından sınıf ağırlıklarını hesaplar.

    Yöntemler:
    - 'median_frequency': w_c = median(freq) / freq_c
    - 'enet_log': w_c = 1.0 / ln(c + freq_c)
    - 'inverse_freq': w_c = (total_pixels / (num_classes * freq_c))

    Args:
        pixel_counts: {class_id: toplam_piksel_sayısı} sözlüğü.
        num_classes: Toplam sınıf sayısı (varsayılan: 10).
        method: Kullanılacak ağırlıklandırma yöntemi.
        c: ENet logaritmik yöntem için sönümleme sabiti (varsayılan: 1.02).

    Returns:
        Hesaplanan ağırlıklar ve istatistikleri içeren sözlük.
    """
    counts = np.array([pixel_counts.get(i, 0) for i in range(num_classes)], dtype=np.float64)
    total_pixels = counts.sum()
    if total_pixels == 0:
        raise ValueError("Toplam piksel sayısı sıfır olamaz.")

    frequencies = counts / total_pixels

    # Sıfır frekans durumunda bölme hatasını engelle
    safe_freq = np.where(frequencies > 0, frequencies, 1e-6)

    if method == "median_frequency":
        nonzero_freq = frequencies[frequencies > 0]
        median_f = np.median(nonzero_freq) if len(nonzero_freq) > 0 else 1.0
        weights = median_f / safe_freq
    elif method == "enet_log":
        weights = 1.0 / np.log(c + safe_freq)
    elif method == "inverse_freq":
        weights = 1.0 / (num_classes * safe_freq)
    else:
        raise ValueError(f"Bilinmeyen yöntem: {method}")

    # Ortalama ağırlığı 1.0 olacak şekilde normalize et (eğitim stabilitesi için)
    normalized_weights = weights / np.mean(weights)

    return {
        "method": method,
        "raw_weights": weights.tolist(),
        "normalized_weights": normalized_weights.tolist(),
        "class_weights_dict": {i: float(normalized_weights[i]) for i in range(num_classes)},
    }


def save_calculated_weights(
    train_pixel_counts: dict[int, int],
    out_path: Path | None = None,
) -> Path:
    """Tüm ağırlıklandırma yöntemlerini hesaplayıp JSON olarak kaydeder."""
    if out_path is None:
        out_path = REPORTS_DIR / "class_weights.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "classes": list(README_CLASS_ORDER),
        "pixel_counts": {int(k): int(v) for k, v in train_pixel_counts.items()},
        "methods": {
            "median_frequency": compute_class_weights_from_counts(train_pixel_counts, method="median_frequency"),
            "enet_log": compute_class_weights_from_counts(train_pixel_counts, method="enet_log"),
            "inverse_frequency": compute_class_weights_from_counts(train_pixel_counts, method="inverse_freq"),
        }
    }

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def extract_patches_512(
    image: np.ndarray,
    patch_size: int = 512,
    stride: int = 512,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Büyük bir görüntüden (örn: 4000x3000) 512x512 yamalar (patches) çıkarır.

    Args:
        image: Giriş görüntüsü [H, W, C] veya maske [H, W].
        patch_size: Yama kenar uzunluğu (varsayılan: 512).
        stride: Adım aralığı (512: örtüşmesiz, <512: örtüşmeli).

    Returns:
        List[(patch_array, (y1, y2, x1, x2))]
    """
    h, w = image.shape[:2]
    patches = []

    y_steps = list(range(0, h - patch_size + 1, stride))
    if y_steps[-1] + patch_size < h:
        y_steps.append(h - patch_size)

    x_steps = list(range(0, w - patch_size + 1, stride))
    if x_steps[-1] + patch_size < w:
        x_steps.append(w - patch_size)

    for y in y_steps:
        for x in x_steps:
            patch = image[y:y + patch_size, x:x + patch_size]
            patches.append((patch, (y, y + patch_size, x, x + patch_size)))

    return patches


def stitch_patches(
    patches_with_coords: list[tuple[np.ndarray, tuple[int, int, int, int]]],
    target_shape: tuple[int, int],
    num_classes: int = 10,
) -> np.ndarray:
    """Yama bazlı tahminleri tam boyutlu maskeye geri birleştirir."""
    h, w = target_shape[:2]
    vote_canvas = np.zeros((h, w, num_classes), dtype=np.float32)

    for patch, (y1, y2, x1, x2) in patches_with_coords:
        if patch.ndim == 2:  # Sınıf ID maskesi
            for c in range(num_classes):
                vote_canvas[y1:y2, x1:x2, c] += (patch == c).astype(np.float32)
        elif patch.ndim == 3:  # Olasılık/Logit haritası [H, W, C]
            vote_canvas[y1:y2, x1:x2] += patch

    return np.argmax(vote_canvas, axis=-1).astype(np.uint8)
