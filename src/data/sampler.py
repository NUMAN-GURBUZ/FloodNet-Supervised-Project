"""Sınıf Duyarlı Örnekleyici (Class-Aware Sampler) — FloodNet Supervised v1.0.

Bu modül:
- Nadir sel sınıflarını (Building-Flooded ve Road-Flooded) içeren görüntüleri tespit eder.
- Eğitim kümesindeki dengesizliği gidermek amacıyla 'WeightedRandomSampler' oluşturur.
- Sel sınıflarına sahip görüntülere kontrollü ağırlık artışı (oversampling) uygulayarak,
  eğitim sırasında neredeyse her batch'te sel pikseli bulunmasını sağlar.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence

import torch
from torch.utils.data import WeightedRandomSampler

from src.config import REPORTS_DIR


def compute_sample_weights(
    pairs: Sequence[tuple[Path, Path]],
    class_pixels_csv: Path | str | None = None,
    flood_weight: float = 4.0,
    dual_flood_weight: float = 6.0,
    normal_weight: float = 1.0,
) -> torch.Tensor:
    """Verilen veri çiftleri için sınıf duyarlı örnekleme ağırlıklarını hesaplar.

    Args:
        pairs: [(img_path, mask_path), ...] listesi.
        class_pixels_csv: 'per_image_class_pixels.csv' yolu.
        flood_weight: Tek sel sınıfı (bina veya yol) içeren görüntülerin ağırlık katsayısı.
        dual_flood_weight: Hem su basmış bina hem de su basmış yol içeren görüntü katsayısı.
        normal_weight: Sel içermeyen standart görüntü katsayısı.

    Returns:
        torch.Tensor: Her bir örnek için örnekleme ağırlığı [N].
    """
    csv_path = Path(class_pixels_csv) if class_pixels_csv else REPORTS_DIR / "per_image_class_pixels.csv"

    # 1. CSV'den dosya bazlı sel piksellerini haritala
    flood_info_map = {}
    if csv_path.exists():
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_name = Path(row["image"]).name
                v1_building_flooded = int(row.get("v1", 0))
                v3_road_flooded = int(row.get("v3", 0))
                flood_info_map[img_name] = {
                    "has_bld_flood": v1_building_flooded > 0,
                    "has_road_flood": v3_road_flooded > 0,
                    "v1_pixels": v1_building_flooded,
                    "v3_pixels": v3_road_flooded,
                }

    weights = []
    flood_count = 0
    dual_flood_count = 0

    for img_p, _ in pairs:
        name = img_p.name
        info = flood_info_map.get(name, {})
        has_bld = info.get("has_bld_flood", False)
        has_road = info.get("has_road_flood", False)

        if has_bld and has_road:
            w = dual_flood_weight
            dual_flood_count += 1
            flood_count += 1
        elif has_bld or has_road:
            w = flood_weight
            flood_count += 1
        else:
            w = normal_weight

        weights.append(w)

    print(
        f"[ClassAwareSampler] Toplam: {len(pairs)} görüntü | "
        f"Sel İçerenler: {flood_count} (Çift Sel: {dual_flood_count}) | "
        f"Ağırlıklar: Normal={normal_weight}, Sel={flood_weight}, Çift={dual_flood_weight}"
    )

    return torch.tensor(weights, dtype=torch.double)


def get_class_aware_sampler(
    dataset,
    class_pixels_csv: Path | str | None = None,
    flood_weight: float = 4.0,
    dual_flood_weight: float = 6.0,
) -> WeightedRandomSampler:
    """Dataset nesnesinden WeightedRandomSampler üretir."""
    weights = compute_sample_weights(
        pairs=dataset.pairs,
        class_pixels_csv=class_pixels_csv,
        flood_weight=flood_weight,
        dual_flood_weight=dual_flood_weight,
    )
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )
    return sampler
