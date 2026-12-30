"""Eğitim Batch Örneklerini Görselleştirme ve Sınıf Ağırlıkları Üretici.

Bu script:
1. `reports/dataset_stats.json` dosyasından eğitim kümesi piksel dağılımını okuyarak
   Median Frequency, ENet Logaritmik ve Inverse Frequency sınıf ağırlıklarını
   `reports/class_weights.json` içine kaydeder.
2. Eğitim DataLoader'ından bir batch (örn. batch_size=4, 512x512) çeker.
3. Görüntüleri denormalize eder, maskeleri renklendirir ve görselleştirir.
4. Çıktıyı `results/figures/batch_sample.png` olarak kaydeder.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from src.config import FIGURES_DIR, REPORTS_DIR
from src.data.classes import VIS_PALETTE, UNKNOWN_COLOR, class_name
from src.data.dataloader import get_dataloaders
from src.preprocessing.augmentation import denormalize_image
from src.preprocessing.preprocessing import save_calculated_weights


def colorize_mask(mask_2d: np.ndarray) -> np.ndarray:
    """[H, W] int sınıf maskesini [H, W, 3] RGB renklendirilmiş maskeye çevirir."""
    h, w = mask_2d.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for c_id, color in VIS_PALETTE.items():
        color_mask[mask_2d == c_id] = color
    return color_mask


def generate_batch_visualization(
    out_path: Path = FIGURES_DIR / "batch_sample.png",
    batch_size: int = 4,
    img_size: int = 512,
) -> Path:
    """Eğitim DataLoader'ından bir batch çekip görselleştirir."""
    loaders = get_dataloaders(batch_size=batch_size, img_size=img_size, num_workers=0)
    train_loader = loaders["train"]

    images, masks = next(iter(train_loader))
    b = images.shape[0]

    fig, axes = plt.subplots(b, 3, figsize=(14, 4.2 * b), squeeze=False)
    seen_classes: set[int] = set()

    for i in range(b):
        img_np = denormalize_image(images[i])
        mask_np = masks[i].cpu().numpy().astype(np.uint8)

        color_mask = colorize_mask(mask_np)
        overlay = (0.55 * img_np + 0.45 * color_mask).astype(np.uint8)

        seen_classes.update(np.unique(mask_np).tolist())

        # Sütun 1: Görüntü
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f"Örnek {i+1} — Artırılmış Görüntü (512x512)", fontsize=10)
        axes[i, 0].axis("off")

        # Sütun 2: Renkli Maske
        axes[i, 1].imshow(color_mask)
        axes[i, 1].set_title(f"Örnek {i+1} — Zemin Gerçeği (Ground Truth Mask)", fontsize=10)
        axes[i, 1].axis("off")

        # Sütun 3: Bindirme
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title(f"Örnek {i+1} — Görüntü + Maske Bindirme", fontsize=10)
        axes[i, 2].axis("off")

    # Alt kısma sınıf lejantı ekle
    legend_elements = [
        Patch(
            facecolor=np.array(VIS_PALETTE.get(c, UNKNOWN_COLOR)) / 255.0,
            edgecolor="black",
            label=f"{c}: {class_name(c)}",
        )
        for c in sorted(seen_classes)
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=min(5, len(legend_elements)),
        fontsize=10,
        frameon=True,
    )

    fig.suptitle("FloodNet Eğitim Kümesi — Örnek Batch Ön İşleme ve Artırma Görselleştirmesi", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Örnek batch görseli kaydedildi: {out_path}")
    return out_path


def run_class_weights_generation() -> Path:
    """Gerçek piksel dağılımından sınıf ağırlıklarını hesaplar."""
    stats_file = REPORTS_DIR / "dataset_stats.json"
    if not stats_file.exists():
        raise FileNotFoundError(f"dataset_stats.json bulunamadı: {stats_file}")

    with open(stats_file, encoding="utf-8") as f:
        data = json.load(f)

    train_pixel_counts = data["splits"]["train"]["pixel_counts"]
    # String key'leri int'e dönüştür
    counts_dict = {int(k): int(v) for k, v in train_pixel_counts.items()}

    out = save_calculated_weights(counts_dict)
    print(f"Sınıf ağırlıkları kaydedildi: {out}")
    return out


def main():
    weights_path = run_class_weights_generation()
    batch_img_path = generate_batch_visualization()
    print("İşlem tamamlandı.")


if __name__ == "__main__":
    main()
