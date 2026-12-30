"""U-Net Değerlendirme ve Test Görselleştirme — FloodNet.

Bu modül:
1. 'results/checkpoints/best_unet.pth' ağırlıklarını yükler.
2. Ayrılmış Test Kümesinde (448 görüntü) tam değerlendirme yapar (mIoU, mDice, Sınıf IoU).
3. En az 10 test görüntüsü için:
   - Orijinal Görüntü
   - Gerçek Etiket Maskesi (Ground Truth)
   - U-Net Tahmin Maskesi
   - Tahmin ve Gerçek Maske Karşılaştırma / Hata Haritası
   panellerini çizerek 'results/figures/unet_test_predictions.png' olarak kaydeder.
4. Özellikle Building-Flooded, Road-Flooded ve Water sınıflarının tespit başarısını analiz eder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch
from tqdm import tqdm

from models.unet.unet import build_unet
from src.config import FIGURES_DIR, REPORTS_DIR, RESULTS_DIR
from src.data.classes import VIS_PALETTE, UNKNOWN_COLOR, class_name
from src.data.dataloader import get_dataloaders
from src.preprocessing.augmentation import denormalize_image
from src.training.metrics import SegmentationMetrics


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """[H, W] int maskesini [H, W, 3] RGB renklendirilmiş maskeye çevirir."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for c_id, color in VIS_PALETTE.items():
        color_mask[mask == c_id] = color
    return color_mask


def generate_diff_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Doğru tahminleri gri, hatalı pikselleri kırmızı tonunda gösteren hata haritası."""
    diff = np.zeros((*pred.shape, 3), dtype=np.uint8)
    correct = (pred == target)
    diff[correct] = (100, 100, 100)       # Doğru pikseller nötr gri
    diff[~correct] = (230, 40, 40)        # Hatalı pikseller parlak kırmızı
    return diff


def evaluate_and_visualize(
    checkpoint_path: Path = RESULTS_DIR / "checkpoints" / "best_unet.pth",
    out_figure: Path = FIGURES_DIR / "unet_test_predictions.png",
    out_json: Path = REPORTS_DIR / "unet_test_results.json",
    num_visual_samples: int = 10,
    batch_size: int = 2,
    device_str: str = "cuda",
) -> dict:
    """Test kümesinde değerlendirme yapar ve görsel panelleri üretir."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadı: {checkpoint_path}")

    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"Test Değerlendirmesi — Cihaz: {device}, Ağırlık: {checkpoint_path}")

    # 1. Test DataLoader
    loaders = get_dataloaders(val_batch_size=batch_size, num_workers=0)
    test_loader = loaders["test"]

    # 2. Modeli Yükle
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_unet(in_channels=3, num_classes=10, init_features=32, bilinear=True).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    metrics_tracker = SegmentationMetrics(num_classes=10)
    collected_samples = []

    # 3. Test Kümesi Çıkarımı
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Test Değerlendirme"):
            images = images.to(device)
            masks = masks.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
                logits = model(images)

            preds = torch.argmax(logits, dim=1)
            metrics_tracker.update(preds, masks)

            # Görselleştirme için örnek biriktir
            if len(collected_samples) < num_visual_samples:
                for b in range(images.shape[0]):
                    if len(collected_samples) >= num_visual_samples:
                        break
                    img_np = denormalize_image(images[b])
                    tgt_np = masks[b].cpu().numpy().astype(np.uint8)
                    prd_np = preds[b].cpu().numpy().astype(np.uint8)
                    collected_samples.append((img_np, tgt_np, prd_np))

    results = metrics_tracker.compute()
    print("\n--- TEST KÜMESİ SONUÇLARI ---")
    print(f"Piksel Doğruluğu: %{results['overall_accuracy'] * 100:.2f}")
    print(f"Mean IoU (mIoU): %{results['mIoU'] * 100:.2f}")
    print(f"Mean Dice (F1):  %{results['mDice'] * 100:.2f}")
    print(f"Macro Precision: %{results['macro_precision'] * 100:.2f}")
    print(f"Macro Recall:    %{results['macro_recall'] * 100:.2f}")

    print("\nSınıf Bazlı IoU Skorları:")
    for k, v in results["per_class_iou"].items():
        print(f"  {k:25s}: %{v * 100:.2f}")

    # Sonuçları JSON olarak kaydet
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. En az 10 test görüntüsü için görselleştirme paneli oluştur
    n = len(collected_samples)
    fig, axes = plt.subplots(n, 4, figsize=(18, 4.0 * n), squeeze=False)
    seen_classes: set[int] = set()

    for i, (img, tgt, prd) in enumerate(collected_samples):
        tgt_color = colorize_mask(tgt)
        prd_color = colorize_mask(prd)
        diff_color = generate_diff_map(prd, tgt)

        seen_classes.update(np.unique(tgt).tolist())
        seen_classes.update(np.unique(prd).tolist())

        # Sütun 1: Orijinal Görüntü
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Test Örnek {i+1} — Orijinal", fontsize=10)
        axes[i, 0].axis("off")

        # Sütun 2: Zemin Gerçeği (Ground Truth)
        axes[i, 1].imshow(tgt_color)
        axes[i, 1].set_title(f"Test Örnek {i+1} — Gerçek Etiket", fontsize=10)
        axes[i, 1].axis("off")

        # Sütun 3: U-Net Tahmini
        axes[i, 2].imshow(prd_color)
        axes[i, 2].set_title(f"Test Örnek {i+1} — U-Net Tahmini", fontsize=10)
        axes[i, 2].axis("off")

        # Sütun 4: Hata / Karşılaştırma Haritası
        axes[i, 3].imshow(diff_color)
        axes[i, 3].set_title(f"Test Örnek {i+1} — Doğru(Gri) / Hata(Kırmızı)", fontsize=10)
        axes[i, 3].axis("off")

    # Lejant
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

    fig.suptitle("U-Net Test Kümesi Segmentasyon ve Tahmin Karşılaştırmaları (10 Örnek)", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))

    out_figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_figure, dpi=110)
    plt.close(fig)
    print(f"\nTest tahmin görselleri kaydedildi: {out_figure}")

    return results


def main():
    parser = argparse.ArgumentParser(description="U-Net Test Değerlendirme")
    parser.add_argument("--checkpoint", type=str, default=str(RESULTS_DIR / "checkpoints" / "best_unet.pth"))
    parser.add_argument("--out-figure", type=str, default=str(FIGURES_DIR / "unet_test_predictions.png"))
    parser.add_argument("--out-json", type=str, default=str(REPORTS_DIR / "unet_test_results.json"))
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()

    evaluate_and_visualize(
        checkpoint_path=Path(args.checkpoint),
        out_figure=Path(args.out_figure),
        out_json=Path(args.out_json),
        num_visual_samples=args.samples,
    )


if __name__ == "__main__":
    main()
