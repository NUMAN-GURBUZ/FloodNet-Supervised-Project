"""DeepLabV3+ Değerlendirme ve Test Görselleştirme — FloodNet.

Bu modül:
1. 'results/checkpoints/best_deeplabv3plus.pth' ağırlıklarını yükler.
2. Ayrılmış Test Kümesinde (448 görüntü) tam değerlendirme yapar (Pixel Accuracy, mIoU, mDice, Sınıf IoU).
3. Test Confusion Matrix'ini oluşturur ve kaydeder.
4. En az 10 test görüntüsü için:
   - Orijinal Görüntü
   - Gerçek Etiket Maskesi (Ground Truth)
   - DeepLabV3+ Tahmin Maskesi
   - Hata Haritası (Kırmızı: Yanlış, Gri: Doğru)
   panellerini çizerek 'results/figures/deeplabv3_test_predictions.png' olarak kaydeder.
5. Özellikle Building-Flooded, Road-Flooded ve Water sınıflarının tespit başarısını analiz eder.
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

from models.deeplabv3.deeplabv3 import build_deeplabv3plus
from src.config import FIGURES_DIR, REPORTS_DIR, RESULTS_DIR
from src.data.classes import VIS_PALETTE, UNKNOWN_COLOR, class_name
from src.data.dataloader import get_dataloaders
from src.preprocessing.augmentation import denormalize_image
from src.training.metrics import SegmentationMetrics


def imwrite_unicode(path: Path | str, img_bgr: np.ndarray) -> bool:
    """Windows non-ASCII Türkçe karakter içeren yollara OpenCV görüntüsü kaydeder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    success, encoded = cv2.imencode(ext, img_bgr)
    if not success:
        return False
    encoded.tofile(str(path))
    return True


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """[H, W] int maskesini [H, W, 3] RGB renklendirilmiş maskeye çevirir."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for c_id, color in VIS_PALETTE.items():
        color_mask[mask == c_id] = color
    return color_mask


def generate_diff_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Doğru tahminleri nötr gri, hatalı pikselleri parlak kırmızı tonunda gösteren hata haritası."""
    diff = np.zeros((*pred.shape, 3), dtype=np.uint8)
    correct = (pred == target)
    diff[correct] = (100, 100, 100)
    diff[~correct] = (230, 40, 40)
    return diff


def plot_confusion_matrix(cm: np.ndarray, out_path: Path, title: str = "DeepLabV3+ Confusion Matrix"):
    """Normalized confusion matrix çizer ve kaydeder."""
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = np.where(row_sums > 0, cm / row_sums, 0.0)

    class_labels = [
        "0_Bg", "1_BldF", "2_BldNF", "3_RdF", "4_RdNF",
        "5_Water", "6_Tree", "7_Veh", "8_Pool", "9_Grass"
    ]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(class_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_labels, fontsize=9)
    ax.set_xlabel("Tahmin Edilen Sınıf (Predicted)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Gerçek Sınıf (Ground Truth)", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold")

    for i in range(10):
        for j in range(10):
            val = cm_norm[i, j]
            text_color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val*100:.1f}%" if val > 0.001 else "0",
                    ha="center", va="center", color=text_color, fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def evaluate_and_visualize(
    checkpoint_path: Path = RESULTS_DIR / "checkpoints" / "best_deeplabv3plus.pth",
    out_figure: Path = FIGURES_DIR / "deeplabv3_test_predictions.png",
    out_cm_figure: Path = FIGURES_DIR / "confusion_matrix_deeplabv3_test.png",
    out_json: Path = REPORTS_DIR / "deeplabv3_test_results.json",
    num_visual_samples: int = 10,
    batch_size: int = 2,
    device_str: str = "cuda",
) -> dict:
    """Test kümesinde değerlendirme yapar, metrikleri hesaplar ve görsel panelleri üretir."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadı: {checkpoint_path}")

    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"\nDeepLabV3+ Test Değerlendirmesi — Cihaz: {device}, Ağırlık: {checkpoint_path.name}")

    loaders = get_dataloaders(val_batch_size=batch_size, num_workers=0)
    test_loader = loaders["test"]

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_deeplabv3plus(
        num_classes=10,
        pretrained_backbone=False,
        output_stride=16,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    metrics_tracker = SegmentationMetrics(num_classes=10)
    collected_samples = []

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Test Değerlendirme"):
            images = images.to(device)
            masks = masks.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
                logits = model(images)

            preds = torch.argmax(logits, dim=1)
            metrics_tracker.update(preds, masks)

            # Görselleştirme için örnek toplama
            if len(collected_samples) < num_visual_samples:
                preds_np = preds.cpu().numpy()
                masks_np = masks.cpu().numpy()
                imgs_np = images.cpu().numpy()

                for b in range(preds_np.shape[0]):
                    if len(collected_samples) >= num_visual_samples:
                        break
                    m = masks_np[b]
                    p = preds_np[b]
                    # Özellikle sel içeren örnekleri önceliklendir
                    has_flood = (1 in m) or (3 in m)
                    if has_flood or len(collected_samples) < 4:
                        rgb = denormalize_image(imgs_np[b])
                        collected_samples.append({
                            "rgb": rgb,
                            "gt_mask": m,
                            "pred_mask": p,
                            "has_bld_flood": bool(1 in m),
                            "has_road_flood": bool(3 in m),
                        })

    report = metrics_tracker.compute()
    bld_flood_iou = report["per_class_iou"].get("1_Building-Flooded", 0.0)
    road_flood_iou = report["per_class_iou"].get("3_Road-Flooded", 0.0)
    miou = report["mIoU"]
    flood_score = (miou + 2.0 * bld_flood_iou + 2.0 * road_flood_iou) / 5.0
    report["flood_score"] = flood_score

    print("\n" + "=" * 60)
    print("DEEPLABV3+ TEST SONUÇLARI")
    print("=" * 60)
    print(f"Overall Pixel Accuracy: {report['overall_accuracy']*100:.2f}%")
    print(f"Mean IoU (10 Sınıf):     {report['mIoU']*100:.2f}%")
    print(f"Mean Dice:              {report['mDice']*100:.2f}%")
    print(f"Building-Flooded IoU:   {bld_flood_iou*100:.2f}%")
    print(f"Road-Flooded IoU:       {road_flood_iou*100:.2f}%")
    print(f"Water IoU:              {report['per_class_iou'].get('5_Water', 0.0)*100:.2f}%")
    print(f"Sel Etki Skoru:         {flood_score:.4f}")
    print("=" * 60)

    # 1. JSON Kaydet
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report_to_save = dict(report)
    report_to_save["confusion_matrix"] = metrics_tracker.conf_matrix.tolist()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report_to_save, f, indent=2)

    # 2. Confusion Matrix Çiz
    cm = metrics_tracker.conf_matrix
    plot_confusion_matrix(cm, out_cm_figure, title="DeepLabV3+ Test Confusion Matrix")

    # 3. Görselleştirme Paneli (10 Örnek x 4 Sütun)
    n_samples = len(collected_samples)
    fig, axes = plt.subplots(n_samples, 4, figsize=(20, 4.5 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, 0)

    col_titles = [
        "Orijinal Görüntü (RGB)",
        "Gerçek Etiket (Ground Truth)",
        "DeepLabV3+ Tahmin Maskesi",
        "Hata Haritası (Kırmızı: Hata, Gri: Doğru)"
    ]
    for col_idx, col_title in enumerate(col_titles):
        axes[0, col_idx].set_title(col_title, fontsize=13, fontweight="bold", pad=12)

    for i, sample in enumerate(collected_samples):
        rgb = sample["rgb"]
        gt_color = colorize_mask(sample["gt_mask"])
        pred_color = colorize_mask(sample["pred_mask"])
        diff_color = generate_diff_map(sample["pred_mask"], sample["gt_mask"])

        axes[i, 0].imshow(rgb)
        axes[i, 1].imshow(gt_color)
        axes[i, 2].imshow(pred_color)
        axes[i, 3].imshow(diff_color)

        tag = []
        if sample["has_bld_flood"]:
            tag.append("BldFlood")
        if sample["has_road_flood"]:
            tag.append("RoadFlood")
        label_str = f"Örnek {i+1} ({', '.join(tag)})" if tag else f"Örnek {i+1} (Normal)"
        axes[i, 0].set_ylabel(label_str, fontsize=11, fontweight="bold")

        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])

    # Lejant
    legend_elements = [
        Patch(facecolor=np.array(VIS_PALETTE[c_id]) / 255.0, label=f"{c_id}: {class_name(c_id)}")
        for c_id in sorted(VIS_PALETTE.keys())
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=5,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.005),
        frameon=True,
    )

    fig.suptitle(
        f"DeepLabV3+ (ResNet-50) Test Çıkarımları | mIoU: {report['mIoU']*100:.2f}% | "
        f"Bld-Flood IoU: {bld_flood_iou*100:.2f}% | Road-Flood IoU: {road_flood_iou*100:.2f}%",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.99])
    out_figure.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_figure, dpi=130)
    plt.close(fig)

    print(f"Grafikler kaydedildi:")
    print(f"  - Test Tahmin Paneli: {out_figure}")
    print(f"  - Test Confusion Matrix: {out_cm_figure}")
    print(f"  - Test Sonuç JSON: {out_json}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepLabV3+ Test Değerlendirme")
    parser.add_argument("--checkpoint", type=str, default=str(RESULTS_DIR / "checkpoints" / "best_deeplabv3plus.pth"))
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    evaluate_and_visualize(
        checkpoint_path=Path(args.checkpoint),
        num_visual_samples=args.samples,
        batch_size=args.batch_size,
        device_str=args.device,
    )
