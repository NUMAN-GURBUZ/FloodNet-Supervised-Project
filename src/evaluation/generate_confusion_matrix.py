"""Konfüzyon Matrisi Üretimi ve Hata Analizi — FloodNet U-Net Modelleri.

Bu script:
- Verilen checkpoint model ağırlıklarını yükler.
- Validation kümesinde (450 görüntü) ve Test kümesinde (448 görüntü) piksel bazlı
  10x10 Konfüzyon Matrisini (Confusion Matrix) hesaplar.
- Normalleştirilmiş ısı haritalarını (Heatmap) çizer.
- Building-Flooded ve Road-Flooded sınıflarının hangi sınıflara yanlış sınıflandırıldığını
  yüzdesel olarak analiz eder ve JSON olarak kaydeder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from models.unet.unet import build_unet
from src.config import FIGURES_DIR, REPORTS_DIR, RESULTS_DIR
from src.data.classes import README_CLASS_ORDER, class_name
from src.data.dataloader import get_dataloaders
from src.training.metrics import SegmentationMetrics


def plot_confusion_matrix_heatmap(
    conf_matrix: np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str = "Normalize Edilmiş Konfüzyon Matrisi",
) -> Path:
    """Satır bazında normalize edilmiş (% cinsinden) konfüzyon matrisi çizer."""
    row_sums = conf_matrix.sum(axis=1, keepdims=True)
    norm_cm = np.zeros_like(conf_matrix, dtype=np.float64)
    np.divide(conf_matrix, row_sums, out=norm_cm, where=row_sums > 0)
    norm_cm_pct = norm_cm * 100.0

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(norm_cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Piksel Yüzdesi (%)", rotation=-90, va="bottom", fontsize=11)

    num_classes = len(class_names)
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    short_names = [f"{i}: {name[:14]}" for i, name in enumerate(class_names)]
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(short_names, fontsize=9)

    ax.set_xlabel("Tahmin Edilen Sınıf (Predicted Class)", fontsize=12, labelpad=10)
    ax.set_ylabel("Zemin Gerçeği Sınıfı (True Ground Truth)", fontsize=12, labelpad=10)
    ax.set_title(title, fontsize=13, pad=12)

    thresh = 50.0
    for i in range(num_classes):
        for j in range(num_classes):
            val = norm_cm_pct[i, j]
            text_color = "white" if val > thresh else "black"
            txt = f"{val:.1f}%" if val >= 0.1 else ("0" if val == 0 else "<0.1%")
            ax.text(j, i, txt, ha="center", va="center", color=text_color, fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def analyze_split(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    split_name: str,
) -> tuple[np.ndarray, dict]:
    """Split üzerinde çıkarım yapıp konfüzyon matrisi ve hata dağılımını çıkarır."""
    metrics_tracker = SegmentationMetrics(num_classes=10)

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc=f"Konfüzyon Matrisi ({split_name})"):
            images = images.to(device)
            masks = masks.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
                logits = model(images)
            preds = torch.argmax(logits, dim=1)
            metrics_tracker.update(preds, masks)

    cm = metrics_tracker.conf_matrix
    metrics = metrics_tracker.compute()

    row_sums = cm.sum(axis=1, keepdims=True)
    norm_cm = np.zeros_like(cm, dtype=np.float64)
    np.divide(cm, row_sums, out=norm_cm, where=row_sums > 0)

    breakdown = {}
    for c_id in (1, 3):
        c_name = class_name(c_id)
        dist = {}
        for target_id in range(10):
            pct = float(norm_cm[c_id, target_id] * 100.0)
            if pct > 0.05:
                dist[f"{target_id}_{class_name(target_id)}"] = round(pct, 2)
        breakdown[f"{c_id}_{c_name}"] = dict(sorted(dist.items(), key=lambda x: x[1], reverse=True))

    summary = {
        "overall_accuracy": round(metrics["overall_accuracy"], 4),
        "mIoU": round(metrics["mIoU"], 4),
        "mDice": round(metrics["mDice"], 4),
        "macro_precision": round(metrics["macro_precision"], 4),
        "macro_recall": round(metrics["macro_recall"], 4),
        "per_class_iou": metrics["per_class_iou"],
        "per_class_dice": metrics["per_class_dice"],
        "flood_classes_confusion_breakdown": breakdown,
    }

    return cm, summary


def generate_cm_report(
    checkpoint_path: Path,
    out_prefix: str = "confusion_matrix",
    title_label: str = "U-Net",
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model yükleniyor: {checkpoint_path} (Cihaz: {device})")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_unet(in_channels=3, num_classes=10, init_features=32, bilinear=True).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loaders = get_dataloaders(val_batch_size=2, num_workers=0, use_cached_512=True)

    # 1. Validation Analizi
    val_cm, val_summary = analyze_split(model, loaders["val"], device, "Validation")
    val_fig = plot_confusion_matrix_heatmap(
        val_cm,
        list(README_CLASS_ORDER),
        FIGURES_DIR / f"{out_prefix}_val.png",
        title=f"{title_label} — Validation Seti Konfüzyon Matrisi (%)",
    )

    # 2. Test Analizi
    test_cm, test_summary = analyze_split(model, loaders["test"], device, "Test")
    test_fig = plot_confusion_matrix_heatmap(
        test_cm,
        list(README_CLASS_ORDER),
        FIGURES_DIR / f"{out_prefix}_test.png",
        title=f"{title_label} — Test Seti Konfüzyon Matrisi (%)",
    )

    full_report = {
        "checkpoint": str(checkpoint_path),
        "validation_analysis": val_summary,
        "test_analysis": test_summary,
        "figures": {
            "val_confusion_matrix": str(val_fig),
            "test_confusion_matrix": str(test_fig),
        }
    }

    report_path = REPORTS_DIR / f"{out_prefix}_analysis.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nKonfüzyon matrisi analizi kaydedildi: {report_path}")
    print(f"Val Grafiği: {val_fig}")
    print(f"Test Grafiği: {test_fig}")
    print("\n--- Validation Sel Sınıfları Dağılımı ---")
    print(json.dumps(val_summary["flood_classes_confusion_breakdown"], indent=2))
    return full_report


def main():
    parser = argparse.ArgumentParser(description="Konfüzyon Matrisi Üretici")
    parser.add_argument("--checkpoint", type=str, default=str(RESULTS_DIR / "checkpoints" / "best_unet_pilot.pth"))
    parser.add_argument("--prefix", type=str, default="confusion_matrix")
    parser.add_argument("--title", type=str, default="U-Net Pilot")
    args = parser.parse_args()

    generate_cm_report(
        checkpoint_path=Path(args.checkpoint),
        out_prefix=args.prefix,
        title_label=args.title,
    )


if __name__ == "__main__":
    main()
