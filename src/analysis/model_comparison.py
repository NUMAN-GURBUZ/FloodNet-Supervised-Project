"""U-Net v2 ve DeepLabV3+ Karşılaştırmalı Bölgesel Doğrulama ve Kıyaslama Motoru.

Bu modül:
1. 'results/checkpoints/best_unet_v2.pth' ve 'results/checkpoints/best_deeplabv3plus.pth'
   ağırlıklarını salt-okunur olarak yükler.
2. 448 bağımsız test görüntüsünün tamamını doğrular ve eksik dosya kontrolü yapar.
3. Her iki model için segmentasyon maskelerini üretir.
4. 4x4, 8x8 ve 16x16 grid boyutlarında Ground Truth ile hücre bazında MAE, RMSE,
   korelasyon (Pearson, Spearman) ve Cohen's Kappa metriklerini hesaplar.
5. Ağırlık hassasiyet analizini gerçekleştirir.
6. Sonuçları 'reports/stage5_regional_metrics.json', 'reports/stage5_model_comparison.csv'
   ve 'results/figures/regional_model_comparison.png' olarak kaydeder.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.deeplabv3.deeplabv3 import build_deeplabv3plus
from models.unet.unet import build_unet
from src.analysis.grid import GridAnalyzer
from src.analysis.impact_scorer import ImpactCategory, ImpactScorer, ImpactThresholds, ImpactWeights
from src.analysis.validation import (
    RegionalValidationReport,
    RegionalValidator,
    compute_categorical_metrics,
    compute_mae,
    compute_pearson_correlation,
    compute_spearman_correlation,
)
from src.config import DATA_DIR, FIGURES_DIR, REPORTS_DIR, RESULTS_DIR
from src.data.dataset import FloodNetDataset


def load_models(
    unet_checkpoint: Path,
    deeplab_checkpoint: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Her iki modeli salt-okunur checkpoint'lerden yükler."""
    if not unet_checkpoint.exists():
        raise FileNotFoundError(f"U-Net checkpoint bulunamadı: {unet_checkpoint}")
    if not deeplab_checkpoint.exists():
        raise FileNotFoundError(f"DeepLabV3+ checkpoint bulunamadı: {deeplab_checkpoint}")

    print(f"[Model Yükleme] U-Net v2: {unet_checkpoint.name}")
    unet = build_unet(num_classes=10, in_channels=3, bilinear=True).to(device)
    ckpt_unet = torch.load(unet_checkpoint, map_location=device)
    unet.load_state_dict(ckpt_unet["model_state_dict"])
    unet.eval()

    print(f"[Model Yükleme] DeepLabV3+: {deeplab_checkpoint.name}")
    deeplab = build_deeplabv3plus(num_classes=10, pretrained_backbone=False, output_stride=16).to(device)
    ckpt_deeplab = torch.load(deeplab_checkpoint, map_location=device)
    deeplab.load_state_dict(ckpt_deeplab["model_state_dict"])
    deeplab.eval()

    return unet, deeplab


def run_regional_comparison(
    batch_size: int = 4,
    device_str: str | None = None,
    output_json: Path = REPORTS_DIR / "stage5_regional_metrics.json",
    output_csv: Path = REPORTS_DIR / "stage5_model_comparison.csv",
    output_fig: Path = FIGURES_DIR / "regional_model_comparison.png",
) -> dict[str, Any]:
    """Test kümesindeki tüm görüntüler üzerinde tam bölgesel analiz ve kıyaslama gerçekleştirir."""
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[Aşama 5.2] Cihaz: {device}")

    # Checkpoint yolları
    unet_path = RESULTS_DIR / "checkpoints" / "best_unet_v2.pth"
    deeplab_path = RESULTS_DIR / "checkpoints" / "best_deeplabv3plus.pth"

    unet_model, deeplab_model = load_models(unet_path, deeplab_path, device)

    # Test veri kümesini yükle ve eşleme bütünlüğünü doğrula
    cache_root = DATA_DIR / "processed" / "512"
    test_ds = FloodNetDataset(
        split="test",
        data_root=cache_root,
        splits_dir=cache_root,
        img_size=(512, 512),
    )
    total_test_images = len(test_ds)
    print(f"[Veri Doğrulama] Toplam Test Görüntüsü: {total_test_images} (Hedef: 448)")

    if total_test_images != 448:
        raise ValueError(f"Beklenen 448 test görüntüsü yerine {total_test_images} bulundu!")

    # Dosya eşleme kontrolü (eksik/bozuk dosya kontrolü)
    missing_files = []
    for idx, (img_p, mask_p) in enumerate(test_ds.pairs):
        if not img_p.exists():
            missing_files.append(f"Görüntü eksik: {img_p}")
        if not mask_p.exists():
            missing_files.append(f"Maske eksik: {mask_p}")
        if img_p.stem != mask_p.stem.replace("_lab", ""):
            missing_files.append(f"Dosya adı kök uyuşmazlığı: {img_p.name} vs {mask_p.name}")

    if missing_files:
        raise FileNotFoundError(f"Veri kümesinde eşleşme hataları bulundu:\n" + "\n".join(missing_files[:5]))
    print("[Veri Doğrulama] 448 test çiftinin tamamı dosya adı ve varlık kontrolünden başarıyla geçti.")

    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Hedef grid boyutları
    grid_sizes = [4, 8, 16]

    # Model isimleri
    model_names = ["U-Net v2", "DeepLabV3+"]

    # Her model ve her grid boyutu için validator motorları
    validators: dict[str, dict[int, RegionalValidator]] = {
        m_name: {
            g_size: RegionalValidator(grid_size=g_size, model_name=m_name)
            for g_size in grid_sizes
        }
        for m_name in model_names
    }

    # 448 görüntü üzerinde çıkarım ve hücre analizi
    print("[İşlem Başlatılıyor] Test kümesi üzerinde model çıkarımları ve grid analizi yapılıyor...")

    with torch.no_grad():
        for batch_images, batch_masks in tqdm(test_loader, desc="Bölgesel Doğrulama"):
            batch_images = batch_images.to(device)
            # U-Net v2 çıkarımı
            logits_unet = unet_model(batch_images)
            preds_unet = torch.argmax(logits_unet, dim=1).cpu().numpy()

            # DeepLabV3+ çıkarımı
            logits_deeplab = deeplab_model(batch_images)
            preds_deeplab = torch.argmax(logits_deeplab, dim=1).cpu().numpy()

            gt_masks = batch_masks.numpy()

            batch_count = gt_masks.shape[0]
            for i in range(batch_count):
                gt_i = gt_masks[i]
                pred_u = preds_unet[i]
                pred_d = preds_deeplab[i]

                for g in grid_sizes:
                    validators["U-Net v2"][g].update(gt_i, pred_u)
                    validators["DeepLabV3+"][g].update(gt_i, pred_d)

    # Raporların derlenmesi
    results_dict: dict[str, Any] = {
        "dataset": "FloodNet Supervised v1.0 (Test Split)",
        "num_test_images": total_test_images,
        "grid_sizes": grid_sizes,
        "models": {},
    }

    csv_rows = []

    for m_name in model_names:
        results_dict["models"][m_name] = {}
        for g in grid_sizes:
            rep = validators[m_name][g].compute()
            results_dict["models"][m_name][f"{g}x{g}"] = rep.to_dict()

            csv_rows.append({
                "Model": m_name,
                "Grid Size": f"{g}x{g}",
                "Total Cells": rep.total_cells,
                "Water MAE": round(rep.water_mae, 4),
                "Water RMSE": round(rep.water_rmse, 4),
                "Bld-Flood MAE": round(rep.building_flooded_mae, 4),
                "Bld-Flood RMSE": round(rep.building_flooded_rmse, 4),
                "Road-Flood MAE": round(rep.road_flooded_mae, 4),
                "Road-Flood RMSE": round(rep.road_flooded_rmse, 4),
                "Impact Score MAE": round(rep.impact_score_mae, 4),
                "Impact Score RMSE": round(rep.impact_score_rmse, 4),
                "Pearson r": round(rep.pearson_correlation, 4) if rep.pearson_correlation is not None else "N/A",
                "Spearman rho": round(rep.spearman_correlation, 4) if rep.spearman_correlation is not None else "N/A",
                "Category Accuracy (%)": round(rep.accuracy * 100, 2),
                "Macro F1 (%)": round(rep.macro_f1 * 100, 2),
                "Cohen's Kappa": round(rep.cohens_kappa, 4),
            })

    # Hassasiyet Analizi (Sensitivity Analysis - 8x8 Grid üzerinde)
    print("[Hassasiyet Analizi] Farklı ağırlık profilleri test ediliyor...")
    weight_profiles = {
        "Profile 1 (Life Safety / Rescue - Base)": ImpactWeights(w_water=0.20, w_bld_flood=0.45, w_road_flood=0.35),
        "Profile 2 (Logistics / Evacuation)": ImpactWeights(w_water=0.15, w_bld_flood=0.35, w_road_flood=0.50),
        "Profile 3 (Equal Weights)": ImpactWeights(w_water=0.333, w_bld_flood=0.333, w_road_flood=0.334),
        "Profile 4 (Building Dominant)": ImpactWeights(w_water=0.10, w_bld_flood=0.60, w_road_flood=0.30),
    }

    sensitivity_results: dict[str, Any] = {}
    for prof_name, weights in weight_profiles.items():
        sensitivity_results[prof_name] = {}
        for m_name in model_names:
            val_sens = RegionalValidator(grid_size=8, weights=weights, model_name=m_name)
            # Önceden biriktirilmiş oranları kullanarak hızlı skor hesaplama
            base_val = validators[m_name][8]
            gt_scores = []
            pred_scores = []
            gt_cats = []
            pred_cats = []

            for i in range(len(base_val.gt_scores)):
                w_gt = base_val.gt_water_fracs[i]
                b_gt = base_val.gt_bld_fracs[i]
                r_gt = base_val.gt_road_fracs[i]
                s_gt = val_sens.scorer.compute_score(w_gt, b_gt, r_gt)
                c_gt = val_sens.scorer.categorize(s_gt)

                w_p = base_val.pred_water_fracs[i]
                b_p = base_val.pred_bld_fracs[i]
                r_p = base_val.pred_road_fracs[i]
                s_p = val_sens.scorer.compute_score(w_p, b_p, r_p)
                c_p = val_sens.scorer.categorize(s_p)

                gt_scores.append(s_gt)
                pred_scores.append(s_p)
                gt_cats.append(c_gt)
                pred_cats.append(c_p)

            s_mae = compute_mae(gt_scores, pred_scores)
            s_pearson = compute_pearson_correlation(gt_scores, pred_scores)
            s_spearman = compute_spearman_correlation(gt_scores, pred_scores)
            cat_m = compute_categorical_metrics(gt_cats, pred_cats)

            sensitivity_results[prof_name][m_name] = {
                "impact_score_mae": round(s_mae, 4),
                "pearson_r": round(s_pearson, 4) if s_pearson is not None else None,
                "spearman_rho": round(s_spearman, 4) if s_spearman is not None else None,
                "accuracy": round(cat_m["accuracy"] * 100, 2),
                "macro_f1": round(cat_m["macro_f1"] * 100, 2),
                "cohens_kappa": round(cat_m["cohens_kappa"], 4),
            }

    results_dict["sensitivity_analysis_8x8"] = sensitivity_results

    # JSON çıktısını kaydet
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Kayıt Başarılı] JSON Raporu: {output_json}")

    # CSV tablosunu kaydet
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"[Kayıt Başarılı] CSV Tablosu: {output_csv}")

    # Görsel Karşılaştırma Grafiği Üretimi
    generate_comparison_plots(csv_rows, sensitivity_results, output_fig)

    return results_dict


def generate_comparison_plots(
    csv_rows: list[dict[str, Any]],
    sensitivity_results: dict[str, Any],
    output_fig: Path,
) -> None:
    """Metrikleri ve modeller arası performans farkını gösteren karşılaştırma paneli oluşturur."""
    output_fig.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        "Bölgesel Etki Analizi Model Kıyaslaması (U-Net v2 vs DeepLabV3+)",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    grid_labels = ["4x4", "8x8", "16x16"]

    # 1. Grafik: Sel Etki Skoru MAE (Düşük daha iyi)
    unet_score_mae = [r["Impact Score MAE"] for r in csv_rows if r["Model"] == "U-Net v2"]
    dl_score_mae = [r["Impact Score MAE"] for r in csv_rows if r["Model"] == "DeepLabV3+"]

    x = np.arange(len(grid_labels))
    width = 0.35

    ax1 = axes[0, 0]
    ax1.bar(x - width / 2, unet_score_mae, width, label="U-Net v2", color="#4A90E2", alpha=0.9)
    ax1.bar(x + width / 2, dl_score_mae, width, label="DeepLabV3+", color="#50E3C2", alpha=0.9)
    ax1.set_title("1. Hücre Sel Etki Skoru MAE (Düşük = İyi)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(grid_labels)
    ax1.set_ylabel("Ortalama Mutlak Hata (MAE)")
    ax1.grid(axis="y", linestyle="--", alpha=0.7)
    ax1.legend()

    # 2. Grafik: Cohen's Kappa Katsayısı (Yüksek daha iyi)
    unet_kappa = [r["Cohen's Kappa"] for r in csv_rows if r["Model"] == "U-Net v2"]
    dl_kappa = [r["Cohen's Kappa"] for r in csv_rows if r["Model"] == "DeepLabV3+"]

    ax2 = axes[0, 1]
    ax2.bar(x - width / 2, unet_kappa, width, label="U-Net v2", color="#4A90E2", alpha=0.9)
    ax2.bar(x + width / 2, dl_kappa, width, label="DeepLabV3+", color="#50E3C2", alpha=0.9)
    ax2.set_title("2. Kategori Uyumu: Cohen's Kappa (Yüksek = İyi)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(grid_labels)
    ax2.set_ylabel("Cohen's Kappa (κ)")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.7)
    ax2.legend()

    # 3. Grafik: Sınıf Bazlı Oran Hataları (8x8 Grid için)
    classes = ["Water", "Bld-Flood", "Road-Flood"]
    unet_8x8 = [r for r in csv_rows if r["Model"] == "U-Net v2" and r["Grid Size"] == "8x8"][0]
    dl_8x8 = [r for r in csv_rows if r["Model"] == "DeepLabV3+" and r["Grid Size"] == "8x8"][0]

    unet_cls_mae = [unet_8x8["Water MAE"], unet_8x8["Bld-Flood MAE"], unet_8x8["Road-Flood MAE"]]
    dl_cls_mae = [dl_8x8["Water MAE"], dl_8x8["Bld-Flood MAE"], dl_8x8["Road-Flood MAE"]]

    x_cls = np.arange(len(classes))
    ax3 = axes[1, 0]
    ax3.bar(x_cls - width / 2, unet_cls_mae, width, label="U-Net v2", color="#4A90E2", alpha=0.9)
    ax3.bar(x_cls + width / 2, dl_cls_mae, width, label="DeepLabV3+", color="#50E3C2", alpha=0.9)
    ax3.set_title("3. Sınıf Bazlı Oran Hatası (8x8 Grid MAE)", fontweight="bold")
    ax3.set_xticks(x_cls)
    ax3.set_xticklabels(classes)
    ax3.set_ylabel("MAE (0-1 Ölçeği)")
    ax3.grid(axis="y", linestyle="--", alpha=0.7)
    ax3.legend()

    # 4. Grafik: Ağırlık Hassasiyet Analizi (8x8 Grid - Macro F1 Karşılaştırması)
    profiles_short = ["P1 (Safety)", "P2 (Logistics)", "P3 (Equal)", "P4 (Bld-Dom)"]
    unet_sens_f1 = [sensitivity_results[p]["U-Net v2"]["macro_f1"] for p in sensitivity_results]
    dl_sens_f1 = [sensitivity_results[p]["DeepLabV3+"]["macro_f1"] for p in sensitivity_results]

    x_p = np.arange(len(profiles_short))
    ax4 = axes[1, 1]
    ax4.plot(x_p, unet_sens_f1, marker="o", linewidth=2.2, label="U-Net v2", color="#4A90E2")
    ax4.plot(x_p, dl_sens_f1, marker="s", linewidth=2.2, label="DeepLabV3+", color="#00A86B")
    ax4.set_title("4. Ağırlık Hassasiyet Analizi: Macro F1 (%)", fontweight="bold")
    ax4.set_xticks(x_p)
    ax4.set_xticklabels(profiles_short, rotation=15)
    ax4.set_ylabel("Macro F1 (%)")
    ax4.set_ylim(40.0, 90.0)
    ax4.grid(linestyle="--", alpha=0.7)
    ax4.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_fig, dpi=200)
    plt.close()
    print(f"[Grafik Kaydedildi] Karşılaştırma Paneli: {output_fig}")


if __name__ == "__main__":
    run_regional_comparison()
