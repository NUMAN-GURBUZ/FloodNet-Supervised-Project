"""Analiz Raporu (JSON/Markdown) Üretimi ve Dinamik Benchmark Veri Yükleyici — FloodNet.

Bu modül:
- Tekli model (DeepLabV3+ veya U-Net v2) ve çift model karşılaştırma senaryoları için
  tutarlı, doğrulanmış JSON ve Markdown analiz raporları üretir.
- Resmi test görüntüleri ile harici yüklenen görüntüleri açıkça ayırır; harici
  görüntülerde yanıltıcı Ground Truth doğrulama metriği üretmez.
- Benchmark sekmesi için yalnızca güncel ve doğrulanmış resmi JSON/CSV dosyalarını okur.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.grid import GridAnalysisResult
from src.analysis.impact_scorer import ImpactCategory, ImpactThresholds, ImpactWeights
from src.config import REPORTS_DIR
from src.visualization.ui_components import get_top_critical_cells

DISCLAIMER_TEXT = (
    "Bu rapor hava fotoğraflarındaki semantik segmentasyon piksellerine dayalı göreli bir "
    "sel etki önceliklendirme çıktısıdır; gerçek coğrafi koordinat, su derinliği, yapısal "
    "hasar veya yol geçiş güvenliği garantisi vermez."
)


def sanitize_filename_part(name: str) -> str:
    """Dosya adında kullanılabilecek güvenli ve sade bir metin üretir."""
    stem = Path(name).stem if "." in name else name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return cleaned or "goruntu"


def summarize_grid(grid_result: GridAnalysisResult) -> dict[str, Any]:
    """Bir GridAnalysisResult için standart özet istatistikleri hesaplar."""
    scores = [c.impact_score for c in grid_result.cells if c.impact_score is not None]
    mean_score = float(np.mean(scores)) if scores else 0.0
    max_score = float(np.max(scores)) if scores else 0.0
    return {
        "total_cells": len(grid_result.cells),
        "high_risk_cells": sum(1 for c in grid_result.cells if c.impact_category == ImpactCategory.HIGH.value),
        "medium_risk_cells": sum(1 for c in grid_result.cells if c.impact_category == ImpactCategory.MEDIUM.value),
        "low_risk_cells": sum(1 for c in grid_result.cells if c.impact_category == ImpactCategory.LOW.value),
        "mean_impact_score": round(mean_score, 4),
        "max_impact_score": round(max_score, 4),
    }


def build_analysis_report_dict(
    image_name: str,
    is_official_test_sample: bool,
    model_name: str,
    grid_choice: int,
    weights: ImpactWeights,
    thresholds: ImpactThresholds,
    active_grid: GridAnalysisResult,
    comparison_mode: bool = False,
    grid_deeplab: GridAnalysisResult | None = None,
    grid_unet: GridAnalysisResult | None = None,
    pred_deeplab: np.ndarray | None = None,
    pred_unet: np.ndarray | None = None,
) -> dict[str, Any]:
    """Tekli veya çift model analiz çıktısını yapılandırılmış sözlüğe dönüştürür."""
    effective_model_name = "DeepLabV3+ & U-Net v2" if comparison_mode else model_name
    primary_summary = summarize_grid(active_grid)
    top_cells = [
        {
            "row": c.row,
            "col": c.col,
            "impact_score": round(float(c.impact_score or 0.0), 4),
            "impact_category": c.impact_category,
            "building_flooded_percent": round(c.building_flooded_fraction * 100.0, 2),
            "road_flooded_percent": round(c.road_flooded_fraction * 100.0, 2),
            "water_percent": round(c.water_fraction * 100.0, 2),
        }
        for c in get_top_critical_cells(active_grid, top_k=3)
    ]

    report: dict[str, Any] = {
        "image_name": image_name,
        "image_source": "FloodNet Resmi Test Kümesi" if is_official_test_sample else "Harici Kullanıcı Görüntüsü",
        "is_official_test_sample": is_official_test_sample,
        "ground_truth_available": is_official_test_sample,
        "comparison_mode": comparison_mode,
        "model_name": effective_model_name,
        "grid_size": f"{grid_choice}x{grid_choice}",
        "weights": {
            "water": round(float(weights.w_water), 4),
            "building_flooded": round(float(weights.w_bld_flood), 4),
            "road_flooded": round(float(weights.w_road_flood), 4),
        },
        "thresholds": {
            "low": round(float(thresholds.low_threshold), 4),
            "high": round(float(thresholds.high_threshold), 4),
        },
        "summary": primary_summary,
        "top_priority_cells": top_cells,
        "cells": [c.to_dict() for c in active_grid.cells],
        "disclaimer": DISCLAIMER_TEXT,
    }

    if comparison_mode and grid_deeplab is not None and grid_unet is not None:
        dl_summary = summarize_grid(grid_deeplab)
        un_summary = summarize_grid(grid_unet)
        score_diffs = [
            abs((cd.impact_score or 0.0) - (cu.impact_score or 0.0))
            for cd, cu in zip(grid_deeplab.cells, grid_unet.cells)
        ]
        pixel_agreement = None
        if pred_deeplab is not None and pred_unet is not None and pred_deeplab.shape == pred_unet.shape:
            pixel_agreement = round(float((pred_deeplab == pred_unet).mean() * 100.0), 2)

        report["primary_model"] = "DeepLabV3+"
        report["comparison_summary"] = {
            "pixel_agreement_percent": pixel_agreement,
            "mean_abs_score_diff": round(float(np.mean(score_diffs)), 4) if score_diffs else 0.0,
            "max_abs_score_diff": round(float(np.max(score_diffs)), 4) if score_diffs else 0.0,
        }
        report["models"] = {
            "DeepLabV3+": {
                "summary": dl_summary,
                "cells": [c.to_dict() for c in grid_deeplab.cells],
            },
            "U-Net v2": {
                "summary": un_summary,
                "cells": [c.to_dict() for c in grid_unet.cells],
            },
        }

    return report


def build_analysis_report_json(report_dict: dict[str, Any]) -> str:
    """Rapor sözlüğünü UTF-8 uyumlu biçimlendirilmiş JSON metnine dönüştürür."""
    return json.dumps(report_dict, indent=2, ensure_ascii=False)


def build_analysis_report_markdown(report_dict: dict[str, Any]) -> str:
    """Rapor sözlüğünden JSON çıktısıyla birebir tutarlı Markdown durum raporu üretir."""
    summary = report_dict["summary"]
    weights = report_dict["weights"]
    thresholds = report_dict["thresholds"]
    comparison_mode = bool(report_dict.get("comparison_mode", False))

    lines: list[str] = [
        "# FloodNet Sel Etki Analizi Durum Raporu",
        "",
        "| Alan | Değer |",
        "| :--- | :--- |",
        f"| **Görüntü** | `{report_dict['image_name']}` |",
        f"| **Görüntü Kaynağı** | {report_dict['image_source']} |",
        f"| **Model** | `{report_dict['model_name']}` |",
        f"| **Izgara Çözünürlüğü** | `{report_dict['grid_size']}` ({summary['total_cells']} hücre) |",
        f"| **Ağırlıklar** | Su: {weights['water']}, Su Basmış Bina: {weights['building_flooded']}, Su Basmış Yol: {weights['road_flooded']} |",
        f"| **Risk Eşikleri** | Düşük < {thresholds['low']}, Orta {thresholds['low']}–{thresholds['high']}, Yüksek ≥ {thresholds['high']} |",
        f"| **Zemin Gerçeği (Ground Truth)** | {'Mevcut (Test Kümesi)' if report_dict['is_official_test_sample'] else 'Mevcut Değil (Harici Görüntü)'} |",
        "",
        "## 1. Analiz Özeti",
        "",
    ]

    if comparison_mode and "models" in report_dict:
        dl = report_dict["models"]["DeepLabV3+"]["summary"]
        un = report_dict["models"]["U-Net v2"]["summary"]
        comp = report_dict.get("comparison_summary", {})
        lines.extend(
            [
                "| Metrik | DeepLabV3+ | U-Net v2 |",
                "| :--- | :---: | :---: |",
                f"| **Ortalama Sel Etki Skoru** | {dl['mean_impact_score']:.4f} | {un['mean_impact_score']:.4f} |",
                f"| **Yüksek Riskli Hücre** | {dl['high_risk_cells']} | {un['high_risk_cells']} |",
                f"| **Orta Riskli Hücre** | {dl['medium_risk_cells']} | {un['medium_risk_cells']} |",
                f"| **Düşük Riskli Hücre** | {dl['low_risk_cells']} | {un['low_risk_cells']} |",
                "",
            ]
        )
        if comp.get("pixel_agreement_percent") is not None:
            lines.append(
                f"- **Modeller Arası Piksel Uyumu:** %{comp['pixel_agreement_percent']:.2f} "
                f"(Ortalama mutlak skor farkı: {comp['mean_abs_score_diff']:.4f})"
            )
            lines.append("")
    else:
        lines.extend(
            [
                f"- **Ortalama Sel Etki Skoru:** {summary['mean_impact_score']:.4f}",
                f"- **Yüksek Riskli Hücre Sayısı:** {summary['high_risk_cells']}",
                f"- **Orta Riskli Hücre Sayısı:** {summary['medium_risk_cells']}",
                f"- **Düşük Riskli Hücre Sayısı:** {summary['low_risk_cells']}",
                "",
            ]
        )

    top_cells = report_dict.get("top_priority_cells", [])
    lines.append("## 2. En Yüksek Öncelikli Bölgeler")
    lines.append("")
    if top_cells:
        lines.extend(
            [
                "| Hücre | Etki Skoru | Risk Seviyesi | Su Basmış Bina | Su Basmış Yol | Açık Su |",
                "| :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        cat_map = {"High": "Yüksek Risk", "Medium": "Orta Risk", "Low": "Düşük Risk"}
        for c in top_cells:
            cat_tr = cat_map.get(c["impact_category"] or "Low", "Düşük Risk")
            lines.append(
                f"| [{c['row']}, {c['col']}] | {c['impact_score']:.4f} | {cat_tr} | "
                f"%{c['building_flooded_percent']:.2f} | %{c['road_flooded_percent']:.2f} | %{c['water_percent']:.2f} |"
            )
    else:
        lines.append("Bu görüntüde sıfırın üzerinde sel etki skoru taşıyan hücre tespit edilmemiştir.")

    lines.extend(
        [
            "",
            "## 3. Metodolojik Sorumluluk Notu",
            "",
            report_dict["disclaimer"],
            "",
        ]
    )
    return "\n".join(lines)


def load_benchmark_data(reports_dir: Path | None = None) -> dict[str, Any]:
    """Güncel ve doğrulanmış resmi test metriklerini JSON/CSV kaynaklarından okur.

    Kaynaklar:
    - reports/deeplabv3_test_results.json (DeepLabV3+ nihai Epoch 11 test sonuçları)
    - reports/unet_v2_test_results.json (U-Net v2 nihai test sonuçları; eski v1 kullanılmaz)
    - reports/stage5_regional_metrics.json (448 görüntü bölgesel doğrulama)
    - reports/stage5_model_comparison.csv (4x4, 8x8, 16x16 özet tablo)
    """
    base = Path(reports_dir) if reports_dir else REPORTS_DIR
    dl_path = base / "deeplabv3_test_results.json"
    un_path = base / "unet_v2_test_results.json"
    reg_path = base / "stage5_regional_metrics.json"
    csv_path = base / "stage5_model_comparison.csv"

    dl = json.loads(dl_path.read_text(encoding="utf-8"))
    un = json.loads(un_path.read_text(encoding="utf-8"))
    reg = json.loads(reg_path.read_text(encoding="utf-8"))

    def _miou_9class(res: dict[str, Any]) -> float:
        per_cls = res["per_class_iou"]
        vals = [v for k, v in per_cls.items() if not k.startswith("0_")]
        return float(np.mean(vals)) if vals else 0.0

    def _flood_score(res: dict[str, Any]) -> float:
        if "flood_score" in res:
            return float(res["flood_score"])
        miou = float(res["mIoU"])
        bld = float(res["per_class_iou"]["1_Building-Flooded"])
        road = float(res["per_class_iou"]["3_Road-Flooded"])
        return float((miou + 2.0 * bld + 2.0 * road) / 5.0)

    dl_8x8 = reg["models"]["DeepLabV3+"]["8x8"]["metrics"]
    un_8x8 = reg["models"]["U-Net v2"]["8x8"]["metrics"]

    return {
        "num_test_images": int(reg.get("num_test_images", 448)),
        "deeplab": {
            "overall_accuracy": float(dl["overall_accuracy"]),
            "mIoU": float(dl["mIoU"]),
            "mIoU_9class": _miou_9class(dl),
            "mDice": float(dl["mDice"]),
            "flood_score": _flood_score(dl),
            "building_flooded_iou": float(dl["per_class_iou"]["1_Building-Flooded"]),
            "road_flooded_iou": float(dl["per_class_iou"]["3_Road-Flooded"]),
            "water_iou": float(dl["per_class_iou"]["5_Water"]),
            "per_class_iou": {k: float(v) for k, v in dl["per_class_iou"].items()},
            "spearman_8x8": float(dl_8x8["spearman_correlation"]),
            "kappa_8x8": float(dl_8x8["cohens_kappa"]),
            "category_accuracy_8x8": float(dl_8x8["accuracy"]),
            "score_mae_8x8": float(dl_8x8["impact_score_mae"]),
        },
        "unet_v2": {
            "overall_accuracy": float(un["overall_accuracy"]),
            "mIoU": float(un["mIoU"]),
            "mIoU_9class": _miou_9class(un),
            "mDice": float(un["mDice"]),
            "flood_score": _flood_score(un),
            "building_flooded_iou": float(un["per_class_iou"]["1_Building-Flooded"]),
            "road_flooded_iou": float(un["per_class_iou"]["3_Road-Flooded"]),
            "water_iou": float(un["per_class_iou"]["5_Water"]),
            "per_class_iou": {k: float(v) for k, v in un["per_class_iou"].items()},
            "spearman_8x8": float(un_8x8["spearman_correlation"]),
            "kappa_8x8": float(un_8x8["cohens_kappa"]),
            "category_accuracy_8x8": float(un_8x8["accuracy"]),
            "score_mae_8x8": float(un_8x8["impact_score_mae"]),
        },
        "sensitivity_analysis_8x8": reg.get("sensitivity_analysis_8x8", {}),
        "regional_csv_path": csv_path,
    }
