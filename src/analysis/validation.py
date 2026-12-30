"""Bölgesel Doğrulama ve İstatistiksel Hata Metrikleri Modülü — FloodNet.

Bu modül:
- Zemin Gerçeği (Ground Truth) ve Model Tahmini (Prediction) maskelerinden
  hesaplanan hücre bazlı sınıf oranlarını (Water, Building-Flooded, Road-Flooded)
  ve Sel Etki Skorlarını karşılaştırır.
- Hücre bazında MAE ve RMSE metriklerini hesaplar.
- Sel Etki Skoru için Pearson ve Spearman korelasyon katsayılarını hesaplar
  (sıfır varyans ve sabit değerli dizilerde tanımsız durumları kontrol eder;
  yanıltıcı olarak 0 atamak yerine None/NaN döndürür).
- Low / Medium / High kategorileri için Konfüzyon Matrisi, Kategori Doğruluğu,
  Macro F1 ve Cohen's Kappa katsayısını hesaplar.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

from src.analysis.grid import GridAnalysisResult, GridAnalyzer
from src.analysis.impact_scorer import ImpactCategory, ImpactScorer, ImpactThresholds, ImpactWeights


def compute_mae(y_true: np.ndarray | Sequence[float], y_pred: np.ndarray | Sequence[float]) -> float:
    """Ortalama Mutlak Hata (Mean Absolute Error)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0 or yp.size == 0:
        return 0.0
    return float(np.mean(np.abs(yp - yt)))


def compute_rmse(y_true: np.ndarray | Sequence[float], y_pred: np.ndarray | Sequence[float]) -> float:
    """Kök Ortalama Kare Hata (Root Mean Squared Error)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0 or yp.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def compute_pearson_correlation(
    y_true: np.ndarray | Sequence[float], y_pred: np.ndarray | Sequence[float], eps: float = 1e-12
) -> float | None:
    """Pearson Doğrusal Korelasyon Katsayısı (r).

    Dizilerden en az birinin varyansı 0 ise (sabit dizi) korelasyon matematiksel
    olarak tanımsızdır. Bu durumda 0 döndürmek yerine None döndürülür.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size < 2 or yp.size < 2:
        return None

    std_t = np.std(yt)
    std_p = np.std(yp)

    # Sıfır varyans kontrolü (tanımsız durum)
    if std_t < eps or std_p < eps:
        return None

    mean_t = np.mean(yt)
    mean_p = np.mean(yp)
    cov = np.mean((yt - mean_t) * (yp - mean_p))
    r = cov / (std_t * std_p)
    return float(np.clip(r, -1.0, 1.0))


def compute_spearman_correlation(
    y_true: np.ndarray | Sequence[float], y_pred: np.ndarray | Sequence[float], eps: float = 1e-12
) -> float | None:
    """Spearman Sıra Korelasyon Katsayısı (rho).

    Bağlı (tied) rank'leri destekler. Sıfır varyans durumunda None döndürür.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size < 2 or yp.size < 2:
        return None

    def _rank_data(arr: np.ndarray) -> np.ndarray:
        sorter = np.argsort(arr)
        inv = np.empty(sorter.size, dtype=np.intp)
        inv[sorter] = np.arange(sorter.size, dtype=np.intp)

        arr_sorted = arr[sorter]
        obs = np.r_[True, arr_sorted[1:] != arr_sorted[:-1]]
        dense = obs.cumsum()[inv]

        # Bağlı ranklerin ortalamasını al
        count = np.bincount(dense)
        cumsum = count.cumsum()
        return (cumsum[dense] + cumsum[dense - 1] + 1) / 2.0

    rank_t = _rank_data(yt)
    rank_p = _rank_data(yp)
    return compute_pearson_correlation(rank_t, rank_p, eps=eps)


def compute_categorical_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    categories: Sequence[str] = (ImpactCategory.LOW.value, ImpactCategory.MEDIUM.value, ImpactCategory.HIGH.value),
) -> dict[str, Any]:
    """Konfüzyon Matrisi, Doğruluk, Macro F1 ve Cohen's Kappa hesaplar."""
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    num_cats = len(categories)

    cm = np.zeros((num_cats, num_cats), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t in cat_to_idx and p in cat_to_idx:
            cm[cat_to_idx[t], cat_to_idx[p]] += 1

    total_samples = int(np.sum(cm))
    if total_samples == 0:
        return {
            "confusion_matrix": cm.tolist(),
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "cohens_kappa": 0.0,
            "per_class_f1": {cat: 0.0 for cat in categories},
        }

    # Accuracy
    accuracy = float(np.trace(cm) / total_samples)

    # Per-class precision, recall, F1
    per_class_f1: dict[str, float] = {}
    f1_list = []
    for i, cat in enumerate(categories):
        tp = float(cm[i, i])
        fp = float(np.sum(cm[:, i]) - tp)
        fn = float(np.sum(cm[i, :]) - tp)
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        per_class_f1[cat] = float(f1)
        f1_list.append(f1)

    macro_f1 = float(np.mean(f1_list))

    # Cohen's Kappa
    # P_o = accuracy
    p_o = accuracy
    row_sums = np.sum(cm, axis=1)  # Gerçek dağılım
    col_sums = np.sum(cm, axis=0)  # Tahmin dağılımı
    p_e = float(np.sum(row_sums * col_sums) / (total_samples**2))

    if p_e >= 1.0 - 1e-12:
        kappa = 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    else:
        kappa = float((p_o - p_e) / (1.0 - p_e))

    return {
        "confusion_matrix": cm.tolist(),
        "categories": list(categories),
        "total_cells": total_samples,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "cohens_kappa": kappa,
    }


@dataclass
class RegionalValidationReport:
    """Bölgesel bilimsel doğrulama sonuç raporu veri yapısı."""

    model_name: str
    grid_size: tuple[int, int]
    num_images: int
    total_cells: int
    water_mae: float
    water_rmse: float
    building_flooded_mae: float
    building_flooded_rmse: float
    road_flooded_mae: float
    road_flooded_rmse: float
    impact_score_mae: float
    impact_score_rmse: float
    pearson_correlation: float | None
    spearman_correlation: float | None
    accuracy: float
    macro_f1: float
    cohens_kappa: float
    confusion_matrix: list[list[int]]
    per_class_f1: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON uyumlu sözlük çıktısı."""
        return {
            "model_name": self.model_name,
            "grid_size": list(self.grid_size),
            "num_images": self.num_images,
            "total_cells": self.total_cells,
            "metrics": {
                "water_mae": round(self.water_mae, 6),
                "water_rmse": round(self.water_rmse, 6),
                "building_flooded_mae": round(self.building_flooded_mae, 6),
                "building_flooded_rmse": round(self.building_flooded_rmse, 6),
                "road_flooded_mae": round(self.road_flooded_mae, 6),
                "road_flooded_rmse": round(self.road_flooded_rmse, 6),
                "impact_score_mae": round(self.impact_score_mae, 6),
                "impact_score_rmse": round(self.impact_score_rmse, 6),
                "pearson_correlation": round(self.pearson_correlation, 6) if self.pearson_correlation is not None else None,
                "spearman_correlation": round(self.spearman_correlation, 6) if self.spearman_correlation is not None else None,
                "accuracy": round(self.accuracy, 6),
                "macro_f1": round(self.macro_f1, 6),
                "cohens_kappa": round(self.cohens_kappa, 6),
            },
            "confusion_matrix": self.confusion_matrix,
            "per_class_f1": {k: round(v, 6) for k, v in self.per_class_f1.items()},
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class RegionalValidator:
    """Zemin Gerçeği ve Tahmin sonuçlarını ızgara üzerinde doğrulayan motor."""

    def __init__(
        self,
        grid_size: int | tuple[int, int] = 8,
        weights: ImpactWeights | None = None,
        thresholds: ImpactThresholds | None = None,
        model_name: str = "Model",
    ) -> None:
        self.grid_analyzer = GridAnalyzer(grid_size=grid_size)
        self.scorer = ImpactScorer(weights=weights, thresholds=thresholds)
        self.model_name = model_name

        self.gt_water_fracs: list[float] = []
        self.pred_water_fracs: list[float] = []
        self.gt_bld_fracs: list[float] = []
        self.pred_bld_fracs: list[float] = []
        self.gt_road_fracs: list[float] = []
        self.pred_road_fracs: list[float] = []
        self.gt_scores: list[float] = []
        self.pred_scores: list[float] = []
        self.gt_cats: list[str] = []
        self.pred_cats: list[str] = []

        self.num_images_processed = 0

    def reset(self) -> None:
        """Toplanan istatistikleri sıfırlar."""
        self.gt_water_fracs.clear()
        self.pred_water_fracs.clear()
        self.gt_bld_fracs.clear()
        self.pred_bld_fracs.clear()
        self.gt_road_fracs.clear()
        self.pred_road_fracs.clear()
        self.gt_scores.clear()
        self.pred_scores.clear()
        self.gt_cats.clear()
        self.pred_cats.clear()
        self.num_images_processed = 0

    def update(self, gt_mask: np.ndarray, pred_mask: np.ndarray) -> None:
        """Bir görüntü çifti için ızgara analizi yapıp hücre sonuçlarını biriktirir."""
        res_gt = self.grid_analyzer.analyze(gt_mask)
        res_pred = self.grid_analyzer.analyze(pred_mask)

        self.scorer.score_grid(res_gt)
        self.scorer.score_grid(res_pred)

        for cell_gt, cell_pred in zip(res_gt.cells, res_pred.cells):
            self.gt_water_fracs.append(cell_gt.water_fraction)
            self.pred_water_fracs.append(cell_pred.water_fraction)

            self.gt_bld_fracs.append(cell_gt.building_flooded_fraction)
            self.pred_bld_fracs.append(cell_pred.building_flooded_fraction)

            self.gt_road_fracs.append(cell_gt.road_flooded_fraction)
            self.pred_road_fracs.append(cell_pred.road_flooded_fraction)

            self.gt_scores.append(cell_gt.impact_score if cell_gt.impact_score is not None else 0.0)
            self.pred_scores.append(cell_pred.impact_score if cell_pred.impact_score is not None else 0.0)

            self.gt_cats.append(cell_gt.impact_category or ImpactCategory.LOW.value)
            self.pred_cats.append(cell_pred.impact_category or ImpactCategory.LOW.value)

        self.num_images_processed += 1

    def compute(self) -> RegionalValidationReport:
        """Tüm biriken hücreler üzerinden toplu doğrulama raporunu hesaplar."""
        water_mae = compute_mae(self.gt_water_fracs, self.pred_water_fracs)
        water_rmse = compute_rmse(self.gt_water_fracs, self.pred_water_fracs)

        bld_mae = compute_mae(self.gt_bld_fracs, self.pred_bld_fracs)
        bld_rmse = compute_rmse(self.gt_bld_fracs, self.pred_bld_fracs)

        road_mae = compute_mae(self.gt_road_fracs, self.pred_road_fracs)
        road_rmse = compute_rmse(self.gt_road_fracs, self.pred_road_fracs)

        score_mae = compute_mae(self.gt_scores, self.pred_scores)
        score_rmse = compute_rmse(self.gt_scores, self.pred_scores)

        pearson = compute_pearson_correlation(self.gt_scores, self.pred_scores)
        spearman = compute_spearman_correlation(self.gt_scores, self.pred_scores)

        cat_metrics = compute_categorical_metrics(self.gt_cats, self.pred_cats)

        return RegionalValidationReport(
            model_name=self.model_name,
            grid_size=self.grid_analyzer.grid_size,
            num_images=self.num_images_processed,
            total_cells=len(self.gt_scores),
            water_mae=water_mae,
            water_rmse=water_rmse,
            building_flooded_mae=bld_mae,
            building_flooded_rmse=bld_rmse,
            road_flooded_mae=road_mae,
            road_flooded_rmse=road_rmse,
            impact_score_mae=score_mae,
            impact_score_rmse=score_rmse,
            pearson_correlation=pearson,
            spearman_correlation=spearman,
            accuracy=cat_metrics["accuracy"],
            macro_f1=cat_metrics["macro_f1"],
            cohens_kappa=cat_metrics["cohens_kappa"],
            confusion_matrix=cat_metrics["confusion_matrix"],
            per_class_f1=cat_metrics["per_class_f1"],
            metadata={
                "weights": asdict(self.scorer.weights),
                "thresholds": asdict(self.scorer.thresholds),
            },
        )
