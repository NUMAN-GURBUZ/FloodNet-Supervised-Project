"""Semantik Segmentasyon Değerlendirme Metrikleri — FloodNet.

Bu modül:
- Konfüzyon Matrisi (Confusion Matrix) tabanlı küresel metrik biriktirme
- mIoU (Mean Intersection over Union)
- Sınıf bazlı IoU (Per-class IoU - özellikle Building-Flooded, Road-Flooded, Water)
- mDice (F1-Score)
- Macro Precision ve Macro Recall
- Piksel Doğruluğu (Overall Accuracy)
sağlar.
"""
from __future__ import annotations

import numpy as np
import torch

from src.data.classes import README_CLASS_ORDER, class_name


class SegmentationMetrics:
    """Doğrulama ve test kümeleri için küresel konfüzyon matrisi tabanlı metrik hesaplayıcı."""

    def __init__(self, num_classes: int = 10) -> None:
        self.num_classes = num_classes
        self.reset()

    def reset(self) -> None:
        """Konfüzyon matrisini sıfırlar."""
        self.conf_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray) -> None:
        """Bir batch'in tahmin ve zemin gerçeğini matrise ekler.

        Args:
            preds: [B, H, W] veya [H, W] tahmin edilen sınıf ID'leri.
            targets: [B, H, W] veya [H, W] zemin gerçekleri.
        """
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        p = preds.ravel()
        t = targets.ravel()

        # Geçerli aralık filtresi (0..num_classes-1)
        valid = (t >= 0) & (t < self.num_classes) & (p >= 0) & (p < self.num_classes)
        p = p[valid]
        t = t[valid]

        # bincount ile hızlı 2D matris biriktirme
        bins = self.num_classes * t + p
        cm = np.bincount(bins, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)
        self.conf_matrix += cm

    def compute(self) -> dict[str, float | dict[str, float]]:
        """Tüm metrikleri hesaplar ve yapılandırılmış sözlük olarak döndürür."""
        cm = self.conf_matrix.astype(np.float64)

        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        total_pixels = cm.sum()

        # Piksel Doğruluğu (Overall Pixel Accuracy)
        pixel_acc = tp.sum() / max(1.0, total_pixels)

        # Sınıf bazlı IoU = TP / (TP + FP + FN)
        denominator = tp + fp + fn
        iou_per_class = np.where(denominator > 0, tp / np.maximum(1.0, denominator), np.nan)

        # Sınıf bazlı Dice = 2*TP / (2*TP + FP + FN)
        dice_denominator = 2 * tp + fp + fn
        dice_per_class = np.where(dice_denominator > 0, (2.0 * tp) / np.maximum(1.0, dice_denominator), np.nan)

        # Precision & Recall
        prec_denom = tp + fp
        rec_denom = tp + fn
        precision_per_class = np.where(prec_denom > 0, tp / np.maximum(1.0, prec_denom), np.nan)
        recall_per_class = np.where(rec_denom > 0, tp / np.maximum(1.0, rec_denom), np.nan)

        # Yalnızca veri setinde mevcut sınıfların ortalamasını al
        present_mask = ~np.isnan(iou_per_class)
        miou = float(np.nanmean(iou_per_class)) if np.any(present_mask) else 0.0
        mdice = float(np.nanmean(dice_per_class)) if np.any(present_mask) else 0.0
        mprec = float(np.nanmean(precision_per_class)) if np.any(present_mask) else 0.0
        mrec = float(np.nanmean(recall_per_class)) if np.any(present_mask) else 0.0

        per_class_iou = {}
        per_class_dice = {}
        for c in range(self.num_classes):
            name = class_name(c)
            per_class_iou[f"{c}_{name}"] = float(iou_per_class[c]) if not np.isnan(iou_per_class[c]) else 0.0
            per_class_dice[f"{c}_{name}"] = float(dice_per_class[c]) if not np.isnan(dice_per_class[c]) else 0.0

        return {
            "overall_accuracy": float(pixel_acc),
            "mIoU": miou,
            "mDice": mdice,
            "macro_precision": mprec,
            "macro_recall": mrec,
            "per_class_iou": per_class_iou,
            "per_class_dice": per_class_dice,
        }
