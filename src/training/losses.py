"""Kayıp Fonksiyonları (Loss Functions) — FloodNet Semantik Segmentasyon (İyileştirilmiş Sürüm).

Bu modül:
1. Sınıf Ağırlıklı Cross Entropy (Güçlendirilmiş Sel Sınıfı Ağırlıkları)
2. Sınıf Ağırlıklı Çok Sınıflı Dice Kaybı (Weighted Multi-Class Dice Loss)
3. Focal Loss (Zor Örnek Odaklı Kayıp Fonksiyonu, gamma=2.0)
4. İyileştirilmiş Birleşik Kayıp Fonksiyonu (Improved Combined Loss)
sağlar.

Hata Analizi Bulguları Doğrultusunda:
- Building-Flooded (Sınıf 1): %75.4 oranında Building-Non-Flooded ile karıştırılıyor -> Ağırlık 3.5'e yükseltildi.
- Road-Flooded (Sınıf 3): %69.1 oranında Water ile karıştırılıyor -> Ağırlık 3.5'e yükseltildi.
- Grass (Sınıf 9): Piksellerin %55.7'sini oluşturduğu için ağırlığı 0.2'ye düşürüldü.
- Tree (Sınıf 6): Piksellerin %17.5'ini oluşturduğu için ağırlığı 0.4'e düşürüldü.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import REPORTS_DIR


def get_improved_class_weights(device: torch.device | str = "cpu") -> torch.Tensor:
    """Sel sınıflarını (Building-Flooded ve Road-Flooded) öğrenmeyi önceleyen optimize ağırlıklar."""
    # Sınıflar:
    # 0: Background
    # 1: Building-Flooded (KRİTİK)
    # 2: Building-Non-Flooded
    # 3: Road-Flooded (KRİTİK)
    # 4: Road-Non-Flooded
    # 5: Water
    # 6: Tree
    # 7: Vehicle
    # 8: Pool
    # 9: Grass
    w_list = [
        1.0,   # 0: Background
        3.5,   # 1: Building-Flooded (Aşırı azınlık & %75 karışma önleme)
        1.0,   # 2: Building-Non-Flooded
        3.5,   # 3: Road-Flooded (Aşırı azınlık & %69 su ile karışma önleme)
        0.8,   # 4: Road-Non-Flooded
        0.6,   # 5: Water
        0.4,   # 6: Tree (Baskın sınıf bastırma)
        2.0,   # 7: Vehicle
        2.0,   # 8: Pool
        0.2,   # 9: Grass (Piksellerin %55.7'sini oluşturan baskın sınıf)
    ]
    return torch.tensor(w_list, dtype=torch.float32, device=device)


def get_default_class_weights(device: torch.device | str = "cpu") -> torch.Tensor:
    """Aşama 2'de hesaplanan ENet logaritmik sınıf ağırlıklarını yükler."""
    weights_file = REPORTS_DIR / "class_weights.json"
    if weights_file.exists():
        with open(weights_file, encoding="utf-8") as f:
            data = json.load(f)
        w_list = data["methods"]["enet_log"]["normalized_weights"]
    else:
        w_list = [1.2640, 1.2462, 0.9115, 0.9244, 0.6468, 0.3760, 0.2606, 2.1462, 2.1226, 0.1017]
    return torch.tensor(w_list, dtype=torch.float32, device=device)


class MultiClassDiceLoss(nn.Module):
    """Çok sınıflı segmentasyon için Ağırlıklı Dice Kayıp Fonksiyonu."""

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        smooth: float = 1.0,
        eps: float = 1e-7,
        ignore_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.class_weights = class_weights
        self.smooth = smooth
        self.eps = eps
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)  # [B, C, H, W]

        # One-hot çevrimi
        targets_one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth + self.eps)
        dice_loss = 1.0 - dice_score

        if self.ignore_index is not None and 0 <= self.ignore_index < num_classes:
            mask = torch.ones(num_classes, dtype=torch.bool, device=logits.device)
            mask[self.ignore_index] = False
            dice_loss = dice_loss[mask]
            weights = self.class_weights[mask] if self.class_weights is not None else None
        else:
            weights = self.class_weights

        if weights is not None:
            weights = weights.to(logits.device)
            weighted_dice_loss = (dice_loss * weights).sum() / (weights.sum() + self.eps)
            return weighted_dice_loss

        return dice_loss.mean()


class FocalLoss(nn.Module):
    """Çok sınıflı Focal Loss — Kolay örnekleri bastırır, zor sınıflara odaklanır."""

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Cross entropy terimi: -log(pt)
        ce_loss = F.nll_loss(log_probs, targets, weight=self.alpha, reduction="none")

        # pt terimi
        targets_one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()
        pt = (probs * targets_one_hot).sum(dim=1)

        focal_weight = (1.0 - pt) ** self.gamma
        focal_loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class CombinedLoss(nn.Module):
    """Geliştirilmiş Sınıf Ağırlıklı Cross Entropy / Focal Loss ve Dice Kaybı Birleşimi."""

    def __init__(
        self,
        weights: Optional[torch.Tensor] = None,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        use_focal: bool = False,
        focal_gamma: float = 2.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.use_focal = use_focal

        if use_focal:
            self.ce_loss = FocalLoss(alpha=weights, gamma=focal_gamma)
        else:
            self.ce_loss = nn.CrossEntropyLoss(weight=weights)

        self.dice_loss = MultiClassDiceLoss(class_weights=weights, smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        total = self.ce_weight * ce + self.dice_weight * dice

        details = {
            "loss_total": float(total.item()),
            "loss_ce": float(ce.item()),
            "loss_dice": float(dice.item()),
        }
        return total, details


def get_loss_criterion(
    weights: Optional[torch.Tensor] = None,
    loss_type: str = "improved_combined",
    device: str = "cpu",
    use_focal: bool = False,
) -> nn.Module:
    """Belirtilen türde kayıp fonksiyonunu döndürür."""
    dev = torch.device(device)
    if weights is None:
        if "improved" in loss_type:
            weights = get_improved_class_weights(device=dev)
        else:
            weights = get_default_class_weights(device=dev)
    else:
        weights = weights.to(dev)

    if loss_type == "ce":
        return nn.CrossEntropyLoss(weight=weights)
    elif loss_type == "focal":
        return FocalLoss(alpha=weights, gamma=2.0)
    elif loss_type == "dice":
        return MultiClassDiceLoss(class_weights=weights)
    elif loss_type in ("combined", "improved_combined"):
        return CombinedLoss(weights=weights, ce_weight=1.0, dice_weight=1.0, use_focal=use_focal)
    else:
        raise ValueError(f"Bilinmeyen kayıp türü: {loss_type}")
