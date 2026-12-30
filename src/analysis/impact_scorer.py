"""Sel Etki Skoru (Impact Score) ve Önceliklendirme Motoru — FloodNet.

Bu modül:
- Grid analiz motorundan elde edilen hücre bazlı sınıf oranlarını (Water, Building-Flooded, Road-Flooded)
  kullanarak her bir hücre için 0.0 ile 1.0 arasında bir Sel Etki Skoru (Impact Score) hesaplar.
- Hücreleri öncelik eşiklerine (Düşük, Orta, Yüksek) göre kategorize eder.
- Ağırlıkların ve risk eşiklerinin esnek biçimde yapılandırılmasını sağlar.
- Ağırlıkların toplamının 1.0 olduğunu doğrular ve geçersiz durumlarda açıklayıcı hatalar fırlatır.

========================================================================================
ÖNEMLİ BİLİMSEL, TEKNİK VE ETİK AÇIKLAMA:
Bu skor; binaların yapısal hasar durumunu, çökme tehlikesini, can kaybı ihtimalini veya
resmi seyrüsefer / tahliye fizibilitesini gösteren bir gerçek dünya afet ölçümü DEĞİLDİR.
Hava fotoğraflarından üretilen piksel düzeyindeki semantik segmentasyon maskelerine dayalı,
görüntü tabanlı GÖRELİ bir önceliklendirme ve karar destek göstergesidir.
========================================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from src.analysis.grid import CellData, GridAnalysisResult


class ImpactCategory(str, Enum):
    """Sel etki / göreli risk kategorileri."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


@dataclass
class ImpactWeights:
    """Sel etki skoru bileşen ağırlıkları.

    Varsayılan Değerler:
        w_water = 0.20        (Doğal / taşkın su kütlesi)
        w_bld_flood = 0.45    (İnsanların mahsur kalabileceği su basmış binalar)
        w_road_flood = 0.35   (Ulaşımı ve kurtarma erişimini engelleyen su basmış yollar)
    """

    w_water: float = 0.20
    w_bld_flood: float = 0.45
    w_road_flood: float = 0.35

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, tolerance: float = 1e-5) -> None:
        """Ağırlıkların geçerliliğini ve toplamının 1.0 olduğunu denetler."""
        if any(w < 0.0 for w in (self.w_water, self.w_bld_flood, self.w_road_flood)):
            raise ValueError(
                f"Ağırlıklar negatif olamaz! Verilen değerler: "
                f"water={self.w_water}, bld_flood={self.w_bld_flood}, road_flood={self.w_road_flood}"
            )

        total = self.w_water + self.w_bld_flood + self.w_road_flood
        if abs(total - 1.0) > tolerance:
            raise ValueError(
                f"Ağırlıkların toplamı 1.0 olmalıdır! Mevcut toplam: {total:.6f} "
                f"(w_water={self.w_water}, w_bld_flood={self.w_bld_flood}, w_road_flood={self.w_road_flood})"
            )


@dataclass
class ImpactThresholds:
    """Öncelik seviyelerini belirleyen eşik değerleri.

    Varsayılan:
        Low: Score < 0.15
        Medium: 0.15 <= Score < 0.40
        High: Score >= 0.40
    """

    low_threshold: float = 0.15
    high_threshold: float = 0.40

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Eşik değerlerinin mantıksal aralığını denetler."""
        if not (0.0 <= self.low_threshold <= self.high_threshold <= 1.0):
            raise ValueError(
                f"Geçersiz eşik aralığı! 0.0 <= low_threshold <= high_threshold <= 1.0 şartı sağlanmalıdır. "
                f"Verilen: low={self.low_threshold}, high={self.high_threshold}"
            )


class ImpactScorer:
    """Hücre ve ızgara düzeyinde Sel Etki Skoru hesaplayıcı sınıfı."""

    def __init__(
        self,
        weights: ImpactWeights | None = None,
        thresholds: ImpactThresholds | None = None,
    ) -> None:
        self.weights = weights if weights is not None else ImpactWeights()
        self.thresholds = thresholds if thresholds is not None else ImpactThresholds()

    def compute_score(
        self,
        water_fraction: float,
        building_flooded_fraction: float,
        road_flooded_fraction: float,
    ) -> float:
        """Belirtilen oranlar üzerinden Sel Etki Skorunu hesaplar.

        Formül:
            Score = w_water * water_fraction + w_bld_flood * bld_fraction + w_road_flood * road_fraction

        Returns:
            0.0 ile 1.0 arasında kırpılmış (clamped) etki skoru.
        """
        score = (
            self.weights.w_water * water_fraction
            + self.weights.w_bld_flood * building_flooded_fraction
            + self.weights.w_road_flood * road_flooded_fraction
        )
        return float(np.clip(score, 0.0, 1.0))

    def categorize(self, score: float) -> str:
        """Etki skorunu öncelik kategorisine (Low, Medium, High) dönüştürür."""
        if score < self.thresholds.low_threshold:
            return ImpactCategory.LOW.value
        elif score < self.thresholds.high_threshold:
            return ImpactCategory.MEDIUM.value
        else:
            return ImpactCategory.HIGH.value

    def score_cell(self, cell: CellData) -> tuple[float, str]:
        """Tek bir hücrenin skorunu ve kategorisini hesaplayıp hücreyi günceller."""
        score = self.compute_score(
            water_fraction=cell.water_fraction,
            building_flooded_fraction=cell.building_flooded_fraction,
            road_flooded_fraction=cell.road_flooded_fraction,
        )
        category = self.categorize(score)
        cell.impact_score = score
        cell.impact_category = category
        return score, category

    def score_grid(self, grid_result: GridAnalysisResult) -> GridAnalysisResult:
        """Izgara sonucundaki tüm hücreleri sırayla puanlar ve sınıflandırır."""
        for cell in grid_result.cells:
            self.score_cell(cell)
        return grid_result
