"""Bölgesel Izgara (Grid) Analiz Motoru — FloodNet.

Bu modül:
- $H \times W$ boyutundaki semantik segmentasyon maskelerini (Ground Truth veya model tahmini)
  düzenli hücrelere (ör. 4x4, 8x8, 16x16) böler.
- Her hücre için piksel sınırlarını, toplam piksel sayısını, su (Water),
  su basmış bina (Building-Flooded) ve su basmış yol (Road-Flooded) sınıflarının
  piksel sayılarını ve oranlarını hesaplar.
- Görüntü boyutunun grid boyutuna tam bölünmediği durumları hücrelerin piksel sayısını
  dengeli biçimde paylaştırarak (artık piksel kaybı olmadan) güvenle destekler.
- Tüm hücrelerin piksel toplamının görüntünün tüm piksellerini eksiksiz kapsadığını doğrular.
- Sınıf ID değerlerini 'src.data.classes' modülünden alır; sihirli sayılar kullanmaz.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from src.data.classes import (
    CLASS_BUILDING_FLOODED,
    CLASS_ROAD_FLOODED,
    CLASS_WATER,
    NUM_CANDIDATE_CLASSES,
    class_name,
)


@dataclass
class CellData:
    """Tek bir grid hücresinin mekânsal ve istatistiksel verileri."""

    row: int
    col: int
    bounds: tuple[int, int, int, int]  # (y_min, y_max, x_min, x_max)
    pixel_count: int
    water_count: int
    water_fraction: float
    building_flooded_count: int
    building_flooded_fraction: float
    road_flooded_count: int
    road_flooded_fraction: float
    class_counts: dict[int, int] = field(default_factory=dict)
    class_fractions: dict[int, float] = field(default_factory=dict)
    impact_score: float | None = None
    impact_category: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Hücre verilerini JSON serileştirilebilir sözlüğe dönüştürür."""
        return {
            "row": self.row,
            "col": self.col,
            "bounds": {
                "y_min": self.bounds[0],
                "y_max": self.bounds[1],
                "x_min": self.bounds[2],
                "x_max": self.bounds[3],
            },
            "pixel_count": self.pixel_count,
            "water_count": self.water_count,
            "water_fraction": round(self.water_fraction, 6),
            "building_flooded_count": self.building_flooded_count,
            "building_flooded_fraction": round(self.building_flooded_fraction, 6),
            "road_flooded_count": self.road_flooded_count,
            "road_flooded_fraction": round(self.road_flooded_fraction, 6),
            "impact_score": round(self.impact_score, 6) if self.impact_score is not None else None,
            "impact_category": self.impact_category,
            "class_counts": {str(k): v for k, v in self.class_counts.items()},
            "class_fractions": {str(k): round(v, 6) for k, v in self.class_fractions.items()},
        }


@dataclass
class GridAnalysisResult:
    """Tüm ızgaranın analiz çıktısı ve özet matrisleri."""

    grid_size: tuple[int, int]  # (rows, cols)
    image_shape: tuple[int, int]  # (height, width)
    total_pixels: int
    cells: list[CellData]

    def __post_init__(self) -> None:
        # Hızlı erişim için 2D indeksleme tablosu
        self._cell_map: dict[tuple[int, int], CellData] = {
            (c.row, c.col): c for c in self.cells
        }

    def get_cell(self, row: int, col: int) -> CellData:
        """Belirtilen satır ve sütundaki hücreyi döndürür."""
        if (row, col) not in self._cell_map:
            raise IndexError(f"Geçersiz hücre konumu: ({row}, {col}). Izgara boyutu: {self.grid_size}")
        return self._cell_map[(row, col)]

    @property
    def water_fraction_matrix(self) -> np.ndarray:
        """Su oranlarını [rows, cols] numpy matrisi olarak döndürür."""
        rows, cols = self.grid_size
        mat = np.zeros((rows, cols), dtype=np.float64)
        for c in self.cells:
            mat[c.row, c.col] = c.water_fraction
        return mat

    @property
    def building_flooded_fraction_matrix(self) -> np.ndarray:
        """Su basmış bina oranlarını [rows, cols] numpy matrisi olarak döndürür."""
        rows, cols = self.grid_size
        mat = np.zeros((rows, cols), dtype=np.float64)
        for c in self.cells:
            mat[c.row, c.col] = c.building_flooded_fraction
        return mat

    @property
    def road_flooded_fraction_matrix(self) -> np.ndarray:
        """Su basmış yol oranlarını [rows, cols] numpy matrisi olarak döndürür."""
        rows, cols = self.grid_size
        mat = np.zeros((rows, cols), dtype=np.float64)
        for c in self.cells:
            mat[c.row, c.col] = c.road_flooded_fraction
        return mat

    @property
    def impact_score_matrix(self) -> np.ndarray:
        """Sel etki skorlarını [rows, cols] numpy matrisi olarak döndürür (atanmamışsa NaN)."""
        rows, cols = self.grid_size
        mat = np.full((rows, cols), np.nan, dtype=np.float64)
        for c in self.cells:
            if c.impact_score is not None:
                mat[c.row, c.col] = c.impact_score
        return mat

    @property
    def impact_category_matrix(self) -> list[list[str | None]]:
        """Kategori adlarını 2D liste olarak döndürür."""
        rows, cols = self.grid_size
        mat: list[list[str | None]] = [[None for _ in range(cols)] for _ in range(rows)]
        for c in self.cells:
            mat[c.row][c.col] = c.impact_category
        return mat

    def to_dict(self) -> dict[str, Any]:
        """Tüm sonuçları JSON uyumlu sözlük olarak döndürür."""
        return {
            "grid_size": list(self.grid_size),
            "image_shape": list(self.image_shape),
            "total_pixels": self.total_pixels,
            "cell_count": len(self.cells),
            "cells": [c.to_dict() for c in self.cells],
        }

    def to_json(self, indent: int = 2) -> str:
        """Sonuçları biçimlendirilmiş JSON stringi olarak döndürür."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class GridAnalyzer:
    """Görüntü ve maske üzerinde ızgara tabanlı mekânsal analiz motoru."""

    SUPPORTED_GRID_SIZES: tuple[int, ...] = (4, 8, 16)

    def __init__(
        self,
        grid_size: int | tuple[int, int] = 8,
        num_classes: int = NUM_CANDIDATE_CLASSES,
        strict_size: bool = False,
    ) -> None:
        """
        Args:
            grid_size: Izgara boyutu (tek int verilirse kare ızgara ör. 8 -> (8, 8)).
            num_classes: Beklenen sınıf sayısı (varsayılan: 10).
            strict_size: True ise yalnızca SUPPORTED_GRID_SIZES (4, 8, 16) kabul edilir.
        """
        if isinstance(grid_size, int):
            self.grid_size = (grid_size, grid_size)
        elif isinstance(grid_size, (tuple, list)) and len(grid_size) == 2:
            self.grid_size = (int(grid_size[0]), int(grid_size[1]))
        else:
            raise ValueError(f"Geçersiz grid_size formatı: {grid_size}. Tek int veya (rows, cols) olmalıdır.")

        rows, cols = self.grid_size
        if rows <= 0 or cols <= 0:
            raise ValueError(f"Grid boyutları pozitif tam sayı olmalıdır! Verilen: {self.grid_size}")

        if strict_size:
            if rows not in self.SUPPORTED_GRID_SIZES or cols not in self.SUPPORTED_GRID_SIZES:
                raise ValueError(
                    f"Desteklenmeyen grid boyutu: {self.grid_size}. Desteklenenler: {self.SUPPORTED_GRID_SIZES}"
                )

        self.num_classes = num_classes

    def _compute_split_indices(self, length: int, num_splits: int) -> list[tuple[int, int]]:
        """Boyutu tam bölünmese bile hiç piksel atlamadan ve örtüşmeden sınırları hesaplar."""
        if num_splits > length:
            raise ValueError(
                f"Izgara hücre sayısı ({num_splits}), görüntü boyutundan ({length}) büyük olamaz!"
            )
        indices = np.array_split(np.arange(length), num_splits)
        bounds = []
        for arr in indices:
            bounds.append((int(arr[0]), int(arr[-1]) + 1))
        return bounds

    def analyze(self, mask: np.ndarray | torch.Tensor) -> GridAnalysisResult:
        """Segmentasyon maskesini ızgaraya bölerek hücre istatistiklerini hesaplar.

        Args:
            mask: [H, W] boyutunda sınıf ID'lerini içeren tamsayı maske (numpy array veya torch.Tensor).

        Returns:
            GridAnalysisResult nesnesi.
        """
        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()

        if mask.ndim != 2:
            raise ValueError(f"Maske 2 boyutlu [H, W] olmalıdır! Verilen boyut: {mask.shape}")

        height, width = mask.shape
        grid_rows, grid_cols = self.grid_size

        row_bounds = self._compute_split_indices(height, grid_rows)
        col_bounds = self._compute_split_indices(width, grid_cols)

        cells: list[CellData] = []
        accumulated_pixels = 0

        for r_idx, (y_min, y_max) in enumerate(row_bounds):
            for c_idx, (x_min, x_max) in enumerate(col_bounds):
                cell_slice = mask[y_min:y_max, x_min:x_max]
                cell_pixel_count = cell_slice.size
                accumulated_pixels += cell_pixel_count

                # Sınıf frekans sayımı (bincount)
                flat_slice = cell_slice.ravel()
                # Geçerli sınıf ID filtreleme
                valid = (flat_slice >= 0) & (flat_slice < self.num_classes)
                counts = np.bincount(flat_slice[valid], minlength=self.num_classes)

                class_counts = {cls_id: int(counts[cls_id]) for cls_id in range(self.num_classes)}
                class_fractions = {
                    cls_id: float(counts[cls_id] / cell_pixel_count) if cell_pixel_count > 0 else 0.0
                    for cls_id in range(self.num_classes)
                }

                # Kritik sel sınıflarının ayrıştırılması
                water_cnt = class_counts.get(CLASS_WATER, 0)
                water_frac = class_fractions.get(CLASS_WATER, 0.0)

                bld_flood_cnt = class_counts.get(CLASS_BUILDING_FLOODED, 0)
                bld_flood_frac = class_fractions.get(CLASS_BUILDING_FLOODED, 0.0)

                road_flood_cnt = class_counts.get(CLASS_ROAD_FLOODED, 0)
                road_flood_frac = class_fractions.get(CLASS_ROAD_FLOODED, 0.0)

                cell_data = CellData(
                    row=r_idx,
                    col=c_idx,
                    bounds=(y_min, y_max, x_min, x_max),
                    pixel_count=cell_pixel_count,
                    water_count=water_cnt,
                    water_fraction=water_frac,
                    building_flooded_count=bld_flood_cnt,
                    building_flooded_fraction=bld_flood_frac,
                    road_flooded_count=road_flood_cnt,
                    road_flooded_fraction=road_flood_frac,
                    class_counts=class_counts,
                    class_fractions=class_fractions,
                )
                cells.append(cell_data)

        # Doğrulama: Tüm hücrelerin piksel toplamı, görüntünün toplam pikseline eşit mi?
        expected_total_pixels = height * width
        if accumulated_pixels != expected_total_pixels:
            raise RuntimeError(
                f"Hücre piksel toplamı ({accumulated_pixels}) görüntü piksel sayısına ({expected_total_pixels}) eşit değil!"
            )

        return GridAnalysisResult(
            grid_size=(grid_rows, grid_cols),
            image_shape=(height, width),
            total_pixels=accumulated_pixels,
            cells=cells,
        )
