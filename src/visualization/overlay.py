"""Bölgesel Etki Isı Haritası ve Şeffaf Kaplama (Overlay) Modülü — FloodNet.

Bu modül:
- Semantik segmentasyon maskelerini resmi sınıf paletiyle renklendirir.
- Orijinal hava fotoğrafı üzerine Düşük (Yeşil), Orta (Turuncu) ve Yüksek (Kırmızı)
  risk kategorilerini şeffaf (alpha blending) olarak bindirir.
- Izgara çizgilerini ve hücre indeks/skor yazılarını açılıp kapatılabilir katmanlar halinde çizer.
- U-Net v2 ile DeepLabV3+ arasındaki hücre bazlı skor farkını (|Delta Score|) gösteren
  fark haritası kaplamalarını üretir.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.analysis.grid import GridAnalysisResult
from src.analysis.impact_scorer import ImpactCategory
from src.data.classes import UNKNOWN_COLOR, VIS_PALETTE

# Risk Kategori Renkleri (RGB formatında uint8)
CATEGORY_COLORS: dict[str, tuple[int, int, int]] = {
    ImpactCategory.LOW.value: (46, 204, 113),      # Canlı Zümrüt Yeşili (Low)
    ImpactCategory.MEDIUM.value: (230, 126, 34),   # Turuncu (Medium)
    ImpactCategory.HIGH.value: (231, 76, 60),      # Parlak Kırmızı (High - Acil Öncelik)
}


def colorize_segmentation_mask(mask: np.ndarray) -> np.ndarray:
    """[H, W] int maskesini [H, W, 3] RGB renklendirilmiş maskeye çevirir."""
    if mask.ndim != 2:
        raise ValueError(f"Maske 2 boyutlu [H, W] olmalıdır! Verilen boyut: {mask.shape}")

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for c_id, color in VIS_PALETTE.items():
        color_mask[mask == c_id] = color

    # Palette dışında kalan bilinmeyen ID'ler
    known_mask = np.isin(mask, list(VIS_PALETTE.keys()))
    color_mask[~known_mask] = UNKNOWN_COLOR
    return color_mask


def generate_diff_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Doğru pikselleri nötr gri, hatalı pikselleri kırmızı tonunda gösteren piksel hata haritası."""
    diff = np.zeros((*pred.shape, 3), dtype=np.uint8)
    correct = (pred == target)
    diff[correct] = (90, 90, 90)           # Doğru pikseller nötr koyu gri
    diff[~correct] = (235, 45, 45)         # Hatalı pikseller parlak kırmızı
    return diff


def create_impact_overlay(
    image: np.ndarray,
    grid_result: GridAnalysisResult,
    alpha: float = 0.40,
    show_grid: bool = True,
    show_labels: bool = True,
    label_mode: str = "score",  # 'score', 'index' ('R0C1'), veya 'both'
    grid_color: tuple[int, int, int] = (255, 255, 255),
    grid_thickness: int = 1,
    highlight_cell: tuple[int, int] | None = None,
) -> np.ndarray:
    """Orijinal görüntü üzerine şeffaf etki ısı haritası ve ızgara kaplaması çizer.

    Args:
        image: [H, W, 3] RGB orijinal hava fotoğrafı (uint8).
        grid_result: Sel etki skorları hesaplanmış GridAnalysisResult nesnesi.
        alpha: Renk şeffaflık katsayısı (0.0 = tamamen şeffaf, 1.0 = opak).
        show_grid: Izgara sınır çizgilerinin çizilip çizilmeyeceği.
        show_labels: Hücre üzerinde metin yazılıp yazılmayacağı.
        label_mode: 'score', 'index' veya 'both'.
        grid_color: Izgara sınır çizgi rengi RGB (varsayılan: Beyaz).
        grid_thickness: Çizgi kalınlığı.
        highlight_cell: (row, col) olarak seçilen ve parlak çerçeveyle vurgulanacak hücre.

    Returns:
        [H, W, 3] RGB formatında birleştirilmiş görüntü.
    """
    if image.shape[:2] != grid_result.image_shape:
        # Görüntü boyutunu grid sonucuna uyarla
        image = cv2.resize(image, (grid_result.image_shape[1], grid_result.image_shape[0]))

    overlay = image.copy()

    # 1. Hücre Renk Kaplaması
    for cell in grid_result.cells:
        y_min, y_max, x_min, x_max = cell.bounds
        cat = cell.impact_category or ImpactCategory.LOW.value
        color = CATEGORY_COLORS.get(cat, (100, 100, 100))

        # Dikdörtgen alanı kategori rengiyle doldur
        overlay[y_min:y_max, x_min:x_max] = color

    # Alpha blending ile şeffaf birleştirme
    blended = cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)

    # 2. Izgara Çizgileri ve Metinler
    rows, cols = grid_result.grid_size
    h, w = grid_result.image_shape

    # Font ölçeğini hücre boyutuna göre dinamik ayarla
    cell_h = h / rows
    cell_w = w / cols
    font_scale = max(0.28, min(0.65, min(cell_h, cell_w) / 120.0))
    text_thickness = 1 if font_scale < 0.45 else 2

    for cell in grid_result.cells:
        y_min, y_max, x_min, x_max = cell.bounds

        if show_grid:
            # Izgara sınır çizgisi
            cv2.rectangle(
                blended,
                (x_min, y_min),
                (x_max, y_max),
                grid_color,
                thickness=grid_thickness,
            )

        if show_labels:
            # Etiket metnini belirle
            score = cell.impact_score if cell.impact_score is not None else 0.0
            if label_mode == "score":
                text = f"{score:.2f}"
            elif label_mode == "index":
                text = f"{cell.row},{cell.col}"
            else:
                text = f"({cell.row},{cell.col}) {score:.2f}"

            # Metin boyutunu alıp hücre ortasına/sol üstüne yerleştir
            text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
            tx = x_min + max(2, int((cell_w - text_size[0]) / 2))
            ty = y_min + max(text_size[1] + 2, int((cell_h + text_size[1]) / 2))

            # Yüksek kontrastlı okunurluk için siyah gölge + beyaz yazı
            cv2.putText(
                blended,
                text,
                (tx + 1, ty + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                thickness=text_thickness + 1,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                blended,
                text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness=text_thickness,
                lineType=cv2.LINE_AA,
            )

    # 3. Vurgulanan Hücre Çerçevesi (Opsiyonel)
    if highlight_cell is not None:
        try:
            target_cell = grid_result.get_cell(highlight_cell[0], highlight_cell[1])
            y_min, y_max, x_min, x_max = target_cell.bounds
            # Çift parlak çerçeve: Dış cyan (56, 189, 248) 3px, iç beyaz 1px
            cv2.rectangle(blended, (x_min, y_min), (x_max, y_max), (56, 189, 248), 3)
            cv2.rectangle(blended, (x_min + 2, y_min + 2), (x_max - 2, y_max - 2), (255, 255, 255), 1)
        except Exception:
            pass

    return blended


def create_delta_impact_overlay(
    image: np.ndarray,
    grid_unet: GridAnalysisResult,
    grid_deeplab: GridAnalysisResult,
    alpha: float = 0.50,
    show_grid: bool = True,
    show_labels: bool = True,
) -> np.ndarray:
    """U-Net ve DeepLabV3+ etki skorları arasındaki mutlak farkı (|Delta Score|) gösteren kaplama."""
    if grid_unet.grid_size != grid_deeplab.grid_size:
        raise ValueError("Her iki modelin ızgara boyutları eşit olmalıdır!")

    if image.shape[:2] != grid_unet.image_shape:
        image = cv2.resize(image, (grid_unet.image_shape[1], grid_unet.image_shape[0]))

    overlay = image.copy()
    diff_matrix = np.zeros(grid_unet.grid_size, dtype=np.float64)

    for cell_u, cell_d in zip(grid_unet.cells, grid_deeplab.cells):
        s_u = cell_u.impact_score or 0.0
        s_d = cell_d.impact_score or 0.0
        diff = abs(s_d - s_u)
        diff_matrix[cell_u.row, cell_u.col] = diff

        y_min, y_max, x_min, x_max = cell_u.bounds
        # Fark 0 ise Şeffaf/Mavi, Fark büyükse Kırmızıya dönen ısı rengi
        # Normalize renk skalası: diff [0.0, 0.40]
        norm_diff = min(1.0, diff / 0.35)
        # BGR/RGB tonlama: Mavi (0) -> Sarı (0.5) -> Kırmızı (1.0)
        r = int(255 * norm_diff)
        g = int(255 * (1.0 - abs(norm_diff - 0.5) * 2))
        b = int(255 * (1.0 - norm_diff))
        overlay[y_min:y_max, x_min:x_max] = (r, g, b)

    blended = cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)

    if show_grid or show_labels:
        h, w = grid_unet.image_shape
        cell_h = h / grid_unet.grid_size[0]
        cell_w = w / grid_unet.grid_size[1]
        font_scale = max(0.28, min(0.65, min(cell_h, cell_w) / 120.0))
        text_thickness = 1 if font_scale < 0.45 else 2

        for cell_u, cell_d in zip(grid_unet.cells, grid_deeplab.cells):
            y_min, y_max, x_min, x_max = cell_u.bounds
            diff = diff_matrix[cell_u.row, cell_u.col]

            if show_grid:
                cv2.rectangle(blended, (x_min, y_min), (x_max, y_max), (255, 255, 255), 1)

            if show_labels:
                text = f"{diff:.2f}"
                text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
                tx = x_min + max(2, int((cell_w - text_size[0]) / 2))
                ty = y_min + max(text_size[1] + 2, int((cell_h + text_size[1]) / 2))

                cv2.putText(blended, text, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), text_thickness + 1, cv2.LINE_AA)
                cv2.putText(blended, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), text_thickness, cv2.LINE_AA)

    return blended
