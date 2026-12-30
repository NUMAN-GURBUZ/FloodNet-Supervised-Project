"""Görüntü-maske görselleştirme yardımcıları."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # GUI gerektirmeden dosyaya çizim
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from src.data.classes import UNKNOWN_COLOR, VIS_PALETTE, class_name


def colorize(mask: np.ndarray) -> np.ndarray:
    """Index maskeyi RGB'ye çevirir. Palette olmayan değerler beyaz gösterilir."""
    lut = np.array([VIS_PALETTE.get(i, UNKNOWN_COLOR) for i in range(256)], dtype=np.uint8)
    return lut[mask]


def load_pair_preview(img_path: Path, mask_path: Path, max_side: int = 1000):
    """Görüntüyü küçültülmüş, maskeyi en-yakın-komşu ile aynı boyuta getirilmiş şekilde yükler."""
    with Image.open(img_path) as im:
        im.draft("RGB", (max_side, max_side))  # JPEG için hızlı küçültülmüş çözme
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        img = np.asarray(im)
    with Image.open(mask_path) as m:
        if m.mode not in ("L", "P"):
            m = m.convert("L") if m.mode in ("I", "I;16", "1") else m
        m = m.resize((img.shape[1], img.shape[0]), Image.NEAREST)
        mask = np.asarray(m)
    return img, mask


def plot_samples(pairs: list[tuple[Path, Path]], out_path: Path, title: str = "") -> Path:
    """Her satırda: orijinal görüntü | renkli maske | bindirme."""
    n = len(pairs)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n), squeeze=False)
    seen: set[int] = set()
    for row, (ip, mp) in enumerate(pairs):
        img, mask = load_pair_preview(ip, mp)
        if mask.ndim == 2:
            color = colorize(mask)
            seen.update(int(v) for v in np.unique(mask))
        else:
            color = mask[..., :3]
        overlay = (0.55 * img + 0.45 * color).astype(np.uint8)
        for ax, data, t in zip(axes[row], (img, color, overlay),
                               (f"Görüntü: {ip.name}", f"Maske: {mp.name}", "Bindirme")):
            ax.imshow(data)
            ax.set_title(t, fontsize=10)
            ax.axis("off")
    handles = [Patch(color=np.array(VIS_PALETTE.get(v, UNKNOWN_COLOR)) / 255,
                     label=f"{v}: {class_name(v)}") for v in sorted(seen)]
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=min(5, len(handles)), fontsize=10)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    return out_path


def plot_class_distribution(split_stats: dict[str, dict], out_path: Path) -> Path:
    """Split başına sınıf piksel oranı (%) çubuk grafiği."""
    values = sorted({v for s in split_stats.values() for v in s["observed_values"]})
    if not values:
        return out_path
    fig, ax = plt.subplots(figsize=(13, 6))
    width = 0.8 / max(1, len(split_stats))
    x = np.arange(len(values))
    for i, (split, st) in enumerate(sorted(split_stats.items())):
        tot = max(1, st["total_pixels"])
        pct = [100 * st["pixel_counts"].get(v, 0) / tot for v in values]
        ax.bar(x + i * width, pct, width, label=split)
    ax.set_xticks(x + width * (len(split_stats) - 1) / 2)
    ax.set_xticklabels([f"{v}\n{class_name(v)}" for v in values], fontsize=8)
    ax.set_ylabel("Piksel oranı (%) - log ölçek")
    ax.set_yscale("log")
    ax.set_title("Sınıf piksel dağılımı (split bazında)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return out_path
