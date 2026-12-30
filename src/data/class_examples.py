"""Her sınıf için örnek görüntü + maske görselleri üretir (etiket doğruluğunu GÖZLE kontrol etmek için).

Girdi: ``reports/per_image_class_pixels.csv`` (inspect_dataset tarafından üretilir).
Her sınıf (piksel değeri) için:
  * o sınıfın en yüksek oranda bulunduğu ``--top`` görüntü + ``--random`` adet rastgele görüntü seçilir,
  * satır başına: görüntü | renkli maske | sınıf vurgusu | yakın plan görüntü | yakın plan vurgu.
Yakın plan, sınıf piksellerinin en yoğun olduğu pencereden alınır (küçük nesneler - ör. araç - için gerekli).

Kullanım:  python -m src.data.class_examples --data-root C:/Datasets/FloodNet
Çıktı:     results/figures/class_examples/class_<id>_<ad>.png
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import FIGURES_DIR, REPORTS_DIR, get_dataset_root
from src.data.classes import class_name
from src.data.visualize import colorize

PREVIEW = 1000   # tam görüntü önizleme kenarı (px)
CROP = 600       # yakın plan pencere kenarı (orijinal çözünürlükte px)


def load_rows(csv_path: Path) -> tuple[list[dict], list[int]]:
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    values = [int(k[1:]) for k in rows[0] if k.startswith("v") and k[1:].isdigit()] if rows else []
    return rows, values


def select_examples(rows: list[dict], value: int, top: int, n_random: int, rng: random.Random) -> list[dict]:
    key = f"v{value}"
    present = [r for r in rows if int(r[key]) > 0]
    frac = lambda r: int(r[key]) / (int(r["width"]) * int(r["height"]))  # noqa: E731
    ranked = sorted(present, key=frac, reverse=True)
    chosen = ranked[:top]
    rest = ranked[top:]
    chosen += rng.sample(rest, min(n_random, len(rest)))
    return chosen


def densest_window(binary: np.ndarray, size: int, step: int = 8) -> tuple[int, int]:
    """Sınıf piksellerinin en yoğun olduğu size x size pencerenin sol-üst köşesini döndürür."""
    b = binary[::step, ::step].astype(np.int32)
    k = max(1, size // step)
    if b.shape[0] <= k or b.shape[1] <= k:
        return 0, 0
    ii = np.pad(b.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
    y, x = np.unravel_index(np.argmax(sums), sums.shape)
    return int(y * step), int(x * step)


def highlight(img: np.ndarray, binary: np.ndarray) -> np.ndarray:
    out = (img * 0.35).astype(np.uint8)
    out[binary] = (0.4 * img[binary] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    return out


def plot_class(value: int, examples: list[dict], root: Path, out_path: Path, n_present: int) -> None:
    fig, axes = plt.subplots(len(examples), 5, figsize=(22, 3.8 * len(examples)), squeeze=False)
    for row, ex in enumerate(examples):
        with Image.open(root / ex["image"]) as im:
            img = np.asarray(im.convert("RGB"))
        with Image.open(root / ex["mask"]) as m:
            mask = np.asarray(m)
        note = ""
        if mask.shape != img.shape[:2]:  # boyut uyumsuzluğu: maske görüntüye nearest ile uydurulur, başlıkta belirtilir
            mask = np.asarray(Image.fromarray(mask).resize((img.shape[1], img.shape[0]), Image.NEAREST))
            note = " [BOYUT UYUMSUZ]"
        binary = mask == value
        pct = 100 * binary.mean()
        y, x = densest_window(binary, CROP)
        cy, cx = slice(y, y + CROP), slice(x, x + CROP)
        # önizleme boyutuna küçült (maske nearest)
        h, w = mask.shape
        s = PREVIEW / max(h, w)
        size = (int(w * s), int(h * s))
        img_s = np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR))
        mask_s = np.asarray(Image.fromarray(mask).resize(size, Image.NEAREST))
        panels = [
            (img_s, f"{Path(ex['image']).name} [{ex['split']}]{note}"),
            (colorize(mask_s), "Maske (tüm sınıflar)"),
            (highlight(img_s, mask_s == value), f"Sınıf {value} vurgusu (%{pct:.2f})"),
            (img[cy, cx], f"Yakın plan ({CROP}px)"),
            (highlight(img[cy, cx], binary[cy, cx]), "Yakın plan vurgu"),
        ]
        for ax, (data, title) in zip(axes[row], panels):
            ax.imshow(data)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle(f"Değer {value} — aday sınıf: {class_name(value)}  "
                 f"(bu değeri içeren maske sayısı: {n_present})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=80)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sınıf bazlı örnek görseller")
    p.add_argument("--data-root", default=None)
    p.add_argument("--csv", default=str(REPORTS_DIR / "per_image_class_pixels.csv"))
    p.add_argument("--out", default=str(FIGURES_DIR / "class_examples"))
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--random", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    root = get_dataset_root(a.data_root)
    rows, values = load_rows(Path(a.csv))
    if not rows:
        print(f"CSV boş/yok: {a.csv} (önce inspect_dataset çalıştırın)")
        return 1
    rng = random.Random(a.seed)
    for v in values:
        ex = select_examples(rows, v, a.top, a.random, rng)
        n_present = sum(int(r[f"v{v}"]) > 0 for r in rows)
        out = Path(a.out) / f"class_{v}_{class_name(v)}.png"
        plot_class(v, ex, root, out, n_present)
        print(f"{out}  ({len(ex)} örnek)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
