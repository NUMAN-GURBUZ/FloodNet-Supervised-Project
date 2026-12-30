"""Görüntü-maske çiftleri için istatistik hesaplama (sınıf dağılımı, boyut kontrolü)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

MAX_VALUE = 256  # 8-bit maskeler için histogram boyutu


@dataclass
class PairResult:
    image: str
    mask: str
    image_size: tuple[int, int] | None = None
    mask_size: tuple[int, int] | None = None
    image_mode: str | None = None
    mask_mode: str | None = None
    counts: np.ndarray | None = None          # index maskeler için piksel değeri histogramı
    rgb_colors: dict[str, int] = field(default_factory=dict)  # RGB maskeler için en sık renkler
    error: str | None = None

    @property
    def size_match(self) -> bool:
        return self.image_size is not None and self.image_size == self.mask_size


def analyze_pair(pair: tuple[str, str], verify_image: bool = False) -> PairResult:
    """Tek bir çifti analiz eder. Görüntü sadece başlıktan okunur (hızlı), maske tamamen okunur."""
    img_p, mask_p = pair
    r = PairResult(str(img_p), str(mask_p))
    try:
        with Image.open(img_p) as im:
            r.image_size, r.image_mode = im.size, im.mode
            if verify_image:
                im.load()
    except Exception as e:  # noqa: BLE001 - bozuk dosyayı raporlamak istiyoruz
        r.error = f"image: {type(e).__name__}: {e}"
        return r
    try:
        with Image.open(mask_p) as m:
            r.mask_size, r.mask_mode = m.size, m.mode
            arr = np.asarray(m)
    except Exception as e:  # noqa: BLE001
        r.error = f"mask: {type(e).__name__}: {e}"
        return r

    if arr.ndim == 2:
        if arr.dtype == np.uint8:
            r.counts = np.bincount(arr.ravel(), minlength=MAX_VALUE).astype(np.int64)
        else:
            vals, cnt = np.unique(arr, return_counts=True)
            if vals.min() < 0 or vals.max() >= MAX_VALUE:
                r.error = f"mask: değer aralığı dışı ({vals.min()}..{vals.max()})"
                return r
            r.counts = np.zeros(MAX_VALUE, dtype=np.int64)
            r.counts[vals.astype(np.int64)] = cnt
    else:  # renkli maske: renk -> ID eşlemesi gerekir, en sık renkleri raporla
        flat = arr[..., :3].reshape(-1, 3).astype(np.uint32)
        codes = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
        vals, cnt = np.unique(codes, return_counts=True)
        top = np.argsort(cnt)[::-1][:50]
        r.rgb_colors = {f"#{int(vals[i]):06x}": int(cnt[i]) for i in top}
    return r


def analyze_pairs(pairs: list[tuple[Path, Path]], workers: int = 4,
                  verify_images: bool = False, progress: bool = True) -> list[PairResult]:
    """Çiftleri paralel olarak analiz eder."""
    items = [(str(a), str(b)) for a, b in pairs]
    if not items:
        return []
    verify = [verify_images] * len(items)
    if workers <= 1:
        it = map(analyze_pair, items, verify)
        return list(_progress(it, len(items), progress))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        it = ex.map(analyze_pair, items, verify, chunksize=8)
        return list(_progress(it, len(items), progress))


def _progress(it, total, enabled):
    if not enabled:
        return it
    try:
        from tqdm import tqdm
        return tqdm(it, total=total, desc="Maskeler analiz ediliyor")
    except ImportError:
        return it


def aggregate(results: list[PairResult]) -> dict:
    """Split düzeyinde toplu istatistik üretir."""
    total = np.zeros(MAX_VALUE, dtype=np.int64)
    presence = np.zeros(MAX_VALUE, dtype=np.int64)
    sizes: dict[str, int] = {}
    mask_modes: dict[str, int] = {}
    errors, size_mismatch, rgb_masks = [], [], []
    for r in results:
        if r.error:
            errors.append({"image": r.image, "mask": r.mask, "error": r.error})
            continue
        sizes[f"{r.image_size[0]}x{r.image_size[1]}"] = sizes.get(f"{r.image_size[0]}x{r.image_size[1]}", 0) + 1
        mask_modes[r.mask_mode] = mask_modes.get(r.mask_mode, 0) + 1
        if not r.size_match:
            size_mismatch.append({"image": r.image, "mask": r.mask,
                                  "image_size": r.image_size, "mask_size": r.mask_size})
        if r.counts is not None:
            total += r.counts
            presence += (r.counts > 0)
        else:
            rgb_masks.append(r.mask)
    observed = [int(v) for v in np.nonzero(total)[0]]
    return {
        "n_pairs": len(results),
        "n_errors": len(errors),
        "errors": errors,
        "image_sizes": sizes,
        "mask_modes": mask_modes,
        "size_mismatch": size_mismatch,
        "n_rgb_masks": len(rgb_masks),
        "observed_values": observed,
        "pixel_counts": {v: int(total[v]) for v in observed},
        "image_presence": {v: int(presence[v]) for v in observed},
        "total_pixels": int(total.sum()),
    }
