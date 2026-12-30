"""Veri Setini 512x512 Önbelleğe Alma (Dataset Caching) — FloodNet Supervised v1.0.

Bu script:
- Orijinal 4000x3000 boyutundaki görüntü ve etiket maskelerini 512x512 boyutunda
  'data/processed/512/' klasörüne önceden işleyip kaydeder.
- Maskelere KESİNLİKLE nearest-neighbor (cv2.INTER_NEAREST) uygular; sınıf ID'leri [0..9] korunur.
- Görüntülere cv2.INTER_AREA (küçültmede en kaliteli ve anti-aliasing yöntem) uygular.
- Windows Türkçe karakterli (Unicode) yol desteği için `imencode/tofile` kullanır.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import cv2
import numpy as np
from tqdm import tqdm

from src.config import DATA_DIR, SPLITS_DIR, get_dataset_root


def imwrite_unicode(path: Path, img: np.ndarray, ext: str = ".jpg") -> bool:
    """Windows üzerinde Türkçe/Unicode karakterli yollara güvenle görsel yazar."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if ext.lower() in (".jpg", ".jpeg"):
            success, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            success, buf = cv2.imencode(".png", img)
        if success:
            buf.tofile(str(path))
            return True
        return False
    except Exception as e:
        print(f"Yazma hatası {path}: {e}")
        return False


def process_pair(args: tuple[Path, Path, Path, Path]) -> tuple[bool, str]:
    img_in, mask_in, img_out, mask_out = args
    try:
        if not (img_out.exists() and mask_out.exists()):
            # Unicode güvenli okuma
            img_data = np.fromfile(str(img_in), dtype=np.uint8)
            img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
            if img is None:
                return False, f"Okunamadı: {img_in}"

            mask_data = np.fromfile(str(mask_in), dtype=np.uint8)
            mask = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return False, f"Okunamadı: {mask_in}"

            # 512x512 Boyutlandırma
            img_512 = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
            # Maske için NEAREST KURALI: Sınıf değerlerini bozmamak şart
            mask_512 = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

            ok1 = imwrite_unicode(img_out, img_512, ext=".jpg")
            ok2 = imwrite_unicode(mask_out, mask_512, ext=".png")
            if not (ok1 and ok2):
                return False, f"Kaydedilemedi: {img_out.name}"

        return True, ""
    except Exception as e:
        return False, f"{img_in.name}: {e}"


def cache_all_splits(
    data_root: Path | str | None = None,
    output_root: Path | str | None = None,
    max_workers: int = 8,
) -> None:
    data_root = get_dataset_root(data_root)
    out_dir = Path(output_root) if output_root else DATA_DIR / "processed" / "512"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "val", "test"]
    t0 = time.perf_counter()

    for split in splits:
        csv_file = SPLITS_DIR / f"{split}_pairs.csv"
        if not csv_file.exists():
            print(f"Hata: Split CSV dosyası bulunamadı: {csv_file}")
            continue

        pairs_to_process = []
        cached_pairs = []

        split_img_out = out_dir / split / "images"
        split_mask_out = out_dir / split / "masks"
        split_img_out.mkdir(parents=True, exist_ok=True)
        split_mask_out.mkdir(parents=True, exist_ok=True)

        with open(csv_file, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_src = data_root / row["image"]
                mask_src = data_root / row["mask"]

                img_dst = split_img_out / img_src.name
                mask_dst = split_mask_out / mask_src.name

                pairs_to_process.append((img_src, mask_src, img_dst, mask_dst))
                cached_pairs.append({
                    "image": str(img_dst.relative_to(out_dir)).replace("\\", "/"),
                    "mask": str(mask_dst.relative_to(out_dir)).replace("\\", "/"),
                })

        print(f"\n'{split}' kümesi önbelleğe alınıyor ({len(pairs_to_process)} çift)...")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(tqdm(executor.map(process_pair, pairs_to_process), total=len(pairs_to_process), desc=split))

        errors = [msg for ok, msg in results if not ok and msg]
        if errors:
            print(f"  Uyarı: {len(errors)} dosyada hata oluştu!")
            for err in errors[:5]:
                print(f"    - {err}")
        else:
            print(f"  '{split}' başarıyla tamamlandı (0 hata).")

        # Split için yeni processed pairs CSV yaz
        out_csv = out_dir / f"{split}_pairs.csv"
        with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "mask"])
            writer.writeheader()
            writer.writerows(cached_pairs)
        print(f"  Split CSV yazıldı: {out_csv}")

    total_time = round(time.perf_counter() - t0, 2)
    print(f"\nTüm veri seti 512x512 önbelleğe alma işlemi {total_time} saniyede tamamlandı!")
    print(f"Önbellek Konumu: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FloodNet 512x512 Önbellek Oluşturucu")
    parser.add_argument("--workers", type=int, default=8, help="İş parçacığı sayısı")
    args = parser.parse_args()
    cache_all_splits(max_workers=args.workers)
