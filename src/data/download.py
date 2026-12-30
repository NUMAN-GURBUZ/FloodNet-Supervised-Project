"""FloodNet Supervised v1.0 indirme ve açma aracı.

Resmî bağlantı (README'den): Dropbox klasörü -> tek zip ("FloodNet.zip").
28 Kasım 2026 itibarıyla HEAD isteğiyle ölçülen boyut: 13 057 835 433 bayt (~13.06 GB).

Güvenlik: Büyük indirme ``--yes`` verilmeden BAŞLAMAZ.

Kullanım:
    python -m src.data.download --info
    python -m src.data.download --dest C:/Datasets/FloodNet --yes
    python -m src.data.download --dest C:/Datasets/FloodNet --extract-only
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from src.config import get_dataset_root

DROPBOX_URL = (
    "https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc"
    "?rlkey=ao2493wzl1cltonowjdbrnp7f&dl=1"
)
ZIP_NAME = "FloodNet.zip"
CHUNK = 1024 * 1024
_UA = {"User-Agent": "Mozilla/5.0 (FloodNet-Project downloader)"}


def remote_size(url: str = DROPBOX_URL) -> int | None:
    """Sunucudan dosya boyutunu (bayt) indirmeden öğrenir."""
    req = urllib.request.Request(url, method="HEAD", headers=_UA)
    with urllib.request.urlopen(req, timeout=60) as resp:
        size = resp.headers.get("Content-Length")
    return int(size) if size else None


def download(url: str, out_path: Path) -> Path:
    """Dosyayı indirir. Yarım dosya varsa ve sunucu destekliyorsa kaldığı yerden devam eder."""
    from tqdm import tqdm

    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_suffix(out_path.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = dict(_UA)
    if start:
        headers["Range"] = f"bytes={start}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        if start and resp.status != 206:
            print("Sunucu devam etmeyi desteklemiyor, indirme baştan başlıyor.")
            start = 0
        total = resp.headers.get("Content-Length")
        total = int(total) + start if total else None
        mode = "ab" if start else "wb"
        with open(part, mode) as f, tqdm(total=total, initial=start, unit="B",
                                         unit_scale=True, desc=out_path.name) as bar:
            while chunk := resp.read(CHUNK):
                f.write(chunk)
                bar.update(len(chunk))
    part.replace(out_path)
    return out_path


def extract(zip_path: Path, dest: Path) -> None:
    """Zip bütünlüğünü test eder ve ``dest`` içine açar."""
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"Zip içinde bozuk dosya: {bad}")
        zf.extractall(dest)
    print(f"Açıldı: {dest}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default=None, help="Hedef klasör (varsayılan: FLOODNET_ROOT veya data/raw/FloodNet)")
    p.add_argument("--info", action="store_true", help="Sadece uzak dosya boyutunu göster")
    p.add_argument("--yes", action="store_true", help="Büyük indirmeyi onayla")
    p.add_argument("--extract-only", action="store_true", help="Var olan zip'i sadece aç")
    args = p.parse_args(argv)

    dest = get_dataset_root(args.dest)
    zip_path = dest / ZIP_NAME

    if args.info:
        size = remote_size()
        print(f"Uzak dosya boyutu: {size / 1e9:.2f} GB" if size else "Boyut alınamadı")
        print(f"Hedef klasör: {dest}")
        return 0

    if not args.extract_only:
        if not args.yes:
            print("~13 GB indirilecek. Onaylamak için --yes ekleyin.")
            return 1
        dest.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(dest).free
        if free < 30e9:
            print(f"Uyarı: boş alan {free / 1e9:.1f} GB (zip + açılmış hali için ~30 GB önerilir).")
            return 1
        download(DROPBOX_URL, zip_path)

    if not zip_path.exists():
        print(f"Zip bulunamadı: {zip_path}")
        return 1
    extract(zip_path, dest)
    print(f"Zip korunuyor (otomatik silinmez). İsterseniz elle silebilirsiniz: {zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
