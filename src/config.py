"""Proje genelinde kullanılan yol (path) ayarları.

Veri seti konumu öncelik sırasıyla şu şekilde belirlenir:
1. Komut satırından verilen ``--data-root`` argümanı
2. ``FLOODNET_ROOT`` ortam değişkeni
3. Varsayılan: ``<proje>/data/raw/FloodNet``

Not: Proje OneDrive altında bulunduğu için ~26 GB'lık (zip + açılmış) veri
setinin OneDrive dışında (ör. ``C:/Datasets/FloodNet``) tutulup
``FLOODNET_ROOT`` ile gösterilmesi önerilir.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_DATASET_ROOT = RAW_DIR / "FloodNet"


def get_dataset_root(cli_value: str | os.PathLike | None = None) -> Path:
    """Veri seti kök klasörünü döndürür (CLI > ortam değişkeni > C:/Datasets/FloodNet > varsayılan).
    Hedef klasör altında 'FloodNet-Supervised_v1.0' alt klasörü varsa otomatik olarak onu seçer."""
    target = None
    if cli_value:
        target = Path(cli_value).expanduser().resolve()
    else:
        env = os.environ.get("FLOODNET_ROOT")
        if env:
            target = Path(env).expanduser().resolve()
        elif Path("C:/Datasets/FloodNet").exists():
            target = Path("C:/Datasets/FloodNet").resolve()
        else:
            target = DEFAULT_DATASET_ROOT

    if (target / "FloodNet-Supervised_v1.0").is_dir():
        return target / "FloodNet-Supervised_v1.0"
    return target
