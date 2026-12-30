"""PyTorch DataLoader modülü — FloodNet Supervised v1.0 (Geliştirilmiş ve Önbellek Destekli).

Bu modül:
- Train, validation ve test DataLoader nesnelerini oluşturur.
- 512x512 önbelleğe alınmış verileri ('data/processed/512') doğrudan yükleyerek disk darboğazını yok eder.
- Sınıf dengesizliğini gidermek için 'Class-Aware Sampler' desteği sunar.
- RTX 3050 (4 GB VRAM) kısıtına uygun bellek ve batch boyutu ayarlarını yönetir.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from src.config import DATA_DIR
from src.data.dataset import FloodNetDataset
from src.data.sampler import get_class_aware_sampler


def get_dataloaders(
    data_root: Path | str | None = None,
    splits_dir: Path | str | None = None,
    batch_size: int = 2,
    val_batch_size: int = 2,
    num_workers: int = 0,
    img_size: int | tuple[int, int] = (512, 512),
    crop_mode: str = "resize",
    pin_memory: bool = True,
    use_cached_512: bool = True,
    use_class_aware_sampler: bool = False,
    flood_weight: float = 4.0,
    dual_flood_weight: float = 6.0,
) -> dict[str, DataLoader]:
    """Train, Val ve Test için yapılandırılmış PyTorch DataLoader nesnelerini döndürür."""
    pin_mem = pin_memory and torch.cuda.is_available()

    # Önbellek kontrolü: Eğer 512x512 önbellek mevcutsa doğrudan oradan oku
    cache_root = DATA_DIR / "processed" / "512"
    if use_cached_512 and (cache_root / "train_pairs.csv").exists():
        actual_root = cache_root
        actual_splits = cache_root
    else:
        actual_root = data_root
        actual_splits = splits_dir

    train_ds = FloodNetDataset(
        split="train",
        data_root=actual_root,
        splits_dir=actual_splits,
        img_size=img_size,
        crop_mode=crop_mode,
    )

    val_ds = FloodNetDataset(
        split="val",
        data_root=actual_root,
        splits_dir=actual_splits,
        img_size=img_size,
    )

    test_ds = FloodNetDataset(
        split="test",
        data_root=actual_root,
        splits_dir=actual_splits,
        img_size=img_size,
    )

    # Class-aware sampler konfigürasyonu
    sampler = None
    shuffle = True
    if use_class_aware_sampler:
        sampler = get_class_aware_sampler(
            train_ds,
            flood_weight=flood_weight,
            dual_flood_weight=dual_flood_weight,
        )
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }


def verify_batch_transfer(
    loader: DataLoader,
    device: str = "cuda",
) -> dict:
    """Tek bir batch'i çekip GPU'ya aktarır, boyutları ve VRAM tüketimini doğrular."""
    target_device = torch.device(device if torch.cuda.is_available() else "cpu")

    if target_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    images, masks = next(iter(loader))
    load_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    images = images.to(target_device, non_blocking=True)
    masks = masks.to(target_device, non_blocking=True)
    gpu_time = time.perf_counter() - t1

    vram_mb = 0.0
    if target_device.type == "cuda":
        vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    valid_range = bool((masks >= 0).all().item() and (masks <= 9).all().item())

    return {
        "batch_size": int(images.shape[0]),
        "image_shape": list(images.shape),
        "mask_shape": list(masks.shape),
        "batch_images_shape": list(images.shape),
        "batch_masks_shape": list(masks.shape),
        "valid_class_range": valid_range,
        "images_dtype": str(images.dtype),
        "masks_dtype": str(masks.dtype),
        "device": str(target_device.type),
        "peak_vram_mib": vram_mb,
        "vram_allocated_mb": vram_mb,
        "cpu_batch_load_sec": round(load_time, 4),
        "gpu_transfer_sec": round(gpu_time, 4),
    }
