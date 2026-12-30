"""U-Net İyileştirilmiş Model Eğitimi (Improved Training Pipeline) — FloodNet.

Bu script, Pilot eğitim sonuçları ve Konfüzyon Matrisi hata analizine dayanarak
geliştirilen iyileştirmeleri içerir:

1. 512x512 Önbellek: 4000x3000 disk okuma darboğazını kaldırarak epoch süresini ~20 saniyeye düşürür.
2. Class-Aware Sampler: Sel içeren (Building-Flooded, Road-Flooded) görüntüleri 4x-6x ağırlıkla
   örnekleyerek her batch'te sel piksellerinin bulunmasını güvenceye alır.
3. Boosted Loss Weights:
   - Building-Flooded (Sınıf 1): 3.5 ağırlık
   - Road-Flooded (Sınıf 3): 3.5 ağırlık
   - Grass (Sınıf 9): 0.2 ağırlık (%55.7 baskın sınıf bastırma)
   - Tree (Sınıf 6): 0.4 ağırlık
4. Weighted Multi-Class Dice Loss: Sel sınıflarında sıfır Dice skorunu ağır şekilde cezalandırır.
5. Flood Composite Score Checkpointing:
   Score = (mIoU + 2 * IoU_BldFlood + 2 * IoU_RoadFlood) / 5
   Pilot modeldeki sel sınıflarının unutulması (collapse) sorununu tamamen engeller.
6. Checkpoint Koruma: Eski 'best_unet_pilot.pth' asla silinmez; yeni model 'best_unet_v2.pth' olarak kaydedilir.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

from models.unet.unet import build_unet
from src.config import FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR
from src.data.dataloader import get_dataloaders
from src.training.losses import get_loss_criterion
from src.training.metrics import SegmentationMetrics


def plot_improved_curves(history: dict, out_path: Path = FIGURES_DIR / "unet_v2_training_curves.png") -> Path:
    """İyileştirilmiş eğitim sürecinin kayıp, mIoU ve sel sınıfları eğrilerini çizer."""
    epochs = [h["epoch"] for h in history["epochs"]]
    train_loss = [h["train_loss"] for h in history["epochs"]]
    val_loss = [h["val_loss"] for h in history["epochs"]]
    val_miou = [h["val_miou"] for h in history["epochs"]]
    flood_scores = [h["flood_score"] for h in history["epochs"]]
    bld_flood = [h["per_class_iou"].get("1_Building-Flooded", 0.0) for h in history["epochs"]]
    road_flood = [h["per_class_iou"].get("3_Road-Flooded", 0.0) for h in history["epochs"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Kayıplar
    ax1.plot(epochs, train_loss, "o-", label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, val_loss, "s--", label="Val Loss", color="#d62728", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Kayıp (Loss)", fontsize=11)
    ax1.set_title("Eğitim ve Doğrulama Kaybı", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    # 2. Genel Metrikler
    ax2.plot(epochs, val_miou, "o-", label="Val mIoU", color="#2ca02c", linewidth=2)
    ax2.plot(epochs, flood_scores, "^--", label="Sel Etki Skoru (Composite)", color="#9467bd", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Skor", fontsize=11)
    ax2.set_title("Genel mIoU ve Sel Etki Skoru", fontsize=12)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    # 3. Sel Sınıfları Takibi
    ax3.plot(epochs, [v * 100 for v in bld_flood], "d-", label="Building-Flooded IoU (%)", color="#e377c2", linewidth=2)
    ax3.plot(epochs, [v * 100 for v in road_flood], "x--", label="Road-Flooded IoU (%)", color="#17becf", linewidth=2)
    ax3.set_xlabel("Epoch", fontsize=11)
    ax3.set_ylabel("IoU (%)", fontsize=11)
    ax3.set_title("Kritik Sel Sınıfları Gelişimi", fontsize=12)
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(fontsize=10)

    fig.suptitle("U-Net v2 İyileştirilmiş Eğitim Performansı (FloodNet)", fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool = True,
) -> dict:
    model.train()
    total_loss, total_ce, total_dice, batches = 0.0, 0.0, 0.0, 0
    t0 = time.perf_counter()

    pbar = tqdm(dataloader, desc="Eğitim v2", leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(images)
            loss, details = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += details["loss_total"]
        total_ce += details["loss_ce"]
        total_dice += details["loss_dice"]
        batches += 1

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    elapsed = time.perf_counter() - t0
    return {
        "train_loss": round(total_loss / max(1, batches), 4),
        "train_ce": round(total_ce / max(1, batches), 4),
        "train_dice": round(total_dice / max(1, batches), 4),
        "epoch_time_sec": round(elapsed, 2),
    }


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool = True,
) -> tuple[dict, dict]:
    model.eval()
    total_loss, batches = 0.0, 0
    metrics_tracker = SegmentationMetrics(num_classes=10)

    pbar = tqdm(dataloader, desc="Doğrulama v2", leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(images)
            loss, _ = criterion(logits, masks)

        preds = torch.argmax(logits, dim=1)
        metrics_tracker.update(preds, masks)

        total_loss += loss.item()
        batches += 1

    metrics = metrics_tracker.compute()
    loss_summary = {"val_loss": round(total_loss / max(1, batches), 4)}
    return loss_summary, metrics


def train_unet_improved(
    epochs: int = 18,
    batch_size: int = 2,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    amp: bool = True,
    patience: int = 5,
    device_str: str = "cuda",
) -> dict:
    checkpoint_dir = RESULTS_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"=== U-Net v2 İyileştirilmiş Eğitim Başlıyor ===")
    print(f"Cihaz: {device} | Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr} | AMP: {amp}")

    # 1. DataLoader Hazırla (512 Önbellek + Class-Aware Sampler)
    loaders = get_dataloaders(
        batch_size=batch_size,
        val_batch_size=batch_size,
        use_cached_512=True,
        use_class_aware_sampler=True,
        flood_weight=4.0,
        dual_flood_weight=6.0,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # 2. Model ve Kayıp Fonksiyonu
    model = build_unet(in_channels=3, num_classes=10, init_features=32, bilinear=True).to(device)
    criterion = get_loss_criterion(loss_type="improved_combined", device=device.type)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    best_flood_score = -1.0
    best_epoch = 0
    patience_counter = 0

    history = {
        "model": "UNet-v2-Improved",
        "parameters": model.count_parameters(),
        "epochs_planned": epochs,
        "batch_size": batch_size,
        "lr_initial": lr,
        "loss_type": "improved_combined_weighted_ce_dice",
        "sampling": "class_aware_weighted_random",
        "amp": amp,
        "device": str(device),
        "peak_vram_mib": 0.0,
        "best_epoch": 0,
        "best_flood_score": 0.0,
        "best_val_miou": 0.0,
        "epochs": [],
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start_train_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch [{epoch}/{epochs}] ---")
        train_res = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp,
        )

        val_loss_res, val_metrics = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp,
        )

        scheduler.step()

        current_vram = 0.0
        if device.type == "cuda":
            current_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            history["peak_vram_mib"] = max(history["peak_vram_mib"], current_vram)

        miou = val_metrics["mIoU"]
        mdice = val_metrics["mDice"]
        bld_flood_iou = val_metrics["per_class_iou"].get("1_Building-Flooded", 0.0)
        road_flood_iou = val_metrics["per_class_iou"].get("3_Road-Flooded", 0.0)

        # Sel Odaklı Kompozit Skor (Collapse Önleyici Seçim Kriteri)
        flood_score = round((miou + 2.0 * bld_flood_iou + 2.0 * road_flood_iou) / 5.0, 4)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_res["train_loss"],
            "val_loss": val_loss_res["val_loss"],
            "val_miou": round(miou, 4),
            "val_mdice": round(mdice, 4),
            "flood_score": flood_score,
            "val_accuracy": round(val_metrics["overall_accuracy"], 4),
            "val_precision": round(val_metrics["macro_precision"], 4),
            "val_recall": round(val_metrics["macro_recall"], 4),
            "epoch_time_sec": train_res["epoch_time_sec"],
            "peak_vram_mib": current_vram,
            "per_class_iou": val_metrics["per_class_iou"],
        }
        history["epochs"].append(epoch_record)

        print(
            f"Epoch {epoch} | Train Loss: {train_res['train_loss']:.4f} | "
            f"Val Loss: {val_loss_res['val_loss']:.4f} | Val mIoU: {miou:.4f} | "
            f"Sel Etki Skoru: {flood_score:.4f} | Süre: {train_res['epoch_time_sec']}s | VRAM: {current_vram} MB"
        )
        print(f"  -> Building-Flooded IoU: %{bld_flood_iou * 100:.2f} | Road-Flooded IoU: %{road_flood_iou * 100:.2f}")

        # Checkpoint: Sel Etki Skoruna göre en iyi modeli kaydet
        if flood_score > best_flood_score:
            best_flood_score = flood_score
            best_epoch = epoch
            history["best_epoch"] = epoch
            history["best_flood_score"] = best_flood_score
            history["best_val_miou"] = round(miou, 4)
            patience_counter = 0

            best_v2_path = checkpoint_dir / "best_unet_v2.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_miou": miou,
                "flood_score": flood_score,
                "metrics": val_metrics,
                "history": history,
            }, best_v2_path)
            print(f"  *** EN İYİ MODEL KAYDEDİLDİ (Sel Skoru: {flood_score:.4f}, mIoU: {miou:.4f}) -> {best_v2_path} ***")
        else:
            patience_counter += 1
            print(f"  (Early Stopping Sayacı: {patience_counter}/{patience})")

        # En son checkpoint
        latest_path = checkpoint_dir / "latest_unet_v2.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_miou": miou,
            "flood_score": flood_score,
        }, latest_path)

        # Early Stopping Kontrolü
        if patience_counter >= patience:
            print(f"\n[Early Stopping] {patience} epoch boyunca sel skoru gelişmedi. Eğitim sonlandırılıyor.")
            break

    history["total_training_time_sec"] = round(time.perf_counter() - start_train_time, 2)

    # 3. Geçmiş ve Grafik Kayıtları
    history_file = RESULTS_DIR / "unet_v2_training_history.json"
    history_file.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    curves_path = plot_improved_curves(history)
    print(f"\nİyileştirilmiş Eğitim Tamamlandı! En iyi Epoch: {best_epoch} (Sel Skoru: {best_flood_score:.4f})")
    print(f"Geçmiş: {history_file} | Grafikler: {curves_path}")

    return history


def main():
    parser = argparse.ArgumentParser(description="U-Net v2 İyileştirilmiş Model Eğitimi (FloodNet)")
    parser.add_argument("--epochs", type=int, default=18, help="Eğitim epoch sayısı (15-20 arası)")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch boyutu")
    parser.add_argument("--lr", type=float, default=2e-4, help="Başlangıç öğrenme oranı")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping sabır epoch sayısı")
    parser.add_argument("--no-amp", action="store_true", help="FP16 AMP'yi kapat")
    args = parser.parse_args()

    train_unet_improved(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        amp=not args.no_amp,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
