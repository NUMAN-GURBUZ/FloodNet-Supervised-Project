"""U-Net Eğitim Hattı (Training Pipeline) — FloodNet Semantik Segmentasyon.

Bu modül:
- U-Net modelinin eğitim ve doğrulama döngüsünü yürütür.
- Sınıf Ağırlıklı Cross Entropy + Dice Loss (Combined Loss) kullanır.
- RTX 3050 (4 GB VRAM) donanımına tam uyumlu FP16 Automatic Mixed Precision (AMP) kullanır.
- Epoch bazında train/val kaybı, mIoU, mDice, precision, recall ve sınıf bazlı IoU metriklerini hesaplar.
- En iyi modeli 'results/checkpoints/best_unet.pth' olarak kaydeder.
- Eğitim kayıpları ve metrik grafiklerini 'results/figures/unet_training_curves.png' olarak çizer.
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


def plot_training_curves(history: dict, out_path: Path = FIGURES_DIR / "unet_training_curves.png") -> Path:
    """Eğitim ve doğrulama kayıp/mIoU grafiklerini çizer."""
    epochs = [h["epoch"] for h in history["epochs"]]
    train_loss = [h["train_loss"] for h in history["epochs"]]
    val_loss = [h["val_loss"] for h in history["epochs"]]
    val_miou = [h["val_miou"] for h in history["epochs"]]
    val_mdice = [h["val_mdice"] for h in history["epochs"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 1. Kayıp Grafiği
    ax1.plot(epochs, train_loss, "o-", label="Train Loss (Combined)", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, val_loss, "s--", label="Val Loss (Combined)", color="#d62728", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Kayıp (Loss)", fontsize=11)
    ax1.set_title("Eğitim ve Doğrulama Kaybı", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    # 2. Metrik Grafiği
    ax2.plot(epochs, val_miou, "o-", label="Val mIoU", color="#2ca02c", linewidth=2)
    ax2.plot(epochs, val_mdice, "^--", label="Val mDice (F1)", color="#ff7f0e", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Skor", fontsize=11)
    ax2.set_title("Doğrulama mIoU ve Dice Skorları", fontsize=12)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    fig.suptitle("U-Net Eğitim Süreci Performans Eğrileri (FloodNet)", fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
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
    limit_batches: Optional[int] = None,
) -> dict:
    """Bir eğitim epoch'unu koşturur."""
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    batches = 0
    t0 = time.perf_counter()

    pbar = tqdm(dataloader, desc="Eğitim", leave=False)
    for i, (images, masks) in enumerate(pbar):
        if limit_batches is not None and i >= limit_batches:
            break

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
        "steps": batches,
    }


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool = True,
    limit_batches: Optional[int] = None,
) -> tuple[dict, dict]:
    """Bir doğrulama epoch'unu koşturur ve segmentasyon metriklerini toplar."""
    model.eval()
    total_loss = 0.0
    batches = 0
    metrics_tracker = SegmentationMetrics(num_classes=10)

    pbar = tqdm(dataloader, desc="Doğrulama", leave=False)
    for i, (images, masks) in enumerate(pbar):
        if limit_batches is not None and i >= limit_batches:
            break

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
    loss_summary = {
        "val_loss": round(total_loss / max(1, batches), 4),
    }
    return loss_summary, metrics


def train_unet(
    epochs: int = 3,
    batch_size: int = 2,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    img_size: int = 512,
    init_features: int = 32,
    amp: bool = True,
    device_str: str = "cuda",
    checkpoint_dir: Path = RESULTS_DIR / "checkpoints",
    limit_train_batches: Optional[int] = None,
    limit_val_batches: Optional[int] = None,
) -> dict:
    """U-Net tam eğitim akışını yönetir."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"Eğitim Başlıyor — Cihaz: {device}, Epochs: {epochs}, Batch Size: {batch_size}, AMP: {amp}")

    # 1. DataLoader Hazırla
    loaders = get_dataloaders(
        batch_size=batch_size,
        val_batch_size=batch_size,
        img_size=img_size,
        num_workers=0,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # 2. Model, Loss, Optimizer
    model = build_unet(in_channels=3, num_classes=10, init_features=init_features, bilinear=True).to(device)
    params_count = model.count_parameters()
    print(f"U-Net Modeli Oluşturuldu — Toplam Parametre Sayısı: {params_count:,}")

    criterion = get_loss_criterion(loss_type="combined", device=device.type)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    best_miou = -1.0
    history = {
        "model": "UNet",
        "parameters": params_count,
        "epochs_planned": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "amp": amp,
        "device": str(device),
        "peak_vram_mib": 0.0,
        "best_epoch": 0,
        "best_miou": 0.0,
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
            limit_batches=limit_train_batches,
        )

        val_loss_res, val_metrics = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp,
            limit_batches=limit_val_batches,
        )

        scheduler.step()

        current_vram = 0.0
        if device.type == "cuda":
            current_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            history["peak_vram_mib"] = max(history["peak_vram_mib"], current_vram)

        miou = val_metrics["mIoU"]
        mdice = val_metrics["mDice"]
        acc = val_metrics["overall_accuracy"]

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_res["train_loss"],
            "val_loss": val_loss_res["val_loss"],
            "val_miou": round(miou, 4),
            "val_mdice": round(mdice, 4),
            "val_accuracy": round(acc, 4),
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
            f"Val Dice: {mdice:.4f} | Süre: {train_res['epoch_time_sec']}s | VRAM: {current_vram} MB"
        )
        print("  Sınıf Bazlı IoU:")
        for cls_k, cls_v in val_metrics["per_class_iou"].items():
            print(f"    {cls_k}: %{cls_v * 100:.2f}")

        # En iyi model checkpoint kaydı
        if miou > best_miou:
            best_miou = miou
            history["best_epoch"] = epoch
            history["best_miou"] = round(best_miou, 4)
            best_path = checkpoint_dir / "best_unet.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_miou": best_miou,
                "metrics": val_metrics,
                "history": history,
            }, best_path)
            print(f"  -> En iyi model kaydedildi (mIoU: {best_miou:.4f}): {best_path}")

        # Son checkpoint kaydı
        latest_path = checkpoint_dir / "latest_unet.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_miou": miou,
        }, latest_path)

    history["total_training_time_sec"] = round(time.perf_counter() - start_train_time, 2)

    # 3. Geçmiş ve Grafik Kayıtları
    history_file = RESULTS_DIR / "unet_training_history.json"
    history_file.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    curves_path = plot_training_curves(history)
    print(f"Eğitim tamamlandı! Geçmiş: {history_file}, Grafikler: {curves_path}")

    return history


def main():
    parser = argparse.ArgumentParser(description="U-Net Model Eğitimi (FloodNet)")
    parser.add_argument("--epochs", type=int, default=3, help="Pilot/tam eğitim epoch sayısı")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch boyutu (RTX 3050 4GB için 2 önerilir)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Öğrenme oranı")
    parser.add_argument("--img-size", type=int, default=512, help="Girdi tensör boyutu")
    parser.add_argument("--no-amp", action="store_true", help="FP16 AMP'yi kapat")
    parser.add_argument("--limit-train-batches", type=int, default=None, help="Hızlı pilot deneme için sınır")
    parser.add_argument("--limit-val-batches", type=int, default=None, help="Hızlı doğrulama için sınır")
    args = parser.parse_args()

    train_unet(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        amp=not args.no_amp,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
    )


if __name__ == "__main__":
    main()
