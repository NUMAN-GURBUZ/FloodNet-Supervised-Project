"""DeepLabV3+ Model Eğitimi (Training Pipeline) — FloodNet Supervised v1.0.

Bu script:
1. ResNet-50 omurgalı DeepLabV3+ mimarisini yükler (ImageNet ön eğitimli ağırlıklar ile).
2. U-Net v2 ile birebir aynı veri, önbellek, class-aware sampler ve loss fonksiyonu altyapısını kullanır:
   - 512x512 Önbellek ('data/processed/512')
   - Class-Aware Sampler (Building-Flooded & Road-Flooded için 4x/6x örnekleme)
   - Boosted Loss Weights (Sınıf 1 & 3: 3.5, Grass: 0.2, Tree: 0.4)
   - Weighted Multi-Class Dice Loss
3. Sel Etki Skoru (Composite Disaster Score) ile Checkpoint seçimi:
   Score = (mIoU + 2 * IoU_BldFlood + 2 * IoU_RoadFlood) / 5
4. Model ağırlıklarını 'results/checkpoints/best_deeplabv3plus.pth' olarak kaydeder.
5. U-Net v2 modellerine ('best_unet_pilot.pth', 'best_unet_v2.pth') asla dokunmaz.
6. Test kümesini eğitim sırasında kesinlikle kullanmaz.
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

from models.deeplabv3.deeplabv3 import build_deeplabv3plus, count_parameters
from src.config import FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR
from src.data.dataloader import get_dataloaders
from src.training.losses import get_loss_criterion
from src.training.metrics import SegmentationMetrics


def plot_deeplabv3_curves(
    history: dict,
    out_path: Path = FIGURES_DIR / "deeplabv3_training_curves.png",
) -> Path:
    """DeepLabV3+ eğitim sürecinin kayıp, mIoU ve sel sınıfları eğrilerini çizer."""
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

    fig.suptitle("DeepLabV3+ (ResNet-50) Eğitim Performansı (FloodNet)", fontsize=14)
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

    for images, masks in tqdm(dataloader, desc="Eğitim Batchleri", leave=False):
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

    dur = time.perf_counter() - t0
    return {
        "train_loss": total_loss / max(batches, 1),
        "train_ce": total_ce / max(batches, 1),
        "train_dice": total_dice / max(batches, 1),
        "duration_sec": dur,
    }


def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool = True,
) -> dict:
    model.eval()
    total_loss, total_ce, total_dice, batches = 0.0, 0.0, 0.0, 0
    metrics_tracker = SegmentationMetrics(num_classes=10)
    t0 = time.perf_counter()

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Doğrulama Batchleri", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(images)
                loss, details = criterion(logits, masks)

            preds = torch.argmax(logits, dim=1)
            metrics_tracker.update(preds, masks)

            total_loss += details["loss_total"]
            total_ce += details["loss_ce"]
            total_dice += details["loss_dice"]
            batches += 1

    dur = time.perf_counter() - t0
    report = metrics_tracker.compute()

    # Sel Etki Skoru (Composite Disaster Score)
    iou_bld_flood = report["per_class_iou"].get("1_Building-Flooded", 0.0)
    iou_road_flood = report["per_class_iou"].get("3_Road-Flooded", 0.0)
    miou = report["mIoU"]
    flood_score = (miou + 2.0 * iou_bld_flood + 2.0 * iou_road_flood) / 5.0

    return {
        "val_loss": total_loss / max(batches, 1),
        "val_ce": total_ce / max(batches, 1),
        "val_dice": total_dice / max(batches, 1),
        "val_miou": miou,
        "val_pixel_acc": report["overall_accuracy"],
        "val_mdice": report["mDice"],
        "macro_precision": report["macro_precision"],
        "macro_recall": report["macro_recall"],
        "flood_score": flood_score,
        "per_class_iou": report["per_class_iou"],
        "per_class_dice": report["per_class_dice"],
        "confusion_matrix": metrics_tracker.conf_matrix.tolist(),
        "duration_sec": dur,
    }


def run_training(
    epochs: int = 15,
    batch_size: int = 2,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 5,
    device_str: str = "cuda",
    output_dir: Path = RESULTS_DIR / "checkpoints",
    pretrained_backbone: bool = True,
    output_stride: int = 16,
) -> dict:
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"\n=======================================================")
    print(f"DeepLabV3+ (ResNet-50) Eğitimi Başlatılıyor")
    print(f"Cihaz: {device} | Epochs: {epochs} | Batch Size: {batch_size}")
    print(f"Pretrained Backbone: {pretrained_backbone} | Output Stride: {output_stride}")
    print(f"=======================================================\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = output_dir / "best_deeplabv3plus.pth"
    latest_checkpoint_path = output_dir / "latest_deeplabv3plus.pth"
    history_path = RESULTS_DIR / "deeplabv3_training_history.json"

    # 1. DataLoader Hazırlığı
    print("DataLoader yapılandırılıyor (512x512 önbellek + Class-Aware Sampler)...")
    loaders = get_dataloaders(
        batch_size=batch_size,
        val_batch_size=batch_size,
        num_workers=0,
        img_size=(512, 512),
        use_cached_512=True,
        use_class_aware_sampler=True,
        flood_weight=4.0,
        dual_flood_weight=6.0,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # 2. Model ve Parametre Sayısı
    print("DeepLabV3+ modeli inşa ediliyor...")
    model = build_deeplabv3plus(
        num_classes=10,
        pretrained_backbone=pretrained_backbone,
        output_stride=output_stride,
    ).to(device)
    param_counts = count_parameters(model)
    print(f"Toplam Parametre: {param_counts['total']:,} | Eğitilebilir: {param_counts['trainable']:,}")
    print(f"  - ResNet-50 Omurga: {param_counts['backbone']:,}")
    print(f"  - ASPP + Decoder Başı: {param_counts['aspp_decoder_head']:,}")

    # 3. Kayıp Fonksiyonu (Improved Combined Loss: Boosted CE + Dice)
    criterion = get_loss_criterion(
        loss_type="improved_combined",
        device=str(device),
    )

    # 4. Optimizer, Scheduler ve Scaler
    # Omurga için daha düşük lr (0.5x), ASPP ve Decoder başı için tam lr
    backbone_params = [p for n, p in model.named_parameters() if ("stem" in n or "layer" in n) and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not ("stem" in n or "layer" in n) and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.5},
        {"params": head_params, "lr": lr},
    ], weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device=device.type, enabled=True)

    # 5. Eğitim Döngüsü
    best_flood_score = -1.0
    best_epoch = -1
    no_improve_epochs = 0
    history = {"epochs": [], "config": {
        "model": "DeepLabV3Plus-ResNet50",
        "output_stride": output_stride,
        "pretrained_backbone": pretrained_backbone,
        "epochs": epochs,
        "batch_size": batch_size,
        "base_lr": lr,
        "parameters": param_counts,
    }}

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ---")
        t_res = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        v_res = validate(model, val_loader, criterion, device)
        scheduler.step()

        cur_flood_score = v_res["flood_score"]
        bld_flood_iou = v_res["per_class_iou"].get("1_Building-Flooded", 0.0)
        road_flood_iou = v_res["per_class_iou"].get("3_Road-Flooded", 0.0)

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {t_res['train_loss']:.4f} | "
            f"Val Loss: {v_res['val_loss']:.4f} | "
            f"Val mIoU: {v_res['val_miou']*100:.2f}% | "
            f"Bld-Flood: {bld_flood_iou*100:.2f}% | "
            f"Road-Flood: {road_flood_iou*100:.2f}% | "
            f"Sel Etki Skoru: {cur_flood_score:.4f}"
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": t_res["train_loss"],
            "val_loss": v_res["val_loss"],
            "val_miou": v_res["val_miou"],
            "val_pixel_acc": v_res["val_pixel_acc"],
            "val_mdice": v_res["val_mdice"],
            "macro_precision": v_res["macro_precision"],
            "macro_recall": v_res["macro_recall"],
            "flood_score": cur_flood_score,
            "per_class_iou": v_res["per_class_iou"],
            "per_class_dice": v_res["per_class_dice"],
            "train_sec": t_res["duration_sec"],
            "val_sec": v_res["duration_sec"],
        }
        history["epochs"].append(epoch_record)

        # En İyi Model Kaydı (Sel Etki Skoru Odaklı)
        if cur_flood_score > best_flood_score:
            best_flood_score = cur_flood_score
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "flood_score": cur_flood_score,
                "val_miou": v_res["val_miou"],
                "val_pixel_acc": v_res["val_pixel_acc"],
                "per_class_iou": v_res["per_class_iou"],
                "confusion_matrix": v_res["confusion_matrix"],
                "config": history["config"],
            }, best_checkpoint_path)
            print(f"  [+] YENİ EN İYİ DEEPLABV3+ CHECKPOINT! Skor: {best_flood_score:.4f} -> {best_checkpoint_path.name}")
        else:
            no_improve_epochs += 1
            print(f"  [-] İyileşme yok ({no_improve_epochs}/{patience}). En iyi skor: {best_flood_score:.4f} (Epoch {best_epoch})")

        # Son Durum Checkpoint'i
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "history": history,
        }, latest_checkpoint_path)

        # Erken Durdurma
        if no_improve_epochs >= patience:
            print(f"\n[!] Erken Durdurma (Early Stopping) devreye girdi! {patience} epoch boyunca iyileşme olmadı.")
            break

    total_time = time.time() - start_time
    history["total_time_sec"] = total_time
    history["best_epoch"] = best_epoch
    history["best_flood_score"] = best_flood_score

    # Geçmişi ve Grafiği Kaydet
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    plot_deeplabv3_curves(history)
    print(f"\nEğitim Tamamlandı! Toplam Süre: {total_time/60:.1f} dk. En İyi Epoch: {best_epoch} (Skor: {best_flood_score:.4f})")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepLabV3+ Model Eğitimi")
    parser.add_argument("--epochs", type=int, default=15, help="Toplam epoch sayısı")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch boyutu")
    parser.add_argument("--lr", type=float, default=1e-4, help="Öğrenme oranı")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping sabrı")
    parser.add_argument("--device", type=str, default="cuda", help="Cihaz (cuda/cpu)")
    parser.add_argument("--no-pretrained", action="store_true", help="ImageNet ağırlıklarını kapat")
    args = parser.parse_args()

    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        device_str=args.device,
        pretrained_backbone=not args.no_pretrained,
    )
