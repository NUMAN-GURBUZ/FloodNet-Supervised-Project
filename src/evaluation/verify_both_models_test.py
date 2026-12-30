"""Test Kümesi (448 Görüntü) Üzerinde Her İki Modelin Yeniden Değerlendirilmesi ve Doğrulanması."""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from tqdm import tqdm

from models.unet.unet import build_unet
from models.deeplabv3.deeplabv3 import build_deeplabv3plus
from src.data.dataloader import get_dataloaders
from src.training.metrics import SegmentationMetrics

def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Başlangıç VRAM: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")

    loaders = get_dataloaders(val_batch_size=2, num_workers=0)
    test_loader = loaders["test"]
    num_test_samples = len(test_loader.dataset)
    print(f"Test Kümesi Görüntü Sayısı: {num_test_samples}")

    # 1. U-Net v2 Doğrulaması
    print("\n--- 1. U-Net v2 Test Kümesi Değerlendirmesi ---")
    unet_ckpt_path = Path("results/checkpoints/best_unet_v2.pth")
    unet_ckpt = torch.load(unet_ckpt_path, map_location=device)
    print(f"U-Net v2 Checkpoint: {unet_ckpt_path} (Epoch: {unet_ckpt.get('epoch')})")
    
    unet_model = build_unet(in_channels=3, num_classes=10, init_features=32, bilinear=True).to(device)
    unet_model.load_state_dict(unet_ckpt["model_state_dict"])
    unet_model.eval()

    unet_tracker = SegmentationMetrics(num_classes=10)
    with torch.no_grad():
        for imgs, msks in tqdm(test_loader, desc="U-Net v2 Test"):
            imgs, msks = imgs.to(device), msks.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
                logits = unet_model(imgs)
            preds = torch.argmax(logits, dim=1)
            unet_tracker.update(preds, msks)

    unet_res = unet_tracker.compute()
    print(f"U-Net v2 Test Overall Accuracy: {unet_res['overall_accuracy']*100:.2f}%")
    print(f"U-Net v2 Test mIoU (10 Sınıf):   {unet_res['mIoU']*100:.2f}%")
    print(f"U-Net v2 Test mDice (F1):        {unet_res['mDice']*100:.2f}%")
    print(f"  Building-Flooded IoU: {unet_res['per_class_iou']['1_Building-Flooded']*100:.2f}%")
    print(f"  Road-Flooded IoU:     {unet_res['per_class_iou']['3_Road-Flooded']*100:.2f}%")
    print(f"  Water IoU:            {unet_res['per_class_iou']['5_Water']*100:.2f}%")
    print(f"  Background IoU:       {unet_res['per_class_iou']['0_Background']*100:.2f}%")

    del unet_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print(f"U-Net sonrası VRAM: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")

    # 2. DeepLabV3+ Doğrulaması
    print("\n--- 2. DeepLabV3+ Test Kümesi Değerlendirmesi ---")
    deep_ckpt_path = Path("results/checkpoints/best_deeplabv3plus.pth")
    deep_ckpt = torch.load(deep_ckpt_path, map_location=device)
    print(f"DeepLabV3+ Checkpoint: {deep_ckpt_path} (Epoch: {deep_ckpt.get('epoch')})")

    deep_model = build_deeplabv3plus(num_classes=10, output_stride=16).to(device)
    deep_model.load_state_dict(deep_ckpt["model_state_dict"])
    deep_model.eval()

    deep_tracker = SegmentationMetrics(num_classes=10)
    with torch.no_grad():
        for imgs, msks in tqdm(test_loader, desc="DeepLabV3+ Test"):
            imgs, msks = imgs.to(device), msks.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
                logits = deep_model(imgs)
            preds = torch.argmax(logits, dim=1)
            deep_tracker.update(preds, msks)

    deep_res = deep_tracker.compute()
    print(f"DeepLabV3+ Test Overall Accuracy: {deep_res['overall_accuracy']*100:.2f}%")
    print(f"DeepLabV3+ Test mIoU (10 Sınıf):   {deep_res['mIoU']*100:.2f}%")
    print(f"DeepLabV3+ Test mDice (F1):        {deep_res['mDice']*100:.2f}%")
    print(f"  Building-Flooded IoU: {deep_res['per_class_iou']['1_Building-Flooded']*100:.2f}%")
    print(f"  Road-Flooded IoU:     {deep_res['per_class_iou']['3_Road-Flooded']*100:.2f}%")
    print(f"  Water IoU:            {deep_res['per_class_iou']['5_Water']*100:.2f}%")
    print(f"  Background IoU:       {deep_res['per_class_iou']['0_Background']*100:.2f}%")

    if device.type == "cuda":
        print(f"Bitiş VRAM: {torch.cuda.memory_allocated() / 1024**2:.1f} MB, Max VRAM: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")

if __name__ == "__main__":
    run_evaluation()
