"""Checkpoint ve Yeniden Üretilebilirlik Bağımsız Doğrulama Scripti."""
from pathlib import Path
import torch

from models.unet.unet import build_unet
from src.data.dataloader import get_dataloaders
from src.training.metrics import SegmentationMetrics

ckpt_path = Path("results/checkpoints/best_unet_v2.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(ckpt_path, map_location=device)

print(f"=== Checkpoint Dosyası: {ckpt_path} ===")
print(f"Kayıtlı Epoch: {ckpt.get('epoch')}")
print(f"Kayıtlı Val mIoU: {ckpt.get('val_miou')}")
print(f"Kayıtlı Sel Etki Skoru: {ckpt.get('flood_score')}")

# Mimari Kontrolü
state_dict = ckpt["model_state_dict"]
print("Model Parametre Ağırlık Sayısı:", len(state_dict))
first_key = list(state_dict.keys())[0]
last_key = list(state_dict.keys())[-1]
print(f"İlk Katman ({first_key}) Shape:", state_dict[first_key].shape)
print(f"Son Katman ({last_key}) Shape:", state_dict[last_key].shape)

# Checkpoint içerisindeki per_class_iou'dan Sel Skoru sağlaması:
m = ckpt["metrics"]
miou = m["mIoU"]
bld_flood = m["per_class_iou"]["1_Building-Flooded"]
road_flood = m["per_class_iou"]["3_Road-Flooded"]
calc_flood_score = round((miou + 2.0 * bld_flood + 2.0 * road_flood) / 5.0, 4)
print(f"Doğrulama: Hesaplanan Sel Skoru = ({miou:.4f} + 2*{bld_flood:.4f} + 2*{road_flood:.4f}) / 5 = {calc_flood_score:.4f}")
print(f"Kayıtlı Sel Skoru ile Eşleşiyor mu?: {calc_flood_score == ckpt.get('flood_score')}")

# Canlı Validation Koşturumu ve Yeniden Üretilebilirlik
model = build_unet(in_channels=3, num_classes=10, init_features=32, bilinear=True).to(device)
model.load_state_dict(state_dict)
model.eval()

loaders = get_dataloaders(val_batch_size=2, num_workers=0, use_cached_512=True)
val_loader = loaders["val"]
metrics_tracker = SegmentationMetrics(num_classes=10)

with torch.no_grad():
    for imgs, msks in val_loader:
        imgs = imgs.to(device)
        msks = msks.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
            logits = model(imgs)
        preds = torch.argmax(logits, dim=1)
        metrics_tracker.update(preds, msks)

new_m = metrics_tracker.compute()
print("\n=== Canlı Validation Testi Sonuçları ===")
print(f"Yeniden Hesaplanan mIoU: {new_m['mIoU']:.6f} vs Kayıtlı: {miou:.6f}")
print(f"Yeniden Hesaplanan OA:   {new_m['overall_accuracy']:.6f} vs Kayıtlı: {m['overall_accuracy']:.6f}")
print(f"Yeniden Hesaplanan Bld-Flood IoU:  {new_m['per_class_iou']['1_Building-Flooded']:.6f} vs Kayıtlı: {bld_flood:.6f}")
print(f"Yeniden Hesaplanan Road-Flood IoU: {new_m['per_class_iou']['3_Road-Flooded']:.6f} vs Kayıtlı: {road_flood:.6f}")
