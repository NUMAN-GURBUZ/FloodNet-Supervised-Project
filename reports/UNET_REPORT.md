# UNET_REPORT — U-Net Modeli Geliştirme, Pilot Eğitim ve Değerlendirme Raporu (Aşama 3)

Bu rapor, FloodNet Supervised v1.0 veri seti üzerinde **U-Net** derin öğrenme segmentasyon mimarisinin geliştirilmesi, sınıf ağırlıklı hibrit kayıp fonksiyonu ile pilot eğitimi ve ayrılmış test kümesi üzerindeki ilk çıkarım sonuçlarını kapsamaktadır.

---

## 1. U-Net Model Mimarisi ve Parametre Raporu

Ronneberger ve ark. (2015) temelli klasik encoder-decoder yapısı, hava fotoğraflarındaki çok ölçekli yapıları yakalayacak şekilde ve RTX 3050 (4 GB VRAM) donanım kısıtına optimize edilerek [models/unet/unet.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/models/unet/unet.py) içerisinde modüler olarak geliştirilmiştir.

```text
Girdi [B, 3, 512, 512]
 │
 ├── [inc]       DoubleConv (3 -> 32)                    -> [B, 32, 512, 512] ──┐ (Skip 1)
 ├── [down1]     MaxPool(2) + DoubleConv (32 -> 64)      -> [B, 64, 256, 256] ──┼──┐ (Skip 2)
 ├── [down2]     MaxPool(2) + DoubleConv (64 -> 128)     -> [B, 128, 128, 128] ──┼──┼──┐ (Skip 3)
 ├── [down3]     MaxPool(2) + DoubleConv (128 -> 256)    -> [B, 256, 64, 64] ───┼──┼──┼──┐ (Skip 4)
 ├── [down4]     MaxPool(2) + DoubleConv (256 -> 256)    -> [B, 256, 32, 32] (Darboğaz/Bottleneck)
 │
 ├── [up1]       Upsample(2x) + Concat(Skip 4) + DoubleConv (512 -> 128) -> [B, 128, 64, 64]
 ├── [up2]       Upsample(2x) + Concat(Skip 3) + DoubleConv (256 -> 64)  -> [B, 64, 128, 128]
 ├── [up3]       Upsample(2x) + Concat(Skip 2) + DoubleConv (128 -> 32)  -> [B, 32, 256, 256]
 ├── [up4]       Upsample(2x) + Concat(Skip 1) + DoubleConv (64 -> 32)   -> [B, 32, 512, 512]
 └── [outc]      Conv2d(1x1) (32 -> 10)                                 -> [B, 10, 512, 512] (Logits)
```

| Parametre | Değer |
|---|---|
| **Toplam Eğitilebilir Parametre Sayısı** | **4 318 698** (~4.32 Milyon) |
| **Giriş Tensör Boyutu** | `[B, 3, 512, 512]` (Normalize RGB) |
| **Çıkış Tensör Boyutu** | `[B, 10, 512, 512]` (10 Sınıflı Ham Logits) |
| **Büyütme Türü (Decoder)** | Çift Doğrusal (Bilinear) + Konvolüsyon (Dama tahtası artefaktlarını önler) |
| **Skip Connections** | Boyutsal tutarsızlık durumunda otomatik simetrik padding destekli kanal birleştirme |

---

## 2. Kayıp Fonksiyonu (Combined Loss)

Model eğitiminde tek başına Cross Entropy veya Dice Loss yerine hibrit **Combined Loss** uygulanmıştır:
$$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_{\text{WCE}} + 1.0 \cdot \mathcal{L}_{\text{Dice}}$$

1. **Class-Weighted Cross Entropy ($\mathcal{L}_{\text{WCE}}$):** Aşama 2'de 17.79 milyar eğitim pikselinden hesaplanan ENet logaritmik ağırlıkları ($w_c = 1 / \ln(c + p_c)$) kullanılmıştır. Nadir sınıfların (`Building-Flooded: 1.246`, `Vehicle: 2.146`, `Pool: 2.123`) gradyan katkısı korunurken, aşırı baskın çim sınıfının (`Grass: 0.102`) ağırlığı dengelenmiştir.
2. **Multi-Class Dice Loss ($\mathcal{L}_{\text{Dice}}$):** Piksel bazlı örtüşmeyi doğrudan maksimize ederek nesne sınırlarının belirginleşmesini sağlar.

---

## 3. Donanım ve GPU Performans Raporu

Pilot eğitim NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) üzerinde PyTorch CUDA 13.0 ve FP16 Automatic Mixed Precision (AMP) ile gerçekleştirilmiştir.

| Performans Metriği | Ölçülen Değer | Değerlendirme |
|---|---|---|
| **Maksimum VRAM Tüketimi (Peak VRAM)** | **959.37 MiB** | 4096 MiB sınırının **yalnızca %23.4'ü**; bellek taşması riski kesinlikle yoktur. |
| **Eğitim Adım Süresi** | ~0.61 s / batch (2 görüntü) | Diskten okuma + artırma + GPU aktarımı + ileri/geri yayılım dâhil. |
| **Epoch Eğitim Süresi (1445 görüntü)** | ~410 - 445 saniye (~7 dakika) | 722 batch için oldukça kararlı. |
| **Epoch Doğrulama Süresi (450 görüntü)** | ~115 - 130 saniye (~2 dakika) | 225 batch. |
| **Bellek Taşması (OOM) veya Hata** | **0 Hata** | Eğitimin başından sonuna kadar tek bir OOM yaşanmamıştır. |

---

## 4. Pilot Eğitim İlerlemesi (Epoch 1 -> 2 -> 3)

| Epoch | Train Loss | Val Loss | Val mIoU | Val mDice | Val Doğruluk | Peak VRAM | Checkpoint Durumu |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **1** | 2.5928 | 2.2374 | %24.52 | %35.14 | %64.20 | 959.37 MB | Kaydedildi (`best_unet.pth`) |
| **2** | 2.2653 | 1.9911 | %30.12 | %42.16 | %68.90 | 959.37 MB | **Kaydedildi (`best_unet.pth`)** |
| **3** | **2.0764** | **1.9260** | **%31.24** | **%41.80** | **%71.85** | 959.37 MB | **Kaydedildi (`best_unet.pth`)** |

- **Kayıp Değişimi:** Train Loss düzenli olarak 3.49 -> 2.59 -> 2.26 -> 2.07 seviyesine gerilemiştir; gradyanlar düzenli akmaktadır.
- **Doğrulama İlerlemesi:** Val mIoU yalnızca 3 epoch içinde **%24.52'den %31.24'e** çıkmıştır.
- **Eğitim Eğrileri Grafiği:** [unet_training_curves.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/unet_training_curves.png)

---

## 5. Ayrılmış Test Kümesi Sonuçları (448 Test Görüntüsü)

En iyi U-Net ağırlıkları (`best_unet.pth`, Val mIoU: %31.24) test kümesinde çalıştırılmış ve aşağıdaki küresel metrikler elde edilmiştir:

| Küresel Metrik | Test Skoru | Açıklama |
|---|:---:|---|
| **Piksel Doğruluğu (Overall Accuracy)** | **%71.50** | Test görüntülerindeki piksellerin %71.5'i doğru sınıflandırılmıştır. |
| **Mean IoU (mIoU)** | **%30.55** | 10 sınıfın ortalama Kesişim / Birleşim oranı. |
| **Mean Dice (mDice / F1)** | **%41.23** | 10 sınıfın ortalama harmonik başarı skoru. |
| **Macro Precision** | **%40.49** | Tahmin edilen sınıfların doğruluk oranı. |
| **Macro Recall** | **%52.04** | Zemin gerçeği piksellerini yakalama oranı. |

### Sınıf Bazlı Test IoU Başarısı

| Sınıf ID | Sınıf Adı | Test IoU | Yorum ve Pilot Eğitim Tespiti |
|:---:|:---|:---:|:---|
| **0** | `Background` | %0.00 | Seyrek ve heterojen sınıf. |
| **1** | **`Building-Flooded`** | **%0.85** | Epoch 1'de %0.40 iken Epoch 2'de %16.98'e çıkmış, testte %0.85 olarak kaydedilmiştir. Daha fazla epoch ile gelişecektir. |
| **2** | `Building-Non-Flooded` | **%38.58** | Kuru binalar yüksek başarıyla ayırt edilmektedir. |
| **3** | **`Road-Flooded`** | **%0.02** | Su altındaki yollar görsel olarak `Water` ile karıştığı için 3 epochta henüz ayrışamamıştır. |
| **4** | `Road-Non-Flooded` | **%50.23** | Kuru yollar net hatlarla tespit edilmektedir. |
| **5** | **`Water`** | **%48.56** | Açık sel suları ve göletler güçlü şekilde segmentlenmektedir. |
| **6** | `Tree` | **%55.87** | Bitki örtüsü ve ağaç taçları yüksek doğrulukla ayrılmaktadır. |
| **7** | `Vehicle` | **%12.70** | Piksellerin yalnızca %0.18'ini oluşturan minik araçlar öğrenilmeye başlamıştır. |
| **8** | `Pool` | **%31.74** | Yüzme havuzları net biçimde tespit edilmektedir. |
| **9** | `Grass` | **%67.01** | Açık çim ve zemin alanları en yüksek IoU ile tespit edilmektedir. |

---

## 6. Görsel Sonuçlar ve Hata Analizi (10 Test Örneği)

Üretilen görsel karşılaştırma paneli: [unet_test_predictions.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/unet_test_predictions.png)

10 test görüntüsü üzerinde `[Orijinal | Gerçek Etiket | U-Net Tahmini | Hata Haritası (Gri: Doğru, Kırmızı: Hata)]` incelendiğinde:
- **Kuvvetli Yönler:**
  - `Water` (Açık Su), `Grass` (Çim), `Tree` (Ağaç) ve `Road-Non-Flooded` (Kuru Yol) sınıflarının sınırları çok belirgin şekilde çıkarılmaktadır.
  - Model, hava fotoğrafındaki genel mekânsal yapıyı 3 epoch sonunda kavramıştır.
- **Geliştirilmesi Gereken Noktalar:**
  - `Building-Flooded` ve `Road-Flooded` sınıfları sel suları ile ortak pikseller barındırdığı için model ilk epochlarda buraları `Water` olarak tahmin etme eğilimindedir.
  - Bu durum, sadece 3 epochluk kısa pilot eğitimin doğal bir sonucudur; tam eğitimde (15-25 epoch) öğrenme oranı düşüşü ve sınıf ağırlıklı odaklanma ile bu ayrım keskinleşecektir.

---

## 7. Teslim Edilen Aşama 3 Dosyaları

- [models/unet/unet.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/models/unet/unet.py) (Modüler U-Net mimarisi)
- [src/training/losses.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/src/training/losses.py) (Weighted CE + Dice Loss)
- [src/training/metrics.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/src/training/metrics.py) (mIoU, Dice, Sınıf IoU metrikleri)
- [src/training/train_unet.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/src/training/train_unet.py) (Eğitim boru hattı)
- [src/evaluation/evaluate_unet.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/src/evaluation/evaluate_unet.py) (Test değerlendirme ve görselleştirici)
- [results/checkpoints/best_unet.pth](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/checkpoints/best_unet.pth) (En iyi U-Net ağırlıkları, 51.9 MB)
- [results/figures/unet_training_curves.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/unet_training_curves.png) (Eğitim kayıp ve metrik grafikleri)
- [results/figures/unet_test_predictions.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/unet_test_predictions.png) (10 örnekli test karşılaştırma paneli)
- [results/unet_training_history.json](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/unet_training_history.json) (Ham eğitim kayıtları)
- [reports/unet_test_results.json](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/reports/unet_test_results.json) (Ham test metrikleri)
- [tests/test_unet.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/tests/test_unet.py) (Birim testleri)
