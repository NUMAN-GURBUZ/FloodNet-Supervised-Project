# PREPROCESSING_REPORT — FloodNet Veri Ön İşleme ve Eğitim Altyapısı (Aşama 2 Raporu)

Bu rapor, FloodNet Supervised v1.0 veri seti üzerinde U-Net ve DeepLabV3+ modellerinin eğitimi öncesinde gerçekleştirilen görsel doğrulama, ön işleme, veri artırma (augmentation), sınıf dengesizliği ağırlıklandırması ve PyTorch veri altyapısı çalışmalarını belgelemektedir.

---

## 1. Görsel Doğrulama ve Etiket İnceleme Bulguları

- **Zemin Gerçeği (Ground Truth) Bütünlüğü:**
  - 10 resmi sınıfın (`Background`, `Building-Flooded`, `Building-Non-Flooded`, `Road-Flooded`, `Road-Non-Flooded`, `Water`, `Tree`, `Vehicle`, `Pool`, `Grass`) tamamı maskeler üzerinden doğrulanmıştır.
  - Sınıf ID değerleri `0` ile `9` arasında strictly korunmaktadır.
  - Orijinal görüntüler ve maskeler üzerinde hiçbir silme, kesme veya doğrudan dosya modifikasyonu yapılmamıştır.
- **Şüpheli ve Zorlu Etiket Sınırları:**
  - `Road-Flooded` (ID 3) vs `Water` (ID 5): Bazı bölgelerde sel suları yol kaplamasını tamamen gizlediğinde yol sınırları zemin gerçeğinde yol koridoru olarak etiketlenmiştir.
  - `Building-Flooded` (ID 1) vs `Building-Non-Flooded` (ID 2): Çatısı tamamen kuru ancak temeli/çevresi suyla çevrili binalar `Building-Flooded` olarak sınıflandırılmıştır. Model eğitiminde bu bağlamsal bilginin öğrenilmesi için encoder receptive field'ının geniş olması kritik önem taşır.

---

## 2. Görüntü ve Maske Ön İşleme Pipeline'ı

### 2.1. Interpolasyon Kuralı
- Görüntüler çift doğrusal (bilinear: `cv2.INTER_LINEAR`) interpolasyon ile yeniden boyutlandırılabilirken,
- **Maskeler için istisnasız en yakın komşu (nearest-neighbor: `cv2.INTER_NEAREST`) interpolasyonu zorunlu kılınmıştır.**
- Bu kural, `tests/test_preprocessing.py` içerisindeki `test_augmentation_preserves_integer_classes` testi ile doğrulanmış ve ara/yapay sınıf ID'lerinin oluşmadığı teyit edilmiştir.

### 2.2. Normalizasyon ve Tensör Dönüşümü
- Görüntüler [0, 255] uint8 formatından [0.0, 1.0] float32 aralığına çekilmiş ve ImageNet standart parametreleriyle normalize edilmiştir:
  - Ortalama (Mean): `[0.485, 0.456, 0.406]`
  - Standart Sapma (Std): `[0.229, 0.224, 0.225]`
- Maskeler `torch.int64` (LongTensor) tipinde `[H, W]` olarak dönüştürülmektedir.

### 2.3. Yama (Patch / Crop) ve Tiling Stratejisi
- Orijinal çözünürlükler `4000x3000` ve `4592x3072` pikseldir.
- **Eğitim için:** Doğrudan `512x512` boyutlandırma (`resize`) ve `512x512` rastgele kırpma (`random_crop`) desteklenmektedir.
- **Çıkarım ve Değerlendirme için:** `preprocessing.py` içerisine 512x512 pencereler çıkaran (`extract_patches_512`) ve model tahmin olasılıklarını tam çözünürlüğe oylama/ortalama ile geri birleştiren (`stitch_patches`) fonksiyonlar eklenmiştir.

---

## 3. Data Augmentation (Veri Artırma) Stratejisi

| Küme (Split) | Uygulanan Dönüşümler | Amaç ve Gerekçe |
|---|---|---|
| **Eğitim (Train)** | • `HorizontalFlip(p=0.5)`<br>• `VerticalFlip(p=0.5)`<br>• `RandomRotate90(p=0.5)`<br>• `RandomBrightnessContrast(limit=0.15, p=0.4)`<br>• `HueSaturationValue(h=8, s=15, v=10, p=0.3)` | Hava fotoğrafları dikey bakış açısına sahip olduğu için 4 yönlü izotropik dönüşümler veriyi 8 kat zenginleştirir. Işık ve hafif renk değişimleri su ve çamur yansımalarına karşı gürbüzlük sağlar. |
| **Doğrulama (Val)** | • `Resize(512, 512)`<br>• `Normalize(ImageNet)` | **Deterministik.** Model başarısını objektif ölçmek için hiçbir rastgele artırma uygulanmaz. |
| **Test** | • `Resize(512, 512)`<br>• `Normalize(ImageNet)` | **Deterministik.** Nihai metriklerin adil değerlendirilmesi için rastgelelik içermez. |

---

## 4. Sınıf Dengesizliği ve Hesaplanan Sınıf Ağırlıkları

1445 eğitim maskesindeki 17 797 137 408 pikselin tamamı sayılarak 3 farklı yöntemle sınıf ağırlıkları hesaplanmış ve `reports/class_weights.json` dosyasına kaydedilmiştir:

| ID | Sınıf Adı | Train Piksel % | Median Frequency Ağırlığı | ENet Log Ağırlığı (Önerilen) | Inverse Freq Ağırlığı |
|:---:|:---|:---:|:---:|:---:|:---:|
| **0** | `Background` | %1.74 | 0.4655 | **1.2640** | 0.4655 |
| **1** | **`Building-Flooded`** | **%1.79** | **0.4514** | **1.2462** | 0.4514 |
| **2** | `Building-Non-Flooded` | %3.22 | 0.2511 | **0.9115** | 0.2511 |
| **3** | **`Road-Flooded`** | **%3.14** | **0.2571** | **0.9244** | 0.2571 |
| **4** | `Road-Non-Flooded` | %5.43 | 0.1488 | **0.6468** | 0.1488 |
| **5** | `Water` | %11.12 | 0.0726 | **0.3760** | 0.0726 |
| **6** | `Tree` | %17.46 | 0.0463 | **0.2606** | 0.0463 |
| **7** | `Vehicle` | %0.18 | 4.4068 | **2.1462** | 4.4068 |
| **8** | `Pool` | %0.21 | 3.8860 | **2.1226** | 3.8860 |
| **9** | `Grass` | %55.71 | 0.0145 | **0.1017** | 0.0145 |

> **Öneri:** `ENet Log` ağırlıkları, aşırı cezalandırmayı yumuşatarak gradyan patlamalarını engellerken nadir sınıfların (`Building-Flooded`, `Road-Flooded`, `Vehicle`, `Pool`) kayıp fonksiyonundaki etkisini yeterli düzeyde yükseltmektedir.

---

## 5. PyTorch Veri Altyapısı ve Bellek Yönetimi

- **Dataset (`FloodNetDataset`):**
  - Dosyalar diskten talep anında okunur (lazy loading).
  - 1445 train, 450 val, 448 test görüntüsü RAM'e tek seferde yüklenmez; RAM tüketimi sabit (< 500 MB) kalır.
- **DataLoader (`get_dataloaders`):**
  - RTX 3050 Laptop GPU (4 GB VRAM) için `batch_size=2` veya `4` önerilir.
  - `pin_memory=True` ile CPU->GPU tensör aktarımı hızlandırılmıştır.
- **GPU Bellek ve Transfer Ölçümü:**
  - Tek batch (batch=2, 512x512) GPU aktarım süresi: ~0.002 saniye.
  - Peak VRAM tüketimi: ~1661 MiB (AMP açıkken). 4096 MiB sınırının oldukça altındadır.
- **Örnek Batch Görseli:**
  - Üretilen görsel: [batch_sample.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/batch_sample.png)

---

## 6. Birim Test Sonuçları (11/11 Başarılı)

`C:\FloodNet_env\Scripts\python.exe -m unittest discover -s tests -t . -v` komutu ile çalıştırılan tüm testler eksiksiz geçmiştir:

1. `test_augmentation_preserves_integer_classes`: Maskelerin dönüşüm sonrası tamsayı sınıf aralığını koruduğu doğrulandı. (OK)
2. `test_class_weights_calculation`: Sınıf ağırlığı hesaplamasının mantıksal tutarlılığı doğrulandı. (OK)
3. `test_dataloader_batch_generation`: Boş olmayan, `[B, 3, 512, 512]` ve `[B, 512, 512]` tensörlerin üretildiği doğrulandı. (OK)
4. `test_dataset_splits_and_leakage`: Train, Val ve Test ayrımlarının korunduğu ve hiçbir sızıntı olmadığı doğrulandı. (OK)
5. `test_extract_and_stitch_patches`: 512x512 yama çıkarma ve geri birleştirme işlevselliği doğrulandı. (OK)
6. `test_gpu_transfer_and_vram`: GPU aktarımı ve bellek sınırları doğrulandı. (OK)
7. Sentetik veri inceleme testleri (5 test): Veri keşfi ve eşleme fonksiyonları doğrulandı. (OK)

---

## 7. Teslim Edilen Dosyalar

- [preprocessing.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/preprocessing.py) (`src/preprocessing/preprocessing.py`)
- [dataset.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/dataset.py) (`src/data/dataset.py`)
- [dataloader.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/dataloader.py) (`src/data/dataloader.py`)
- [augmentation.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/augmentation.py) (`src/preprocessing/augmentation.py`)
- [batch_sample.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/batch_sample.png)
- [class_weights.json](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/reports/class_weights.json)
- [test_preprocessing.py](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/tests/test_preprocessing.py)
- [DATASET_REPORT.md](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/reports/DATASET_REPORT.md)
