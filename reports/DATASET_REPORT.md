# DATASET_REPORT — FloodNet Supervised v1.0 (Aşama 1 Sonuç Raporu)

Bu rapor, veri setinin resmî kaynaktan indirilmesi, ZIP bütünlüğünün doğrulanması, 2343 görüntünün ve maskenin piksel düzeyinde incelenmesi, sınıf ID'lerinin resmî notlar ve maske histogramları üzerinden teyit edilmesi ve RTX 3050 GPU donanım testlerinin tamamlanmasıyla hazırlanmıştır.

---

## 1. Veri Setinin Kaynağı ve İndirme Bilgisi

| Parametre | Değer / Açıklama |
|---|---|
| **Resmî GitHub Deposu** | [FloodNet-Supervised_v1.0](https://github.com/BinaLab/FloodNet-Supervised_v1.0) |
| **İndirme Kaynağı** | Resmî README içindeki Dropbox bağlantısı |
| **İndirilen Dosya** | `FloodNet.zip` (13 057 835 433 bayt ≈ 13.06 GB) |
| **Kayıt ve Açılma Konumu** | `C:\Datasets\FloodNet\` |
| **ZIP Bütünlüğü (CRC Check)** | `zipfile.testzip()` ile kontrol edildi, 0 hata ile doğrulandı ve açıldı. |
| **Orijinal Dosyaların Korunması** | `FloodNet.zip` arşivi ve açılan orijinal yapılar eksiksiz korunmaktadır. |
| **Lisans** | Community Data License Agreement (Permissive-1.0) |
| **Akademik Referans** | Rahnemoonfar et al., *IEEE Access* 9, 89644–89654 (2021). |

---

## 2. Klasör ve Dosya Yapısı

Veri seti arşivi açıldığında iki ana dizin ortaya çıkmaktadır:
1. `FloodNet-Supervised_v1.0/` (Resmî 8-bit tek kanallı semantik segmentasyon maskeleri ve orijinal görüntüler - Ana çalışma verimiz)
2. `ColorMasks-FloodNetv1.0/` (Görselleştirme amaçlı RGB renkli maskeler ve renk paleti kılavuzu)

`FloodNet-Supervised_v1.0/` altındaki klasör dağılımı:
```text
C:\Datasets\FloodNet\FloodNet-Supervised_v1.0/
├── DATASET-VERSION-NOTE-v1.0.txt
├── train/
│   ├── train-org-img/      # 1445 adet JPG (RGB)
│   └── train-label-img/    # 1445 adet PNG (8-bit grayscale 'L' mod)
├── val/
│   ├── val-org-img/        # 450 adet JPG (RGB)
│   └── val-label-img/      # 450 adet PNG (8-bit grayscale 'L' mod)
└── test/
    ├── test-org-img/       # 448 adet JPG (RGB)
    └── test-label-img/     # 448 adet PNG (8-bit grayscale 'L' mod)
```

---

## 3. Görüntü Sayıları ve Eşleşme Analizi

Tüm split'ler (`train`, `val`, `test`) dosya bazında tek tek taranmış, dosya kökleri (`<id>.jpg` ↔ `<id>_lab.png`) eşleştirilmiştir:

| Split | Toplam Görüntü | Etiketli Çift | Maskesiz Görüntü | Görüntüsüz Maske | Eşleşme Oranı | Tekrarlı Anahtar |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Train** | 1445 | 1445 | 0 | 0 | **%100.0** | 0 |
| **Val** | 450 | 450 | 0 | 0 | **%100.0** | 0 |
| **Test** | 448 | 448 | 0 | 0 | **%100.0** | 0 |
| **TOPLAM** | **2343** | **2343** | **0** | **0** | **%100.0** | **0** |

- **Bozuk/Okunamayan Dosya:** 0 (2343 görüntü ve maskenin tamamı başarıyla okundu).
- **Splitler Arası Veri Sızıntısı (Data Leakage):** 0 (train, val ve test arasında ortak dosya bulunmamaktadır).
- **Çözünürlük Dağılımı:**
  - `4000x3000`: 1991 görüntü (Train: 1228, Val: 380, Test: 383)
  - `4592x3072`: 352 görüntü (Train: 217, Val: 70, Test: 65)
  - Tüm çiftlerde görüntü boyutu ile maske boyutu **birebir eşittir** (boyut uyumsuzluğu yoktur).

---

## 4. Doğrulanan Sınıf ID Değerleri ve Anlamları

Veri setindeki `DATASET-VERSION-NOTE-v1.0.txt` metni ve maskelerin piksel histogramları üzerinden sınıflar kesin olarak doğrulanmıştır:

| Sınıf ID | Sınıf Adı | Piksel % (Train) | Görüntü % (Train) | Açıklama ve Sel Ayrımı |
|:---:|:---|:---:|:---:|:---|
| **0** | `Background` | %1.74 | %6.8 | Arka plan ve sınıflandırılamayan yüzeyler |
| **1** | **`Building-Flooded`** | **%1.79** | **%10.3** | **Selden etkilenmiş / suyla çevrili bina** (149 train görüntüsü) |
| **2** | `Building-Non-Flooded` | %3.22 | %37.4 | Selden etkilenmemiş kuru bina (540 train görüntüsü) |
| **3** | **`Road-Flooded`** | **%3.14** | **%11.2** | **Sel suyu altında kalmış yol** (162 train görüntüsü) |
| **4** | `Road-Non-Flooded` | %5.43 | %49.2 | Kuru, ulaşıma açık yol (711 train görüntüsü) |
| **5** | `Water` | %11.12 | %46.2 | Nehir, göl, açık su birikintileri |
| **6** | `Tree` | %17.46 | %80.0 | Ağaç ve yoğun bitki örtüsü |
| **7** | `Vehicle` | %0.18 | %34.3 | Araçlar (küçük nesne sınıfı) |
| **8** | `Pool` | %0.21 | %22.9 | Yüzme havuzları |
| **9** | `Grass` | %55.71 | %92.1 | Çim ve açık yeşil alanlar (en baskın sınıf) |

> [!NOTE]
> **Sel Ayrımı Değerlendirmesi:** Veri seti, projenin temel gereksinimi olan **selden etkilenmiş bina/yol ayrımını doğrudan ve etiket seviyesinde desteklemektedir**. Train kümesinde 149 görüntüde `Building-Flooded` ve 162 görüntüde `Road-Flooded` etiketleri bulunmaktadır. Tüm veri setinde bu sayılar sırasıyla 245 ve 264 adettir.

---

## 5. Görselleştirme Çıktıları

Proje altyapısı tarafından üretilen ve diskte kayıtlı görseller:

1. **Sınıf Örnekleri (Her sınıf için 4 örnek; tam görüntü, renkli maske, sınıf vurgusu ve 600px yakın plan):**
   - [class_0_Background.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_0_Background.png)
   - [class_1_Building-Flooded.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_1_Building-Flooded.png)
   - [class_2_Building-Non-Flooded.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_2_Building-Non-Flooded.png)
   - [class_3_Road-Flooded.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_3_Road-Flooded.png)
   - [class_4_Road-Non-Flooded.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_4_Road-Non-Flooded.png)
   - [class_5_Water.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_5_Water.png)
   - [class_6_Tree.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_6_Tree.png)
   - [class_7_Vehicle.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_7_Vehicle.png)
   - [class_8_Pool.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_8_Pool.png)
   - [class_9_Grass.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_examples/class_9_Grass.png)

2. **Split Bazlı Rastgele Örnek Çiftler ve Dağılım Grafiği:**
   - [samples_train.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/samples_train.png)
   - [samples_val.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/samples_val.png)
   - [samples_test.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/samples_test.png)
   - [class_distribution.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel/FloodNet-Project/results/figures/class_distribution.png)

---

## 6. Donanım ve CUDA Doğrulaması (RTX 3050 Laptop GPU)

`C:\FloodNet_env` ortamı üzerinden gerçekleştirilen donanım test sonuçları:

| Test / Özellik | Ölçülen Değer | Durum |
|---|---|:---:|
| **GPU Modeli** | NVIDIA GeForce RTX 3050 Laptop GPU | ✅ |
| **Toplam VRAM** | 4096 MiB (4.0 GB) | ✅ |
| **Compute Capability** | 8.6 (Ampere mimarisi) | ✅ |
| **CUDA Sürümü** | CUDA 13.0 (PyTorch derlemesi) / 610.88 Sürücü | ✅ |
| **cuDNN Sürümü** | 9.2.4 (92400) | ✅ |
| **CPU vs GPU Doğrulaması** | Matmul & Conv2d CPU/GPU çıktısı birebir uyumlu | ✅ |
| **BF16 / FP16 Desteği** | Donanımsal olarak destekleniyor | ✅ |

### VRAM & Batch Kapasite Testi (TinySegNet ile)
| Çözünürlük | Batch Size | AMP (FP16) | Peak VRAM | Adım Süresi | Sonuç |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 512×512 | 4 | Kapalı (FP32) | 2672 MiB | 3.22 s | Başarılı |
| **512×512** | **4** | **Açık (AMP)** | **1661 MiB** | **0.19 s** | **En Hızlı & Kararlı (Önerilen)** |
| 512×512 | 8 | Açık (AMP) | 3311 MiB | 1.29 s | Başarılı |
| 768×768 | 4 | Açık (AMP) | 3725 MiB | 1.45 s | Başarılı (< 4 GB) |
| 1024×1024 | 2 | Açık (AMP) | 3311 MiB | 1.02 s | Başarılı |

---

## 7. Model Eğitimi Açısından Kritik Bulgular ve Ön İşleme Stratejisi

1. **Aşırı Çözünürlük ve VRAM:** Orijinal görüntüler 4000×3000 pikseldir. 4 GB VRAM ile tam görüntü eğitimi mümkün değildir.
   - **Öneri:** Görüntülerin çevrimdışı (offline) olarak 1024×768 veya 1024×1024 boyutuna küçültülüp `data/processed/` klasörüne önbelleğe alınması; eğitim sırasında 512×512 rastgele kırpma (random crop) ve AMP (fp16) kullanılması.
2. **Sınıf Dengesizliği (Class Imbalance):**
   - Çim (`Grass`) alanı piksellerin %55.7'sini kaplarken, Araç (`Vehicle`) %0.18 ve Havuz (`Pool`) %0.21 kaplamaktadır. En sık ve en nadir sınıf arasında 304 kat fark vardır.
   - **Öneri:** Kayıp fonksiyonunda Focal Loss veya Class-Weighted Cross Entropy + Dice Loss kombinasyonu kullanılmalıdır.
3. **Sel Sınıflarının Temsili:** `Building-Flooded` (%1.79 piksel, %10.3 görüntü) ve `Road-Flooded` (%3.14 piksel, %11.2 görüntü) sınıflarını içeren örneklerin eğitimde eşit temsil edilmesi için dengeli örnekleme (weighted sampler) uygulanmalıdır.
4. **Maske İnterpolasyonu Kuralı:** Görüntüler çift doğrusal (bilinear/bicubic) küçültülebilirken, maskeler **kesinlikle en yakın komşu (nearest-neighbor)** ile küçültülmelidir; aksi halde ara piksel değerleri (yapay sınıf ID'leri) oluşur.

---

## 8. Aşama 2: Ön İşleme ve Veri Yükleyici Altyapısı (Tamamlandı ✅)

- **Augmentation Pipeline:** `src/preprocessing/augmentation.py` (ve kök `augmentation.py`) oluşturuldu. Eğitim kümesinde yatay/dikey çevirme, 90° döndürme, parlaklık/kontrast ve renk ayarlamaları entegre edildi.
- **Sınıf Ağırlıkları:** 1445 eğitim maskesinden Median Frequency, ENet Log ve Inverse Frequency yöntemleriyle hesaplanarak `reports/class_weights.json` dosyasına kaydedildi.
- **PyTorch Dataset & DataLoader:** `src/data/dataset.py` ve `src/data/dataloader.py` oluşturuldu. Tembel yükleme ile 16 GB RAM sınırına uyum sağlandı.
- **Batch Görselleştirmesi:** [batch_sample.png](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel\FloodNet-Project\results/figures/batch_sample.png) üretildi.
- **Birim Testleri:** `tests/test_preprocessing.py` ve `tests/test_data_inspection.py` ile toplam 11 test %100 başarıyla geçti.
- **Ayrıntılı Rapor:** [PREPROCESSING_REPORT.md](file:///c:/Users/numan/OneDrive/Desktop/Görüntü_İşleme_Sel\FloodNet-Project\reports/PREPROCESSING_REPORT.md) dokümanında sunulmuştur.
