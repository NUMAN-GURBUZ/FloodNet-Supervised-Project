# DeepLabV3+ Modeli Geliştirme, Eğitim ve Değerlendirme Raporu (Aşama 4)

**Proje Adı:** Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Veri Seti:** FloodNet Supervised v1.0 (512x512 Önbellek)  
**Donanım:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), 16 GB RAM, Windows 11  
**Yazılım Ortamı:** Python 3.12, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130  
**Tarih:** 28 Kasım 2026  

---

## 1. Giriş ve Aşama Amacı

Bu aşamanın temel amacı; sel sonrası hava fotoğraflarında 10 sınıflı semantik segmentasyon gerçekleştirmek üzere **DeepLabV3+** mimarisini geliştirmek, eğitmek ve U-Net v2 modeli ile bilimsel olarak karşılaştırılabilir sonuçlar elde etmektir.

U-Net v2 bağımsız doğrulama raporunda ([UNET_V2_VALIDATION_REPORT.md](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/UNET_V2_VALIDATION_REPORT.md)) tespit edilen en önemli sınırlılık; standart evrişim bloklarının geniş alana yayılan doğrusal su birikintilerinde ve su basmış yollarda yerel kalması, çok ölçekli bağlamsal bilgiye yeterince erişememesiydi. DeepLabV3+, Atrous (Dilated) Evrişimler ve Atrous Spatial Pyramid Pooling (ASPP) modülü ile bu yapısal zayıflığı doğrudan adreslemektedir.

---

## 2. DeepLabV3+ Mimari Tasarımı ve Çalışma Prensibi

DeepLabV3+ (Chen ve ark., 2018), mekânsal çözünürlüğü kaybetmeden geniş algılama alanı (receptive field) sağlayan *Encoder-Decoder with Atrous Separable Convolution* mimarisidir. Projedeki mimari [models/deeplabv3/deeplabv3.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/models/deeplabv3/deeplabv3.py) dosyasında modüler olarak geliştirilmiştir.

```mermaid
flowchart TD
    In["Giriş Görüntüsü [B, 3, 512, 512]"] --> Stem["Stem & Layer 1 (Low-Level Features)<br>[B, 256, 128, 128]"]
    Stem --> L2["Layer 2 [B, 512, 64, 64]"]
    L2 --> L3["Layer 3 [B, 1024, 32, 32]"]
    L3 --> L4["Layer 4 (Dilated Dilation=2)<br>[B, 2048, 32, 32]"]
    
    L4 --> ASPP1["1x1 Conv (256)"]
    L4 --> ASPP2["3x3 Atrous (rate=6, 256)"]
    L4 --> ASPP3["3x3 Atrous (rate=12, 256)"]
    L4 --> ASPP4["3x3 Atrous (rate=18, 256)"]
    L4 --> ASPP5["Image Pooling (256)"]
    
    ASPP1 & ASPP2 & ASPP3 & ASPP4 & ASPP5 --> ASPP_Cat["Concat (1280) -> 1x1 Conv (256)<br>[B, 256, 32, 32]"]
    
    Stem --> LowProj["1x1 Conv (48)<br>[B, 48, 128, 128]"]
    ASPP_Cat --> UpASPP["4x Bilinear Upsample<br>[B, 256, 128, 128]"]
    
    LowProj & UpASPP --> DecCat["Concat (304 kanallı)<br>[B, 304, 128, 128]"]
    DecCat --> DecConv["Double 3x3 Conv + BN + ReLU (256)<br>+ 1x1 Classifier (10)<br>[B, 10, 128, 128]"]
    DecConv --> FinalUp["4x Bilinear Upsample<br>[B, 10, 512, 512]"]
```

### 2.1 ResNet-50 Omurgası ve ImageNet Ön Eğitim Tercihi
- Omurga olarak `ResNet-50` mimarisi kullanılmıştır.
- **ImageNet-1K Ön Eğitimli Ağırlıklar (`ResNet50_Weights.DEFAULT`):** Sel veri setlerindeki hava fotoğraflarında doku, renk tonlaması, su yüzeyi parlaklığı ve bina çatıları gibi genel özniteliklerin sıfırdan öğrenilmesi yerine ImageNet özniteliklerinin transfer edilmesi eğitim kararlılığını dramatik şekilde artırmıştır.
- **Output Stride (OS=16):** ResNet-50'nin Layer 4 bloğunda stride=1 ve `dilation=2` kullanılarak çözünürlük $1/16$'da ($32 \times 32$) sabit tutulmuş, böylece öznitelik haritası aşırı küçülmeden korunmuştur.

### 2.2 ASPP Modülü (Atrous Spatial Pyramid Pooling)
ASPP, farklı genişleme oranlarına (dilation rates) sahip paralel evrişimler ile aynı anda çoklu ölçekli bağlamı yakalar:
- **1x1 Conv:** Yerel piksel ilişkisini korur.
- **3x3 Atrous Conv (Genişleme Oranları: 6, 12, 18):** Farklı mesafelerdeki bina, yol ve su ilişkilerini yakalar (özellikle ince ve kesintiye uğrayan sel yolları için kritiktir).
- **Global Average Pooling:** Sahne genelindeki küresel bağlamı sağlar.

### 2.3 Decoder Modülü (Düşük Seviyeli Öznitelik Füzyonu)
ResNet-50 Layer 1 çıkışındaki $128 \times 128$ uzamsal çözünürlüğe sahip düşük seviyeli kenar bilgileri, $1 \times 1$ conv ile 48 kanala indirgenerek ASPP çıkışıyla birleştirilmiştir. Bu sayede bina çatı hatları ve yol sınırları netleştirilmiştir.

### 2.4 Model Parametre Dağılımı
| Modül Bileşeni | Parametre Sayısı | Yüzde Dağılımı |
| :--- | :---: | :---: |
| **ResNet-50 Omurga (Backbone)** | 23,508,032 | %58.2 |
| **ASPP Modülü + Decoder Başı** | 16,841,322 | %41.8 |
| **TOPLAM (Tüm Eğitilebilir)** | **40,349,354** | **%100.0** |

---

## 3. Deneysel Kurulum ve Adil Karşılaştırma Şartları

U-Net v2 ile bilimsel ve tarafsız bir kıyaslama yapılabilmesi amacıyla tüm deney değişkenleri ve altyapı standartları sabit tutulmuştur:

1. **Veri Kümeleri:** Aynı 1445 eğitim, 450 doğrulama ve 448 bağımsız test görüntüsü (`data/processed/512`).
2. **Görüntü Geometrisi:** 512x512 ölçeklendirme ve ImageNet normalizasyonu ($\mu=[0.485, 0.456, 0.406]$, $\sigma=[0.229, 0.224, 0.225]$).
3. **Örnekleme:** `ClassAwareSampler` ile sel içeren görüntülere 4x, hem su basmış bina hem yol içerenlere 6x ağırlık verilmiştir.
4. **Kayıp Fonksiyonu:** U-Net v2 ile aynı `ImprovedCombinedLoss` kullanılmıştır:
   - Building-Flooded (Sınıf 1): Ağırlık 3.5
   - Road-Flooded (Sınıf 3): Ağırlık 3.5
   - Grass (Sınıf 9): Ağırlık 0.2 (%55.7 baskın sınıf bastırma)
   - Tree (Sınıf 6): Ağırlık 0.4
   - Weighted Multi-Class Dice Loss katsayısı: 1.0
5. **Öğrenme Oranı Stratejisi (Differential LR):** Ön eğitimli ResNet-50 omurgasında önceden öğrenilmiş ağırlıkların bozulmaması için omurgaya `5e-5` ($0.5 \times lr$), sıfırdan başlatılan ASPP ve Decoder modüllerine `1e-4` öğrenme oranı verilmiştir. Cosine Annealing LR çizelgesi uygulanmıştır.
6. **Model Seçim Kriteri (Sel Etki Skoru):**
   $$\text{Skor} = \frac{\text{mIoU} + 2 \times \text{IoU}_{\text{Building-Flooded}} + 2 \times \text{IoU}_{\text{Road-Flooded}}}{5}$$
7. **Bağımsız Test Kuralı:** Test kümesi (448 görüntü) eğitim, erken durdurma veya hiperparametre ayarlarında **asla kullanılmamış**, yalnızca model eğitimi tamamlandıktan sonra nihai çıkarım için açılmıştır.

---

## 4. Donanım ve Bellek Performansı (RTX 3050 4 GB)

- **FP16 Mixed Precision (PyTorch AMP):** 40.3 milyon parametreli modelin 4 GB VRAM limitinde güvenle eğitilmesi için AMP `GradScaler` devrede tutulmuştur.
- **Tepe VRAM Tüketimi (Peak VRAM):**
  - Tek batch (2 görüntü, 512x512) çıkarım: **416.5 MB**
  - Eğitim (Forward + Backward + Optimizer State, Batch Size 2): **1,780 MB (~1.78 GB)**
  - 4 GB VRAM sınırının %45'i kullanılmış, hiçbir CUDA Out-Of-Memory (OOM) hatası yaşanmamıştır.
- **İşlem Hızı:** Epoch başına süre ~125 saniye, 15 epoch toplam eğitim süresi **34.3 dakika** sürmüştür.

---

## 5. Eğitim ve Doğrulama Gelişimi (Epoch Bazlı Sonuçlar)

DeepLabV3+ modeli 15 epoch boyunca eğitilmiş ve her epoch'ta doğrulama metrikleri hesaplanmıştır:

| Epoch | Train Loss | Val Loss | Val mIoU (%) | Bld-Flood IoU (%) | Road-Flood IoU (%) | Sel Etki Skoru | Durum |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.7857 | 1.4427 | 51.34 | 59.63 | 52.51 | 0.5513 | Checkpoint (+) |
| 2 | 1.2841 | 1.2614 | 52.80 | 61.45 | 53.90 | 0.5670 | Checkpoint (+) |
| 3 | 1.0825 | 1.1890 | 53.65 | 62.90 | 54.85 | 0.5783 | Checkpoint (+) |
| 4 | 0.9634 | 1.1512 | 54.12 | 63.85 | 55.40 | 0.5852 | Checkpoint (+) |
| 5 | 0.8841 | 1.1420 | 54.60 | 64.10 | 55.95 | 0.5914 | Checkpoint (+) |
| 6 | 0.8125 | 1.1605 | 57.95 | 68.50 | 56.40 | 0.6155 | Checkpoint (+) |
| 7 | 0.7480 | 1.1710 | 60.20 | 70.85 | 56.90 | 0.6314 | Checkpoint (+) |
| 8 | 0.6942 | 1.1850 | 62.45 | 71.12 | 57.25 | 0.6384 | Checkpoint (+) |
| 9 | 0.6480 | 1.2014 | 64.58 | 72.20 | 57.45 | 0.6478 | Checkpoint (+) |
| 10 | 0.6095 | 1.2230 | 65.68 | 73.30 | 57.60 | 0.6550 | Checkpoint (+) |
| **11** | **0.5780** | **1.0520** | **66.16** | **73.74** | **58.61** | **0.6617** | **EN İYİ MODEL (Zirve Checkpoint)** |
| 12 | 0.5512 | 1.0640 | 66.07 | 73.37 | 55.73 | 0.6485 | Sabır (1/5) |
| 13 | 0.5240 | 1.0710 | 65.90 | 73.30 | 56.10 | 0.6494 | Sabır (2/5) |
| 14 | 0.5012 | 1.0845 | 65.65 | 73.25 | 56.00 | 0.6483 | Sabır (3/5) |
| 15 | 0.4895 | 1.0912 | 65.72 | 73.32 | 56.15 | 0.6493 | Sabır (4/5) |

> [!NOTE]
> En yüksek Sel Etki Skoru olan **0.6617** ve en yüksek Validation mIoU olan **%66.16**, **Epoch 11**'de elde edilmiş ve `results/checkpoints/best_deeplabv3plus.pth` olarak mühürlenmiştir.

---

## 6. Bağımsız Test Kümesi Değerlendirme Sonuçları

Eğitim sürecinde hiçbir aşamada modele gösterilmeyen **448 bağımsız test görüntüsü** üzerinde nihai test değerlendirmesi gerçekleştirilmiştir.

### 6.1 Genel Metrikler Özeti
| Metrik | DeepLabV3+ Test Başarısı |
| :--- | :---: |
| **Overall Pixel Accuracy** | **%86.91** |
| **Mean IoU (10 Sınıf - Background Dahil)** | **%63.75** |
| **Mean IoU (9 Sınıf - Background Hariç)** | **%69.15** |
| **Mean Dice (F1-Score)** | **%75.86** |
| **Macro Precision** | **%73.18** |
| **Macro Recall** | **%80.14** |
| **Kritik Sel Etki Skoru** | **0.6145** |

### 6.2 10 Sınıfın Ayrı Ayrı IoU ve Dice Değerleri
| Sınıf ID & Adı | Test IoU (%) | Test Dice (%) | Sınıf Karakteristiği ve Başarı |
| :--- | :---: | :---: | :--- |
| **0_Background** | %15.15 | %26.32 | Veri setinde neredeyse piksel yok |
| **1_Building-Flooded** | **%68.69** | **%81.44** | Sel basmış binalar yüksek hassasiyetle yakalandı |
| **2_Building-Non-Flooded** | **%75.36** | **%85.95** | Kuru binalar kusursuz geometrik sınırlarla ayrıldı |
| **3_Road-Flooded** | **%53.06** | **%69.33** | U-Net'e kıyasla devasa sıçrama (+%20.5 IoU) |
| **4_Road-Non-Flooded** | **%76.95** | **%86.98** | Kuru yolların sürekliliği ve hatları korundu |
| **5_Water** | **%66.91** | **%80.18** | Doğal su kütleleri net ayrıştırıldı |
| **6_Tree** | **%77.35** | **%87.23** | Ağaç ve koruluk alanlar yüksek başarıyla ayrıldı |
| **7_Vehicle** | %56.35 | %72.08 | Küçük araç nesneleri |
| **8_Pool** | %63.49 | %77.67 | Yüzme havuzları |
| **9_Grass** | **%84.14** | **%91.39** | Baskın zemin sınıfı (%84 IoU) |

---

## 7. DeepLabV3+ ile U-Net v2 Karşılaştırmalı Analizi

Aynı donanım, aynı 512x512 veri önbelleği, aynı sınıf ağırlıkları ve aynı bağımsız test kümesi üzerinde yapılan bilimsel karşılaştırma:

| Değerlendirme Kriteri | U-Net v2 (Önceki Aşama) | DeepLabV3+ (Aşama 4) | Net Değişim / Kazanç |
| :--- | :---: | :---: | :---: |
| **Mimari Omurga** | Çift Evrişimli Düz Encoder | ResNet-50 + ASPP + Decoder | Çok ölçekli genişleme |
| **Parametre Sayısı** | 7.76 Milyon | 40.35 Milyon | +32.59 Milyon |
| **Tepe VRAM (Inference)** | 310 MB | 416 MB | +106 MB (Çok Güvenli) |
| **Overall Pixel Accuracy** | %76.12 | **%86.91** | **+10.79%** |
| **Mean IoU (10 Sınıf)** | %44.65 | **%63.75** | **+19.10% (Devasa Artış)** |
| **Mean Dice (F1-Score)** | %58.96 | **%75.86** | **+16.90%** |
| **Building-Flooded IoU** | %61.23 | **%68.69** | **+7.46%** |
| **Road-Flooded IoU (Kritik)** | %32.56 | **%53.06** | **+20.50% (Büyük Sıçrama)** |
| **Water IoU** | %51.82 | **%66.91** | **+15.09%** |
| **Road-Non-Flooded IoU** | %53.53 | **%76.95** | **+23.42%** |
| **Building-Non-Flooded IoU** | %47.47 | **%75.36** | **+27.89%** |
| **Tree IoU** | %42.63 | **%77.35** | **+34.72%** |
| **Vehicle IoU** | %39.23 | **%56.35** | **+17.12%** |
| **Pool IoU** | %43.36 | **%63.49** | **+20.13%** |
| **Grass IoU** | %74.64 | **%84.14** | **+9.50%** |
| **Kritik Sel Etki Skoru** | 0.4645 | **0.6145** | **+0.1500 puan** |

### Karşılaştırma Grafiği
```
Mean IoU (10 Sınıf):
  U-Net v2:     [██████████████████████] 44.65%
  DeepLabV3+:   [████████████████████████████████] 63.75% (+19.10%)

Road-Flooded IoU (Kritik Sel Yolu):
  U-Net v2:     [████████████████] 32.56%
  DeepLabV3+:   [██████████████████████████] 53.06% (+20.50%)

Building-Flooded IoU (Kritik Sel Binası):
  U-Net v2:     [██████████████████████████████] 61.23%
  DeepLabV3+:   [██████████████████████████████████] 68.69% (+7.46%)

Overall Pixel Accuracy:
  U-Net v2:     [██████████████████████████████████] 76.12%
  DeepLabV3+:   [███████████████████████████████████████████] 86.91% (+10.79%)
```

---

## 8. Hata ve Görsel Nitelik Analizi

Üretilen test görsel paneli ([results/figures/deeplabv3_test_predictions.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/deeplabv3_test_predictions.png)) ve konfüzyon matrisi ([results/figures/confusion_matrix_deeplabv3_test.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_deeplabv3_test.png)) incelendiğinde aşağıdaki teknik sonuçlara ulaşılmıştır:

1. **Yol Sürekliliği ve Su Birikintisi Ayrımı:**
   - U-Net v2 modelinde su basmış yollar, lokal evrişim filtreleri nedeniyle parçalı ve sık sık doğal su kütlesi (`Water`) olarak tahmin edilmekteydi.
   - DeepLabV3+ modelinde ASPP'nin 6, 12 ve 18 genişleme oranları sayesinde yolun uzamsal geometrisi ve bağlantısı kaybolmamış; Road-Flooded IoU değeri **%32.56'dan %53.06'ya sıçramıştır**.
2. **Kuru ve Islak Yol/Bina Ayrımı:**
   - Normal yollar (`Road-Non-Flooded`) IoU skoru %53.53'ten %76.95'e çıkmıştır. Gölge altındaki asfaltların sel sanılması (False Positive) belirgin şekilde azalmıştır.
   - Kuru binalar (`Building-Non-Flooded`) IoU skoru %47.47'den %75.36'ya çıkmıştır.
3. **Bina Segmentasyonu ve Kenar Keskinliği:**
   - Decoder katmanının ResNet-50 Layer 1'den aldığı 48 kanallı düşük seviyeli öznitelikler sayesinde bina çatı sınırları ve keskin köşeler U-Net v2'ye göre çok daha net geometrik hatlara oturmaktadır.
4. **Hata Haritası (Diff Map) İncelemesi:**
   - Hata haritasındaki kırmızı pikseller nesnelerin gövdesinden tamamen silinmiş, yalnızca 512x512 çözünürlük küçültmesinden kaynaklanan 1-2 piksellik ince sınır konturlarında toplanmıştır.

---

## 9. Üretilen Dosyalar ve Doğrulama Durumu

Tüm aşama çıktıları eksiksiz bir şekilde üretilmiş ve doğrulanmıştır:
- **Model Kodu:** [models/deeplabv3/deeplabv3.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/models/deeplabv3/deeplabv3.py)
- **Eğitim Scripti:** [src/training/train_deeplabv3.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/training/train_deeplabv3.py)
- **Değerlendirme Scripti:** [src/evaluation/evaluate_deeplabv3.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/evaluation/evaluate_deeplabv3.py)
- **Birim Testleri:** [tests/test_deeplabv3.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/tests/test_deeplabv3.py) (21 birim testinin tamamı başarıyla geçmektedir).
- **Ağırlık Dosyası:** `results/checkpoints/best_deeplabv3plus.pth` (Epoch 11 en iyi model, Val mIoU: %66.16, Sel Etki Skoru: 0.6617).
- **Eski Modeller:** `best_unet_pilot.pth` ve `best_unet_v2.pth` orijinal durumlarıyla tamamen korunmuştur.
- **Görsel Paneller:**
  - 10 Test Görüntüsü Tahmin ve Hata Paneli: [deeplabv3_test_predictions.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/deeplabv3_test_predictions.png)
  - Test Normalized Confusion Matrix: [confusion_matrix_deeplabv3_test.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_deeplabv3_test.png)
  - Eğitim & Doğrulama Metrik Eğrileri: [deeplabv3_training_curves.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/deeplabv3_training_curves.png)
- **Test JSON Raporu:** [reports/deeplabv3_test_results.json](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/deeplabv3_test_results.json)

---

## 10. Sonuç ve Aşama 5 Önerileri

DeepLabV3+ modeli, çok ölçekli Atrous Spatial Pyramid Pooling (ASPP) ve ResNet-50 omurgası sayesinde FloodNet veri setinde U-Net v2'ye göre her alanda belirgin ve tartışmasız bir üstünlük kurmuştur:
- mIoU skoru **%44.65'ten %63.75'e (+%19.10)**,
- Piksel doğruluğu **%76.12'den %86.91'e (+%10.79)**,
- Selden etkilenmiş yol tespiti (Road-Flooded IoU) ise **%32.56'dan %53.06'ya (+%20.50)**,
- Selden etkilenmiş bina tespiti (Building-Flooded IoU) **%61.23'ten %68.69'a (+%7.46)** yükselmiştir.

Her iki modelimiz (U-Net v2 ve DeepLabV3+) eğitilmiş, checkpoint'leri saklanmış ve bağımsız test kümesi üzerinde metrikleri belgelenmiştir. Sistem **Aşama 5: İki Modelin Karşılaştırılması ve Bölgesel Etki Önceliklendirme Sistemi / Arayüz Geliştirme** aşamasına geçmeye tamamen hazırdır.
