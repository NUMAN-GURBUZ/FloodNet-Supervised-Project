# U-Net Modeli Pilot Sonuçlarının Analizi ve İyileştirme Raporu (Aşama 3.1)

**Proje:** Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Tarih:** 28 Kasım 2026  
**Donanım:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) | 16 GB Sistem RAM | Windows  
**Çalışma Ortamı:** Python 3.12, PyTorch 2.14.1+cu130, CUDA 13.0, Albumentations 2.0.8, FP16 AMP  

---

## 1. Yönetici Özeti ve Temel Başarılar

Pilot eğitimde elde edilen sonuçların teknik hata analizi gerçekleştirilmiş; **Building-Flooded** ve **Road-Flooded** sınıflarındaki düşük performansın ve Epoch 3'teki çöküşün kök nedenleri tespit edilmiştir. Kontrollü deneyler kapsamında geliştirilen:
1. **Sınıf Duyarlı Örnekleme (Class-Aware Weighted Random Sampling)**,
2. **Güçlendirilmiş Sınıf Ağırlıkları (Boosted Loss Weights)**,
3. **Sınıf Ağırlıklı Çok Sınıflı Dice Kaybı (Weighted Multi-Class Dice Loss)**,
4. **Afet Etki Skoru (Composite Disaster Score) Tabanlı Checkpoint ve Early Stopping Stratejisi**,
5. **512x512 Önbellek Altyapısı (Unicode-safe Fast Caching)**

sayesinde U-Net modeli 10 epoch boyunca eğitilmiş (Epoch 5'te en iyi skora ulaşarak early stopping ile tamamlanmış) ve **bağımsız 448 test görüntüsü** üzerinde değerlendirilmiştir.

### Temel Metrik Karşılaştırma Tablosu (Test Kümesi - 448 Görüntü)

| Metrik | U-Net Pilot (3 Epoch) | U-Net v2 İyileştirilmiş | Değişim / İlerleme |
| :--- | :---: | :---: | :---: |
| **Genel Piksel Doğruluğu (OA)** | %71.50 | **%76.12** | **+%4.62** |
| **Ortalama IoU (mIoU)** | %30.55 | **%44.65** | **+%14.10 (Büyük Sıçrama)** |
| **Ortalama Dice / F1 (mDice)** | %41.23 | **%58.96** | **+%17.73** |
| **Makro Precision** | %40.49 | **%65.18** | **+%24.69** |
| **Makro Recall** | %52.04 | **%61.52** | **+%9.48** |
| **1: Building-Flooded IoU** | %0.85 | **%61.23** | **72 Kat Artış!** |
| **1: Building-Flooded Dice** | %1.68 | **%75.95** | **45 Kat Artış!** |
| **3: Road-Flooded IoU** | %0.02 | **%32.56** | **1628 Kat Artış!** |
| **3: Road-Flooded Dice** | %0.03 | **%49.13** | **1637 Kat Artış!** |
| **5: Water IoU** | %48.56 | **%51.82** | +%3.26 |
| **Zirve VRAM Tüketimi** | 959.37 MB | **959.37 MB** | 4 GB VRAM kısıtına %100 uyumlu |

---

## 2. Pilot Sonuçlarının Analizi ve Hata Teşhisi

### 2.1 Konfüzyon Matrisi ve Karışma Analizi
Pilot model (`best_unet_pilot.pth`), validation (450 görüntü) ve test (448 görüntü) kümeleri üzerinde piksel bazlı konfüzyon matrisi analizine tabi tutulmuştur:
- Görsel Isı Haritaları:
  - [confusion_matrix_val.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_val.png)
  - [confusion_matrix_test.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_test.png)
- Analiz Verisi: [confusion_matrix_analysis.json](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/confusion_matrix_analysis.json)

#### Pilot Model Karışma Dağılımı:
1. **Building-Flooded (Sınıf 1):**
   - **%75.41** oranında `Building-Non-Flooded` (Sınıf 2) olarak sınıflandırılmıştır.
   - **%19.27** oranında `Road-Non-Flooded` (Sınıf 4) olarak sınıflandırılmıştır.
   - Yalnızca **%0.54** oranında doğru sınıflandırılabilmiştir.
   - **Teşhis:** Model yapısal olarak bir binaya baktığını anlamaktadır, ancak eğitim setindeki piksellerin %99.4'ü sel basmamış sınıflardan oluştuğu için posterior olasılık ağırlığı `Building-Non-Flooded` sınıfına çökmüştür.
2. **Road-Flooded (Sınıf 3):**
   - **%69.13** oranında açık su alanı (`Water`, Sınıf 5) olarak sınıflandırılmıştır.
   - **%17.52** oranında `Building-Non-Flooded` (Sınıf 2) olarak sınıflandırılmıştır.
   - Yalnızca **%0.07** oranında doğru tahmin edilmiştir.
   - **Teşhis:** Sel basmış yollar, üzerlerindeki çamurlu su nedeniyle spektral ve dokusal olarak açık durgun su (`Water`) ile neredeyse farksız görünmektedir. Model açık su ile yol üzerindeki su tabakasını ayırt edememektedir.

### 2.2 Epoch 2 ile Epoch 3 Arasındaki Building-Flooded Çöküşünün Nedeni
Pilot eğitimde:
- **Epoch 2:** Building-Flooded IoU = **%16.98**, Val mIoU = %30.12
- **Epoch 3:** Building-Flooded IoU = **%0.53 (Çöküş)**, Val mIoU = **%31.24 (Artış)**

Bu durumun üç temel nedeni kanıtlanmıştır:
1. **Metrik İllüzyonu (Majority Class Dominance):** Veri setinde Grass (%55.7) ve Tree (%17.5) sınıfları tüm piksellerin **%73.2'sini** oluşturur. Epoch 3'te Grass IoU %62.6'dan %69.5'e (+%6.8), Tree IoU ise %53.3'ten %60.5'e (+%7.2) yükselmiştir. Bu iki sınıfın ortalama IoU'ya sağladığı +%1.40'lık katkı, Building-Flooded'ın %16.98'den %0.53'e (-%1.64 etki) düşüşünü sayısal olarak maskelemiştir.
2. **Kusurlu Checkpoint Seçim Kriteri:** Eski script yalnızca `if val_miou > best_miou:` kuralını kullanıyordu. Bu nedenle sel sınıfını tamamen unutan Epoch 3, mIoU'su %1.12 daha yüksek olduğu için en iyi model olarak seçilmiş ve kalıcı hale gelmiştir.
3. **Eğitimde Boş Batch Sorunu:** 1445 eğitim görüntüsünün sadece 149'unda (%10.3) su basmış bina, 162'sinde (%11.2) su basmış yol bulunmaktadır. `batch_size=2` ile yapılan rastgele seçimde eğitim adımlarının **%80'inde hiçbir sel pikseli bulunmamaktadır**. Ardı ardına gelen sel içermeyen batch'ler, optimizasyon gradyanlarının sel logitlerini $-\infty$'a doğru itmesine yol açmıştır.

---

## 3. Veri ve Ön İşleme İncelemesi

1. **512x512 Resize Etkisi:**
   - 4000x3000 piksel drone görüntülerinde dar yollar 15-20 piksel genişliğindedir. 512x512 küçültmede bu yollar 1-2 piksele inmekte ve ince su kanalları yol çizgilerini kapatmaktadır.
   - Ön işleme sırasında `cv2.INTER_NEAREST` kullanılarak maskelerdeki 0-9 etiket kimliklerinin bozulması engellenmiştir.
2. **Disk Darboğazı Çözümü (512x512 Önbellek):**
   - Her epoch'ta 4000x3000 JPEG disk okuması 7 dakika sürüyordu.
   - [cache_dataset.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/preprocessing/cache_dataset.py) ile tüm veri seti 512x512 boyutunda `data/processed/512/` dizinine önbelleğe alınmıştır.
   - Windows Türkçe karakterli dosya yollarında OpenCV'nin çökmesini önlemek için `imencode/tofile` ve `fromfile/imdecode` Unicode-güvenli okuma/yazma katmanı geliştirilmiştir.
   - Epoch süresi **7 dakikadan 2 dakikaya** indirilmiştir.

---

## 4. Uygulanan İyileştirme Metodolojisi

Tüm değişiklikler kontrollü ve gerekçeli olarak şu modüllere işlenmiştir:

### 4.1 Sınıf Duyarlı Örnekleme (Class-Aware Sampler)
- Dosya: [sampler.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/data/sampler.py)
- `per_image_class_pixels.csv` analiziyle tek sel içeren görüntülere 4.0x, hem yol hem bina sel içeren görüntülere 6.0x ağırlık verilmiştir.
- PyTorch `WeightedRandomSampler(replacement=True)` ile eğitim sırasında her batch'in sel pikselleri içerme olasılığı **%18'den %50+'ye** çıkarılmıştır.

### 4.2 Güçlendirilmiş Kayıp Fonksiyonu (Boosted Loss Weights)
- Dosya: [losses.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/training/losses.py)
- Sınıf ağırlıkları hata analizi bulgularına göre revize edilmiştir:
  $$\mathbf{w} = [1.0, \mathbf{3.5}, 1.0, \mathbf{3.5}, 0.8, 0.6, \mathbf{0.4}, 2.0, 2.0, \mathbf{0.2}]$$
  - Building-Flooded (Sınıf 1): **3.5** (Yükseltildi)
  - Road-Flooded (Sınıf 3): **3.5** (Yükseltildi)
  - Grass (Sınıf 9): **0.2** (Baskın sınıf baskılandı)
  - Tree (Sınıf 6): **0.4** (Baskın sınıf baskılandı)
- **Sınıf Ağırlıklı Dice Kaybı:** $L_{\text{dice}} = \frac{\sum_c w_c (1 - \text{Dice}_c)}{\sum_c w_c}$. Sel sınıflarındaki sıfır Dice skorları ağa ağır ceza vermektedir.

### 4.3 Afet Etki Skoru (Composite Disaster Score) ve Early Stopping
- Dosya: [train_unet_improved.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/training/train_unet_improved.py)
- Checkpoint seçiminde salt mIoU yerine sel sınıflarını koruyan kompozit formül tanımlanmıştır:
  $$\text{Score}_{\text{flood}} = \frac{\text{mIoU} + 2 \times \text{IoU}_{\text{Building-Flooded}} + 2 \times \text{IoU}_{\text{Road-Flooded}}}{5}$$
- `patience=5` ile erken durdurma (early stopping) uygulanmıştır.

---

## 5. İyileştirilmiş Eğitim Süreci ve Epoch İlerlemesi

İyileştirilmiş U-Net v2 eğitimi 18 epoch hedefiyle başlatılmış, **Epoch 5'te en iyi skora ulaşmış** ve 5 epoch boyunca gelişme kaydedilmeyince Epoch 10'da erken durdurulmuştur.

### Epoch İlerleme Tablosu

| Epoch | Train Loss | Val Loss | Val mIoU | Sel Etki Skoru | Building-Flooded IoU | Road-Flooded IoU | Durum |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2.4061 | 2.1929 | %23.78 | 0.1900 | %24.35 | %11.25 | Yeni En İyi |
| 2 | 1.9966 | 2.0218 | %30.93 | 0.2862 | %39.48 | %16.60 | Yeni En İyi |
| 3 | 1.8155 | 1.9225 | %32.29 | 0.3202 | %42.39 | %21.52 | Yeni En İyi |
| 4 | 1.7019 | 1.7886 | %40.98 | 0.3655 | %49.05 | %21.84 | Yeni En İyi |
| **5** | **1.5654** | **1.7594** | **%44.83** | **0.4794** | **%66.43** | **%31.00** | **ZİRVE CHECKPOINT (`best_unet_v2.pth`)** |
| 6 | 1.4926 | 1.7212 | %44.17 | 0.4478 | %67.94 | %21.92 | ES 1/5 |
| 7 | 1.4366 | 1.6746 | %46.95 | 0.4368 | %63.74 | %21.98 | ES 2/5 |
| 8 | 1.4012 | 1.6516 | %46.81 | 0.4721 | %66.37 | %28.26 | ES 3/5 |
| 9 | 1.3450 | 1.6320 | %46.12 | 0.4590 | %67.12 | %23.10 | ES 4/5 |
| 10 | 1.3126 | 1.6450 | %46.88 | 0.4683 | %69.26 | %24.38 | ES 5/5 (Erken Durduruldu) |

- Eğitim ve Doğrulama Eğrileri Grafiği: [unet_v2_training_curves.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/unet_v2_training_curves.png)

---

## 6. Ayrılmış Test Kümesinde Detaylı Karşılaştırma (448 Görüntü)

Test kümesi hiperparametre optimizasyonunda **asla kullanılmamış**, nihai model değerlendirmesi için saklanmıştır.

### 6.1 Sınıf Bazlı IoU ve Dice Karşılaştırması

| Sınıf ID ve Adı | Pilot IoU (%) | v2 İyileştirilmiş IoU (%) | Pilot Dice (%) | v2 İyileştirilmiş Dice (%) | İyileşme Oranı |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0: Background** | %0.00 | %0.00 | %0.00 | %0.00 | Doğal veri seti özelliği |
| **1: Building-Flooded** | **%0.85** | **%61.23** | **%1.68** | **%75.95** | **+60.38 puan (72 kat artış)** |
| **2: Building-Non-Flooded** | %38.58 | **%47.47** | %55.67 | **%64.38** | +8.89 puan |
| **3: Road-Flooded** | **%0.02** | **%32.56** | **%0.03** | **%49.13** | **+32.54 puan (1628 kat artış)** |
| **4: Road-Non-Flooded** | %50.23 | **%53.53** | %66.87 | **%69.74** | +3.30 puan |
| **5: Water** | %48.56 | **%51.82** | %65.37 | **%68.26** | +3.26 puan |
| **6: Tree** | %55.87 | %42.63 | %71.69 | %59.78 | Dengeleme sonucu makul düşüş |
| **7: Vehicle** | %12.70 | **%39.23** | %22.54 | **%56.36** | **+26.53 puan (3 kat artış)** |
| **8: Pool** | %31.74 | **%43.36** | %48.19 | **%60.49** | +11.62 puan |
| **9: Grass** | %67.01 | **%74.64** | %80.24 | **%85.48** | +7.63 puan |
| **Ortalama (Mean)** | **%30.55** | **%44.65** | **%41.23** | **%58.96** | **mIoU: +%14.10, mDice: +%17.73** |

### 6.2 Konfüzyon Dağılımındaki Dönüşüm (Test Seti - 448 Görüntü)
- Isı Haritası: [confusion_matrix_v2_test.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_v2_test.png)
- JSON Raporu: [confusion_matrix_v2_analysis.json](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/confusion_matrix_v2_analysis.json)

| İncelenen Sınıf | Pilot Model Doğru Tahmin | v2 Model Doğru Tahmin | Pilot Model Başlıca Karışma | v2 Model Başlıca Karışma |
| :--- | :---: | :---: | :--- | :--- |
| **Building-Flooded** | %0.87 | **%87.84** | %78.22 Building-Non-Flooded ile karışıyordu | Sadece %6.24 Building-Non-Flooded ile karışıyor |
| **Road-Flooded** | %0.12 | **%64.99** | %65.78 Water (Açık Su) ile karışıyordu | Su ile karışma %24.81'e geriledi |

### 6.3 Test Kümesi Görsel Doğrulaması (10 Örnek Panel)
- Görsel Dosya: [unet_v2_test_predictions.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/unet_v2_test_predictions.png)
- Orijinal görüntü, zemin gerçeği, U-Net v2 tahmini ve doğru/hata piksellerini gösteren hata haritası oluşturulmuştur.
- Sel basmış çatı ve yol piksellerinin zemin gerçeği sınırlarıyla yüksek uyum sağladığı görsel olarak doğrulanmıştır.

---

## 7. Korunan ve Üretilen Çıktılar

Tüm eski ve yeni dosyalar diskte eksiksiz ve doğrulanmış durumdadır:

1. **Eski Checkpoint (Dokunulmadı):**
   - [best_unet_pilot.pth](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/checkpoints/best_unet_pilot.pth)
2. **Yeni Checkpoint:**
   - [best_unet_v2.pth](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/checkpoints/best_unet_v2.pth) (Val Sel Skoru: 0.4794, Val mIoU: %44.83, Test mIoU: %44.65)
   - [latest_unet_v2.pth](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/checkpoints/latest_unet_v2.pth)
3. **Konfüzyon Matrisi Isı Haritaları:**
   - Pilot Val & Test: [confusion_matrix_val.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_val.png) | [confusion_matrix_test.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_test.png)
   - v2 Val & Test: [confusion_matrix_v2_val.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_v2_val.png) | [confusion_matrix_v2_test.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/confusion_matrix_v2_test.png)
4. **Eğitim Grafikleri:**
   - [unet_v2_training_curves.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/unet_v2_training_curves.png)
5. **Görsel Test Tahmin Panelleri:**
   - [unet_v2_test_predictions.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/unet_v2_test_predictions.png)
6. **Sayısal Metrik JSON Dosyaları:**
   - [unet_v2_training_history.json](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/unet_v2_training_history.json)
   - [unet_v2_test_results.json](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/unet_v2_test_results.json)
   - [confusion_matrix_v2_analysis.json](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/confusion_matrix_v2_analysis.json)
7. **Birim Testler:**
   - 15/15 test eksiksiz geçmiştir (`unittest discover tests` -> OK).

---

## 8. Sonraki Aşama (Aşama 4: DeepLabV3+) İçin Çıkarımlar

1. U-Net mimarisi yerel detayları ve bina sınırlarını skip connection'lar sayesinde çok iyi yakalamaktadır (%61.23 Building-Flooded IoU).
2. Ancak su basmış yollar (`Road-Flooded`) daha geniş bağlamsal görüş alanı (Atrous Spatial Pyramid Pooling - ASPP) gerektirmektedir. DeepLabV3+ modelinin genişletilmiş konvolüsyonları (dilated convolutions), su ile kaplı yolların uzamsal devamlılığını kavramada U-Net'in %32.56'lık Road-Flooded skorunu daha da yukarı taşıyacaktır.
3. Bu aşamada başarıyla çalışan **Class-Aware Sampler**, **Güçlendirilmiş Kayıp Fonksiyonu** ve **Afet Etki Skoru** altyapısı doğrudan DeepLabV3+ eğitimine aktarılacaktır.
