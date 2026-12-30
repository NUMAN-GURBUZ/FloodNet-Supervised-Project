# Aşama 5.1: Grid Analiz Motoru ve Sel Etki Skoru Geliştirme Raporu

**Proje Adı:** Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Aşama:** Aşama 5.1 — Izgara Analiz Motoru, Sel Etki Skoru ve Birim Testleri  
**Tarih:** 28 Kasım 2026  
**Durum:** Tamamlandı (12/12 Aşama Testi Geçti, 33/33 Proje Testi Geçti)  

---

## 1. Giriş ve Aşama Hedefleri

Aşama 5.0 mimari planı doğrultusunda, model çıktısı olan piksel tabanlı semantik segmentasyon maskelerinin bölgesel önceliklendirme göstergelerine dönüştürülmesini sağlayan temel motorlar geliştirilmiştir:
1. **Grid Analiz Motoru (`src/analysis/grid.py`):** Görüntü/maskeyi düzenli mekânsal ızgara hücrelerine böler, her hücre için piksel sınırlarını ve sınıf frekanslarını çıkarır.
2. **Sel Etki Skoru Hesaplayıcı (`src/analysis/impact_scorer.py`):** Su ve taşkın sınıflarının hücre bazlı oranlarını ağırlıklandırarak $[0.0, 1.0]$ aralığında normalize bir afet önceliklendirme skoru ve Düşük/Orta/Yüksek risk kategorizasyonu üretir.
3. **Birim Testleri (`tests/test_stage5_analysis.py`):** Uç durumlar, sınır değerler, bölünemeyen boyutlar ve veri uyumluluğunu denetleyen 12 kapsamlı test senaryosu.

---

## 2. Geliştirilen Modüller ve Teknik Özellikler

### 2.1 Sınıf ID Eşlemesi (`src/data/classes.py`)
Sınıf ID değerlerinin sihirli sayılar (magic numbers) olarak kodlanmasını önlemek amacıyla `src/data/classes.py` modülüne adlandırılmış sabitler eklenmiştir:
- `CLASS_BACKGROUND = 0`
- `CLASS_BUILDING_FLOODED = 1` (Kritik Afet Sınıfı)
- `CLASS_BUILDING_NON_FLOODED = 2`
- `CLASS_ROAD_FLOODED = 3` (Kritik Afet Sınıfı)
- `CLASS_ROAD_NON_FLOODED = 4`
- `CLASS_WATER = 5` (Kritik Afet Sınıfı)
- `CLASS_TREE = 6`, `CLASS_VEHICLE = 7`, `CLASS_POOL = 8`, `CLASS_GRASS = 9`

### 2.2 Grid Analiz Motoru (`src/analysis/grid.py`)
- **Desteklenen Grid Boyutları:** $4 \times 4$ (16 hücre), $8 \times 8$ (64 hücre), $16 \times 16$ (256 hücre) ve esnek pozitif tam sayı çiftleri ($rows, cols$).
- **Tam Bölünemeyen Boyutlar İçin Güvenli Sınır Hesabı:**
  Görüntü boyutunun ($H$ veya $W$) grid sayısına tam bölünemediği durumlarda (ör. $500 \times 500$ boyutun $16$'ya bölünmesi veya asal sayı boyutlar) `numpy.array_split` mantığı kullanılarak kalan pikseller hücreler arasında maksimum $\pm 1$ piksel farkla dengeli olarak paylaştırılır.
  $$\sum_{(r,c)} \text{CellPixelCount}(r, c) \equiv H \times W$$
  Hiçbir piksel atlanmaz, hiçbir piksel iki kez sayılmaz.
- **Vektörize Sayım:** Hücre içi sınıf frekansları `np.bincount` ile milisaniyeler seviyesinde hesaplanır.

### 2.3 Sel Etki Skoru ve Önceliklendirme Motoru (`src/analysis/impact_scorer.py`)
- **Formül:**
  $$\text{Impact Score} = 0.20 \times f_{\text{water}} + 0.45 \times f_{\text{bld\_flood}} + 0.35 \times f_{\text{road\_flood}}$$
- **Ağırlık Validasyonu (`ImpactWeights`):**
  - $w_1 = 0.20$ (Su kütlesi / taşkın alanı)
  - $w_2 = 0.45$ (İnsanların yaşadığı veya mahsur kaldığı su basmış binalar — en yüksek öncelik)
  - $w_3 = 0.35$ (Ulaşımı ve acil kurtarma koridorlarını kesen su basmış yollar)
  - $\sum w_i = 1.0$ şartı denetlenir ($| \text{toplam} - 1.0 | > 10^{-5}$ ise `ValueError` fırlatılır). Negatif ağırlıklara izin verilmez.
- **Risk / Öncelik Eşikleri (`ImpactThresholds`):**
  - **Düşük (Low):** $\text{Score} < 0.15$
  - **Orta (Medium):** $0.15 \le \text{Score} < 0.40$
  - **Yüksek (High):** $\text{Score} \ge 0.40$ (Acil müdahale bölgesi)
  - $0.0 \le \text{low\_threshold} \le \text{high\_threshold} \le 1.0$ aralığı zorunlu tutulur.

---

## 3. Veri Yapısı ve JSON Şeması

Analiz sonuçları hem programatik nesneler (`CellData`, `GridAnalysisResult`) hem de REST API ve arayüzler için doğrudan JSON olarak dışa aktarılabilir:

### 3.1 Tekil Hücre JSON Çıktısı (`CellData.to_dict()`)
```json
{
  "row": 3,
  "col": 4,
  "bounds": {
    "y_min": 192,
    "y_max": 256,
    "x_min": 256,
    "x_max": 320
  },
  "pixel_count": 4096,
  "water_count": 819,
  "water_fraction": 0.2,
  "building_flooded_count": 1433,
  "building_flooded_fraction": 0.35,
  "road_flooded_count": 1024,
  "road_flooded_fraction": 0.25,
  "impact_score": 0.285,
  "impact_category": "Medium",
  "class_counts": {
    "0": 0,
    "1": 1433,
    "2": 205,
    "3": 1024,
    "4": 0,
    "5": 819,
    "6": 409,
    "7": 0,
    "8": 0,
    "9": 206
  },
  "class_fractions": {
    "0": 0.0,
    "1": 0.35,
    "2": 0.05,
    "3": 0.25,
    "4": 0.0,
    "5": 0.2,
    "6": 0.1,
    "7": 0.0,
    "8": 0.0,
    "9": 0.05
  }
}
```

---

## 4. Birim Testleri ve Doğrulama Sonuçları

`tests/test_stage5_analysis.py` dosyası altında geliştirilen 12 test senaryosu ve projenin diğer testleri çalıştırılmıştır:

```bash
python -m unittest tests/test_stage5_analysis.py -v
```

### 4.1 Test Senaryoları Tablosu

| # | Test Fonksiyonu | Test Edilen Senaryo | Beklenen Çıktı | Sonuç |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `test_01_all_background_mask` | Tamamen Background olan maske | Su=0, Bina=0, Yol=0, Skor=0.0, Kategori="Low" | **BAŞARILI (OK)** |
| 2 | `test_02_all_water_mask` | Tamamen Water olan maske | Su=1.0, Skor=0.20, Kategori="Medium" | **BAŞARILI (OK)** |
| 3 | `test_03_all_building_flooded_mask` | Tamamen Building-Flooded maske | Bld=1.0, Skor=0.45, Kategori="High" | **BAŞARILI (OK)** |
| 4 | `test_04_all_road_flooded_mask` | Tamamen Road-Flooded maske | Road=1.0, Skor=0.35, Kategori="Medium" | **BAŞARILI (OK)** |
| 5 | `test_05_multiple_classes_mask` | Çok sınıflı simülasyon (%50 Su, %25 Bina, %25 Yol) | Skor=0.30000, Kategori="Medium" | **BAŞARILI (OK)** |
| 6 | `test_06_supported_grid_sizes` | 4x4, 8x8, 16x16 ızgara boyutları | Hücre sayıları: 16, 64, 256; Toplam piksel tam | **BAŞARILI (OK)** |
| 7 | `test_07_full_image_coverage_no_overlap` | Izgara örtüşme ve piksel boşluğu denetimi | Kapsama matrisi her piksel için tam 1 | **BAŞARILI (OK)** |
| 8 | `test_08_non_divisible_dimensions_support` | Bölünemeyen boyutlar (500x500, 513x513, 137x219) | Kalan pikseller hatasız paylaştırıldı | **BAŞARILI (OK)** |
| 9 | `test_09_invalid_grid_size` | Geçersiz boyutlar (0, negatif, boyuttan büyük) | `ValueError` fırlatıldı | **BAŞARILI (OK)** |
| 10 | `test_10_weights_validation` | Ağırlık toplamı $\ne 1.0$ veya negatif ağırlık | `ValueError` fırlatıldı | **BAŞARILI (OK)** |
| 11 | `test_11_risk_threshold_boundaries` | Sınır değerler (0.0, 0.15, 0.40, 1.0, low > high) | Eşik geçişleri ve hatalar tam doğrulandı | **BAŞARILI (OK)** |
| 12 | `test_12_ground_truth_and_pred_compatibility` | GT ve Tahmin tensörleri için ortak analiz ve JSON | Uyumlu matrisler ve geçerli JSON çıktıları | **BAŞARILI (OK)** |

### 4.2 Proje Geneli Regresyon Testi
Tüm proje test paketi (`tests/`) keşfedilerek çalıştırılmıştır:
- **Toplam Test:** 33 test (Aşama 1 Veri Kontrolü: 5, DeepLabV3+: 6, Ön İşleme: 6, Aşama 5.1 Grid/Scorer: 12, U-Net: 4).
- **Hata / Başarısızlık:** **0**
- **Süre:** 19.32 saniye
- **Sonuç:** **OK (Tüm 33 test başarıyla geçti).**

---

## 5. Bilinen Sınırlılıklar ve Bilimsel Açıklama

1. **Göreceli Önceliklendirme Doğası:**  
   Sel Etki Skoru (Impact Score), binaların statik yapısal hasarını, taşıyıcı kolon durumunu veya zemin sıvılaşmasını ölçmez. Yalnızca havadan çekilen hava fotoğraflarındaki su basmış çatı, yol ve açık su piksel yoğunluğuna dayalı **göreli bir aciliyet göstergesidir**.
2. **Çözünürlük ve Hücre Boyutu Etkisi:**  
   $4 \times 4$ ızgarada yerel bir binadaki su baskını geniş bir hücre alanı içinde seyrelebilirken, $16 \times 16$ ızgarada daha belirgin yüksek risk hücreleri oluşur. Karar vericilerin duruma göre ızgara çözünürlüğünü seçebilmesi sağlanmıştır.
3. **Mevcut Checkpoint ve Model Durumu:**  
   Bu aşamada hiçbir model ağırlığı değiştirilmemiş, hiçbir yeniden eğitim çalıştırılmamıştır.

---

## 6. Sonraki Adım (Aşama 5.2 Hazırlığı)

Aşama 5.1 başarıyla tamamlanmıştır. Bir sonraki adım olan **Aşama 5.2'de**:
- Tahmin maskeleri ile Ground Truth maskeleri arasındaki hücre bazlı MAE, RMSE ve Cohen's Kappa metriklerini hesaplayan `src/analysis/validation.py` modülü geliştirilecektir.
- U-Net v2 ile DeepLabV3+ modellerinin test kümesi üzerindeki bölgesel risk tespit başarıları karşılaştırılacaktır.
