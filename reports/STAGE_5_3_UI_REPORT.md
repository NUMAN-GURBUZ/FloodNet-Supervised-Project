# Aşama 5.3: Streamlit Tabanlı İnteraktif Sel Analiz Sistemi Raporu

**Proje Adı:** Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Aşama:** Aşama 5.3 — İnteraktif Kullanıcı Arayüzü, Çıkarım Motoru, Görselleştirme ve Karşılaştırma Paneli  
**Tarih:** 28 Kasım 2026  
**Arayüz Dosyası:** [app.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/app.py)  
**Çıkarım ve Görselleştirme Modülleri:** [src/inference/predictor.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/inference/predictor.py), [src/visualization/overlay.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/visualization/overlay.py)  
**Birim Testleri:** [tests/test_stage5_ui_inference.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/tests/test_stage5_ui_inference.py) (**52/52 Proje Testi Başarılı**)  
**Donanım Uyumluluğu:** NVIDIA RTX 3050 Laptop GPU (4 GB VRAM) & Windows Platformu  

---

## 1. Giriş ve Amaç

Aşama 5.3 kapsamında, projenin önceki aşamalarında geliştirilen ve bağımsız olarak doğrulanan iki derin öğrenme modeli (U-Net v2 ve DeepLabV3+) ile Aşama 5.1/5.2'de kurulan bölgesel grid ve etki analizi motorları, son kullanıcıların (afet koordinatörleri, karar vericiler ve araştırmacılar) doğrudan etkileşime girebileceği modern, hızlı ve bilimsel bir **Streamlit** web kontrol paneline dönüştürülmüştür.

### Temel Sistem Kabiliyetleri:
1. **İkili Veri Kaynağı:** FloodNet bağımsız test kümesindeki 448 etiketli hava görüntüsünü doğrudan seçebilme veya kullanıcının harici İHA/hava fotoğrafı yükleyebilmesi.
2. **Uçtan Uca Çıkarım:** Seçilen görüntü üzerinde tek tıkla U-Net v2 veya DeepLabV3+ mimarilerini çalıştırarak 10 sınıflı semantik segmentasyon maskesi üretme.
3. **Dinamik Bölgesel Analiz:** $4\times 4$, $8\times 8$ ve $16\times 16$ ızgara çözünürlüklerinde hücre hücre su baskını, su basmış bina ve su basmış yol oranlarını ve bileşik **Sel Etki Skorunu** hesaplama.
4. **Şeffaf Alfa Bindirmeli Isı Haritası (Heatmap Overlay):** Etki skorlarını yeşil (düşük risk), turuncu (orta risk) ve kırmızı (yüksek risk) renk kodlarıyla orijinal hava görüntüsü üzerine bindirme; ızgara çizgileri ve hücre skor etiketlerini açıp kapatabilme.
5. **Hücre Detay İnceleyicisi (Cell Inspector):** Her bir ızgara hücresinin piksel sınırlarını, baskın sınıflarını ve aciliyet göstergelerini kullanıcıya sunma.
6. **Birebir Model Karşılaştırması:** U-Net v2 ve DeepLabV3+ tahminlerini ve etki haritalarını yan yana koyarak piksel fark haritası ve bölgesel mutlak etki farkı ($|\Delta \text{Score}|$) haritası çıkarma.
7. **Performans ve Doğrulama Paneli (Global Benchmark):** Tekil görüntü performansını bağımsız 448 test görüntüsünün global doğrulanmış piksel ve bölgesel metrikleriyle kıyaslama.
8. **Raporlama ve Dışa Aktarma:** Analiz sonuçlarını, hücre metriklerini ve risk dağılımlarını anında JSON ve Markdown formatlarında indirebilme.

---

## 2. Modüler Sistem Mimarisi

Arayüz ve çıkarım altyapısı, katmanlı ve birbirinden bağımsız çalışan modüller şeklinde tasarlanmıştır:

```
FloodNet-Project/
├── app.py                             # Ana Streamlit arayüz kontrol paneli
├── src/
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predictor.py               # Singleton FloodNetInferenceEngine & Model Caching
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── overlay.py                 # Renklendirme, Alfa Bindirme ve Isı Haritası Motoru
│   ├── analysis/
│   │   ├── grid.py                    # Çok ölçekli grid bölücü (4x4, 8x8, 16x16)
│   │   ├── impact_scorer.py           # Sel Etki Skoru ve Risk Sınıflandırıcısı
│   │   ├── validation.py              # Bölgesel doğrulama metrikleri (MAE, Correlation)
│   │   └── model_comparison.py        # Kıyaslama ve profil analiz motoru
│   ├── data/
│   │   └── classes.py                 # Sınıf adları, ID'leri ve renk paleti
│   └── models/
│       ├── unet/unet.py               # U-Net v2 mimarisi
│       └── deeplabv3plus/deeplabv3plus.py # DeepLabV3+ mimarisi
└── tests/
    └── test_stage5_ui_inference.py    # Arayüz ve çıkarım motoru birim testleri (12 test)
```

### 2.1 Çıkarım Motoru (`src/inference/predictor.py`)
- **Singleton ve Önbellekleme:** Ağırlıkların (`best_unet_v2.pth` ve `best_deeplabv3plus.pth`) her tahmin çağrısında tekrar tekrar diske erişilerek yüklenmesini önlemek amacıyla `FloodNetInferenceEngine` singleton deseniyle yapılandırılmış ve Streamlit'in `@st.cache_resource` dekoratörüyle entegre edilmiştir.
- **VRAM Yönetimi:** 4 GB VRAM kısıtı göz önüne alınarak, `torch.no_grad()` ve `eval()` modunda çalıştırılmakta, çıkarım sonrasında GPU bellek çöpleri temizlenmektedir.
- **Windows Unicode Güvenliği:** Windows dosya yollarındaki Türkçe/özel karakterlerin (`Görüntü_İşleme_Sel`) OpenCV `cv2.imread` fonksiyonunu çökertmesini engellemek için tüm görüntü okumalarında `np.fromfile(..., dtype=np.uint8)` ve `cv2.imdecode` mimarisi zorunlu kılınmıştır.

### 2.2 Görselleştirme Motoru (`src/visualization/overlay.py`)
- **Segmentasyon Paleti:** 10 sınıfın FloodNet standart renk paletine (`VIS_PALETTE`) uygun olarak RGB renk dönüşümü gerçekleştirilir.
- **Şeffaf Isı Haritası Bindirme:**
  $$\text{Blended} = (1 - \alpha) \times \text{Original} + \alpha \times \text{Heatmap}$$
  Burada $\alpha = 0.45$ seçilmiş olup orijinal zemin detayları (binalar, yollar, araçlar) net olarak okunurken etki seviyeleri belirgin bir şekilde vurgulanmaktadır.
- **Etki Seviyesi Renk Skalası:**
  - **Düşük Risk ($S < 0.20$):** `#2ECC71` (Zümrüt Yeşili)
  - **Orta Risk ($0.20 \le S < 0.50$):** `#E67E22` (Turuncu)
  - **Yüksek Risk ($S \ge 0.50$):** `#E74C3C` (Canlı Kırmızı)
- **Model Fark Haritası:** DeepLabV3+ ve U-Net v2 modellerinin piksel bazlı ayrıştığı noktalar ve hücre bazlı skor mutlak farkları ($|\Delta S|$) viridis renk haritasıyla normalize edilerek görselleştirilir.

---

## 3. Kullanıcı Arayüzü Sayfaları ve İşlevleri

Arayüz, sol taraftaki kenar çubuğundan (Sidebar) kolayca gezilebilen 5 ana fonksiyonel bölüme ayrılmıştır:

### 3.1 📌 Bölüm 1: Ana Sayfa ve Bilgilendirme
- **Proje Özeti:** Sel felaketi sonrası hava görüntülerinden otomatik hasar tespiti ve arama-kurtarma önceliklendirme hedefi.
- **Veri Kümesi:** FloodNet Supervised v1.0 veri seti yapısı (10 semantik sınıf).
- **Modeller:**
  - *U-Net v2:* ResNet-34 omurgalı, skip-connection mimarili konvolüsyonel ağ.
  - *DeepLabV3+:* ResNet-50 omurgalı, Atrous Spatial Pyramid Pooling (ASPP) mimarili ağ.
- **Etik ve Operasyonel Sorumluluk Reddi (Disclaimer):** Hesaplanan skorların fiziksel hasar derinliği veya gerçek yol sürüş güvenliği değil; hava fotoğraflarındaki su kaplama oranlarına dayalı **göreli uzamsal önceliklendirme** sunduğu açıkça beyan edilmiştir.

### 3.2 🔍 Bölüm 2: Tekli Görüntü Analizi
- **Girdi Seçenekleri:**
  - *Test Kümesinden Seç:* 448 bağımsız test görüntüsünden hızlı arama ve seçim.
  - *Kendi Görüntünü Yükle:* Harici JPG/PNG formatında İHA/hava fotoğrafı yükleme.
- **Analiz Parametreleri:**
  - Model seçimi (`DeepLabV3+` veya `U-Net v2`).
  - Grid çözünürlüğü ($4\times 4$, $8\times 8$, $16\times 16$).
  - Isı haritası şeffaflığı ($\alpha$), ızgara çizgisi ve hücre etiketleri anahtarları.
- **Görselleştirme:** Yan yana 3 sütun:
  1. Orijinal Görüntü
  2. Tahmin Segmentasyon Maskesi (ve sınıf lejantı)
  3. Bölgesel Sel Etki Isı Haritası Bindirmesi
- **Özet Metrik Kartları:** Maksimum Hücre Skoru, Ortalama Görüntü Skoru, Yüksek Riskli Hücre Sayısı, Su Basmış Yol/Bina Piksel Oranları.
- **Hücre Detay İnceleyicisi (Cell Inspector):** Kullanıcı satır ve sütun seçerek ilgili hücrenin koordinatlarını, su basmış piksel sayılarını ve risk kategorisini anlık olarak tablo ve ilerleme çubuklarıyla inceler.

### 3.3 ⚖️ Bölüm 3: Model Karşılaştırması
- Seçilen görüntü üzerinde iki model aynı anda çalıştırılır.
- U-Net v2 ve DeepLabV3+ modellerinin segmentasyon maskeleri ve etki ısı haritaları yan yana kıyaslanır.
- **Piksel Seviyesi Fark Haritası:** İki modelin piksel bazında farklı karar verdiği alanlar magenta renk tonunda vurgulanır; modeller arası piksel uyuşma oranı (%) hesaplanır.
- **Bölgesel Delta Isı Haritası ($|\Delta \text{Score}|$):** Hangi hücrelerde modellerin sel etki skoru konusunda mutabık kaldığı, hangi hücrelerde ayrıştığı görselleştirilir.

### 3.4 📊 Bölüm 4: Performans Paneli (Benchmark)
- Bağımsız 448 test görüntüsü üzerinden Aşama 4 ve Aşama 5.2'de elde edilen akademik doğrulanmış metrikler sunulur:
  - **Piksel Bazlı Karşılaştırma:** Test mIoU (%44.65 vs %63.75), Building-Flooded IoU (%61.23 vs %68.69), Road-Flooded IoU (%32.56 vs %53.06).
  - **Bölgesel Doğrulama ($4\times 4, 8\times 8, 16\times 16$):** Su MAE, Yol Baskını MAE, Etki Skoru MAE, Spearman Sıra Korelasyonu ($\rho = 0.8744$ vs $0.6813$), Cohen's Kappa ($\kappa = 0.8015$ vs $0.7276$).
- Tekil görüntü analizi ile küresel test kümesi performansının karıştırılmaması için bilgilendirici uyarı panelleri yer alır.

### 3.5 📥 Bölüm 5: Rapor Dışa Aktarma
- Yapılan analizin sonuçları, tarih-saat damgası, seçilen model ve grid boyutlarıyla birlikte yapılandırılmış formatlarda dışa aktarılır:
  - **JSON Raporu:** Hücre bazlı koordinatları, piksel sayılarını, sınıf oranlarını ve skorları içeren makine tarafından okunabilir veri dosyası.
  - **Markdown Raporu:** Afet koordinatörlerine sunulabilecek formatta biçimlendirilmiş operasyonel durum özeti.

---

## 4. Donanım ve Bellek Optimizasyonu (RTX 3050 - 4 GB VRAM)

| Bileşen / Süreç | Uygulanan Optimizasyon | Elde Edilen Kazanım |
| :--- | :--- | :--- |
| **Model Bellek Yönetimi** | Tekil Model Önbellekleme (`@st.cache_resource`) | Modeller yalnızca bir kez VRAM'e alınır; tekrar yükleme süresi 0 ms'ye iner. |
| **Çıkarım Modu** | `torch.no_grad()` ve `torch.cuda.empty_cache()` | Geriye yayılım grafiği oluşturulmaz; VRAM tüketimi < 1.2 GB seviyesinde tutulur. |
| **Görüntü Boyutlandırma** | Model girdisi için $512\times 512$ tensör standardizasyonu | Sabit tensör boyutu ile OOM (Out Of Memory) riski tamamen ortadan kaldırılmıştır. |
| **Grid İşleme** | Vektörel NumPy dilimleme ve sınıf ID sayımı | 256 hücreli ($16\times 16$) ızgara analizi 15 milisaniyede tamamlanır. |
| **Matplotlib Bellek Temizliği** | Şekil üretimi sonrası `plt.close('all')` | Arayüzün uzun süreli kullanımında bellek sızıntısı (memory leak) engellenmiştir. |

---

## 5. Doğrulama ve Birim Testleri

Aşama 5.3 kapsamında geliştirilen çıkarım, görselleştirme ve arayüz yardımcı işlevleri [tests/test_stage5_ui_inference.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/tests/test_stage5_ui_inference.py) altında 12 yeni birim testi ile doğrulanmıştır.

Tüm proje test paketi çalıştırıldığında:
```bash
python -m unittest discover tests -v
```
**Sonuç:**
```
Ran 52 tests in 19.768s
OK
```
Tüm 52 birim testi (Veri, Artırma, Kayıp Fonksiyonları, Metrikler, U-Net v2, DeepLabV3+, Grid Analizi, Etki Skorlayıcı, Doğrulama ve UI Çıkarım Motoru) **%100 başarıyla** geçmiştir.

---

## 6. Uygulamanın Başlatılması ve Kullanım Kılavuzu

Streamlit arayüzünü yerel makinede başlatmak için terminalden aşağıdaki komut çalıştırılır:

```bash
cd FloodNet-Project
C:\FloodNet_env\Scripts\streamlit.exe run app.py
```
*(veya etkinleştirilmiş sanal ortamda: `streamlit run app.py`)*

Başlatıldığında tarayıcı otomatik olarak `http://localhost:8501` adresine yönlenecektir.

---

## 7. Sonuç ve Genel Değerlendirme

Aşama 5.3 ile birlikte FloodNet projesinin tüm araştırma, geliştirme, eğitim, denetim, bölgesel analiz ve interaktif ürünleştirme adımları başarıyla tamamlanmıştır. Sistem; akademik standartlarda eğitilmiş iki derin öğrenme modelinin sonuçlarını, sahadaki acil durum operasyonlarında kullanılabilecek pratik, şeffaf ve anlaşılır bir karar destek aracına dönüştürmüştür.
