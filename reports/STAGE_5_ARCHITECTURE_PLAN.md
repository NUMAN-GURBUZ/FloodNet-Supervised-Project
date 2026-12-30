# Aşama 5: Bölgesel Etki Analizi ve Karşılaştırmalı Arayüz Mimarisi ve Uygulama Planı

**Proje Adı:** Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Aşama:** Aşama 5.0 — Mimari Tasarım, Algoritmik Formülasyon ve Uygulama Planı  
**Tarih:** 28 Kasım 2026  
**Durum:** Tasarım ve Planlama (Kod Geliştirme Öncesi)  

---

## 1. Giriş ve Aşama Amacı

Projenin önceki aşamalarında FloodNet Supervised v1.0 veri seti üzerinde iki farklı semantik segmentasyon modeli geliştirilmiş, eğitilmiş ve bağımsız test kümesi üzerinde doğrulanmıştır:
- **U-Net v2:** Kompakt encoder-decoder mimarisi, 7.76M parametre, Test mIoU: **%44.65**, Sel Etki Skoru: **0.4645**.
- **DeepLabV3+:** ResNet-50 omurgalı ve Atrous Spatial Pyramid Pooling (ASPP) modüllü mimari, 40.35M parametre, Test mIoU: **%63.75**, Sel Etki Skoru: **0.6145**.

Aşama 5'in temel amacı; bu iki modelin ürettiği piksel düzeyindeki segmentasyon maskelerini afet müdahale ekiplerinin ve karar vericilerin hızlıca yorumlayabileceği **bölgesel bir etki önceliklendirme mekanizmasına** dönüştürmek, modeller arasındaki farkları bilimsel olarak kıyaslamak ve tüm bu yetenekleri sunan **etkileşimli bir kullanıcı arayüzü (UI)** geliştirmektir.

```mermaid
flowchart TD
    Img["Hava Görüntüsü [512x512]"] --> Pre["Ön İşleme & Normalizasyon"]
    Pre --> M1["U-Net v2 Inference"]
    Pre --> M2["DeepLabV3+ Inference"]
    
    M1 --> Mask1["U-Net Maskesi [512x512]"]
    M2 --> Mask2["DeepLabV3+ Maskesi [512x512]"]
    GT["Ground Truth Maskesi (Doğrulama için)"] --> GridEngine
    
    Mask1 --> GridEngine["Bölgesel Grid Analiz Motoru<br>(GxG Izgara Ayrımı & Piksel İstatistiği)"]
    Mask2 --> GridEngine
    
    GridEngine --> ScoreCalc["Sel Etki Skoru Hesaplama Motoru<br>(Su + Su Basmış Bina + Su Basmış Yol)"]
    
    ScoreCalc --> ValEngine["Bilimsel Doğrulama Modülü<br>(GT vs Pred: MAE, RMSE, Kappa, Cohen)"]
    ScoreCalc --> RiskMap["Etki Haritaları & Karşılaştırma<br>(Düşük / Orta / Yüksek Öncelik)"]
    
    RiskMap --> UI["Kullanıcı Arayüzü (Interactive UI)<br>Görüntü Seçimi, Grid İnceleme, Model Kıyaslama"]
    ValEngine --> UI
```

---

## 2. Mevcut Sistem ve Model Entegrasyonu İncelemesi (Görev 1)

Aşama 5 geliştirmesi sırasında mevcut çalışan kod tabanı ve checkpoint dosyaları kesinlikle değiştirilmeyecek, mevcut modüller salt-okunur olarak çağrılacaktır.

### 2.1 Model Mimarileri ve Checkpoint Yükleme
- **U-Net v2:**
  - Kod: `models/unet/unet.py` -> `build_unet(num_classes=10, in_channels=3, bilinear=True)`
  - Ağırlık: `results/checkpoints/best_unet_v2.pth` (51,931,347 bayt, SHA-256: `729AA2...`)
  - Çıkarım Belleği: ~310 MB VRAM (RTX 3050 üzerinde anlık)
- **DeepLabV3+:**
  - Kod: `models/deeplabv3/deeplabv3.py` -> `build_deeplabv3plus(num_classes=10, backbone='resnet50', pretrained=False, output_stride=16)`
  - Ağırlık: `results/checkpoints/best_deeplabv3plus.pth` (484,705,771 bayt, SHA-256: `566CEE...`, Epoch 11)
  - Çıkarım Belleği: ~416 MB VRAM (RTX 3050 üzerinde anlık)
- **Yükleme Prensibi:** Her iki model de `torch.load(..., map_location=device)` ile yüklenecek, `model.eval()` durumuna alınacak ve çıkarımlar `torch.no_grad()` bloğu içerisinde gerçekleştirilecektir.

### 2.2 Görüntü Ön İşleme ve Normalizasyon
- Görüntüler $512 \times 512$ uzamsal boyutta modele verilecektir.
- Normalizasyon: ImageNet standart ortalama ($\mu = [0.485, 0.456, 0.406]$) ve standart sapma ($\sigma = [0.229, 0.224, 0.225]$).
- Arayüzde orijinal görüntünün gösterimi için `src/preprocessing/augmentation.py` içerisindeki `denormalize_image` fonksiyonu kullanılacaktır.
- Segmentasyon maskesi çıktısı: `logits = model(x)` $\to$ `pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()` ile $[512, 512]$ boyutunda tamsayı matrise dönüştürülecektir.

### 2.3 Sınıf ID'leri ve Kritik Afet Sınıfları
`src/data/classes.py` modülündeki resmi FloodNet eşlemesi:
- `0_Background`: Zemin/arka plan (RGB: `(0, 0, 0)`)
- `1_Building-Flooded`: **Su basmış bina** (RGB: `(255, 0, 0)`) $\rightarrow$ **Kritik Afet Sınıfı**
- `2_Building-Non-Flooded`: Kuru bina (RGB: `(180, 120, 120)`)
- `3_Road-Flooded`: **Su basmış yol** (RGB: `(160, 150, 20)`) $\rightarrow$ **Kritik Afet Sınıfı**
- `4_Road-Non-Flooded`: Kuru yol (RGB: `(140, 140, 140)`)
- `5_Water`: **Doğal / taşkın su kütlesi** (RGB: `(61, 230, 250)`) $\rightarrow$ **Kritik Afet Sınıfı**
- `6_Tree`: Ağaç / bitki örtüsü (RGB: `(0, 82, 255)`)
- `7_Vehicle`: Araç (RGB: `(255, 0, 245)`)
- `8_Pool`: Yüzme havuzu (RGB: `(255, 235, 0)`)
- `9_Grass`: Çim / açık arazi (RGB: `(4, 250, 7)`)

---

## 3. Bölgesel Grid Analizi Tasarımı (Görev 2)

Afet yönetiminde geniş bir görüntünün tamamını tek bir skora indirgemek, lokal yıkımların ve acil müdahale gerektiren sokakların gözden kaçmasına neden olur. Bu nedenle görüntü mekânsal olarak $G \times G$ boyutunda hücrelere bölünür.

> [!IMPORTANT]
> **Coğrafi Olmayan Mekânsal Gösterim İlkesi:**  
> Tanımlanan hücreler gerçek dünya GPS koordinatlarını, kadastro sınırlarını veya harita servislerini temsil etmez. Bunlar hava fotoğrafı düzleminde göreli hesaplama ve görselleştirme alanlarıdır.

### 3.1 Izgara (Grid) Yapısı ve Ölçek Seçenekleri
Görüntü boyutu $H \times W = 512 \times 512$ pikseldir. Desteklenecek ızgara yapıları:

| Grid Tipi | Hücre Sayısı ($G \times G$) | Hücre Boyutu ($h \times w$) | Hücre Piksel Sayısı ($N_{\text{cell}}$) | Kullanım Amacı |
| :--- | :---: | :---: | :---: | :--- |
| **Makro Grid** | $4 \times 4 = 16$ | $128 \times 128$ | 16,384 | Genel sektör/bölge seviyesi tarama |
| **Standart Grid (Varsayılan)** | **$8 \times 8 = 64$** | **$64 \times 64$** | **4,096** | **Dengeli mahalle/ada seviyesi analiz** |
| **Mikro Grid** | $16 \times 16 = 256$ | $32 \times 32$ | 1,024 | Hassas sokak/bina kümesi analizi |

### 3.2 Hücre İstatistiklerinin Çıkarılması
Her bir $(r, c)$ hücresi için ($r \in [0, G-1]$, $c \in [0, G-1]$):
- Hücre sınırları:
  $$y_{\text{start}} = r \times h, \quad y_{\text{end}} = (r+1) \times h$$
  $$x_{\text{start}} = c \times w, \quad x_{\text{end}} = (c+1) \times w$$
- Hücre maskesi:
  $$\text{CellMask}_{r,c} = \text{Mask}[y_{\text{start}}:y_{\text{end}}, \, x_{\text{start}}:x_{\text{end}}]$$
- Sınıf bazlı piksel sayıları ($k \in \{0, \dots, 9\}$):
  $$N_k(r, c) = \sum_{y=1}^{h} \sum_{x=1}^{w} \mathbb{I}(\text{CellMask}_{r,c}(y, x) == k)$$
- Sınıf oranları (Fractions):
  $$f_k(r, c) = \frac{N_k(r, c)}{N_{\text{cell}}}, \quad \sum_{k=0}^{9} f_k(r, c) = 1.0$$
- Kritik afet bileşenleri:
  - $f_{\text{water}}(r, c) = f_5(r, c)$ (Su oranı)
  - $f_{\text{bld\_flood}}(r, c) = f_1(r, c)$ (Su basmış bina oranı)
  - $f_{\text{road\_flood}}(r, c) = f_3(r, c)$ (Su basmış yol oranı)
  - $f_{\text{bld\_dry}}(r, c) = f_2(r, c)$ (Kuru bina oranı)
  - $f_{\text{road\_dry}}(r, c) = f_4(r, c)$ (Kuru yol oranı)

---

## 4. Sel Etki Skoru (Impact Score) Formülasyonu ve Hassasiyet Analizi (Görev 3)

### 4.1 Matematiksel Formül
Her bir hücre için Sel Etki Skoru $\mathcal{S}(r, c) \in [0.0, 1.0]$ şu şekilde tanımlanır:

$$\mathcal{S}(r, c) = w_1 \times f_{\text{water}}(r, c) + w_2 \times f_{\text{bld\_flood}}(r, c) + w_3 \times f_{\text{road\_flood}}(r, c)$$

Burada $w_1, w_2, w_3 \ge 0$ ve $w_1 + w_2 + w_3 = 1.0$ (Normalizasyon şartı).

### 4.2 Ağırlık Profili Seçenekleri ve Gerekçeleri

Afet müdahalesinin amacına göre 3 farklı ağırlık profili desteklenecektir:

| Profil Adı | $w_1$ (Water) | $w_2$ (Bld-Flood) | $w_3$ (Road-Flood) | Mühendislik ve Operasyonel Gerekçe |
| :--- | :---: | :---: | :---: | :--- |
| **Profil 1: Arama-Kurtarma ve Can Güvenliği (Varsayılan Öneri)** | **0.20** | **0.45** | **0.35** | İnsanların mahsur kaldığı binalar en yüksek aciliyete sahiptir ($w_2=0.45$). Kurtarma ekiplerinin ulaşımını sağlayan/kesen yollar ikinci kritik faktördür ($w_3=0.35$). Doğal su kütlesi ise taşkın boyutunu temsil eder ($w_1=0.20$). |
| **Profil 2: Lojistik ve Ulaşım Tahliyesi Odaklı** | 0.15 | 0.35 | **0.50** | Afet sonrası insani yardım ve ambulans rotalarının açılması, tahliye koridorlarının belirlenmesi için su basmış yollar en büyük önceliği alır. |
| **Profil 3: Eşit Ağırlıklı (Objektif / Doğal Afet Dağılımı)** | 0.333 | 0.333 | 0.334 | Önsel (a priori) bir operasyonel kabule dayanmadan tüm su ve su basması sınıflarına eşit ağırlık veren nötr profil. |

### 4.3 Göreli Öncelik / Risk Seviyeleri (Eşik Değerleri)
Hücre etki skoru $\mathcal{S}(r, c)$ afet koordinatörlerinin hızla aksiyon alabilmesi için 3 kademeli renk koduna dönüştürülür:

```
[0.00 ---------------- 0.15 ---------------- 0.40 ---------------- 1.00]
       DÜŞÜK ETKİ                 ORTA ETKİ                 YÜKSEK ETKİ
    (Yeşil / Sarımtırak)          (Turuncu)                   (Kırmızı)
   Minimal sel etkisi,        Kısmi su baskını,          Yoğun su basmış bina
   tahliye aciliyeti yok.    ulaşım ve yapı riski var.   ve bloke olmuş yollar.
```

- **Düşük Etki (Low Impact):** $\mathcal{S} < 0.15$ $\rightarrow$ Yeşil / Şeffaf kaplama.
- **Orta Etki (Medium Impact):** $0.15 \le \mathcal{S} < 0.40$ $\rightarrow$ Turuncu kaplama.
- **Yüksek Etki (High Impact):** $\mathcal{S} \ge 0.40$ $\rightarrow$ Kırmızı kaplama (Acil öncelikli bölge).

### 4.4 Hassasiyet Analizi Yöntemi (Sensitivity Analysis)
Ağırlıkların ($w_1, w_2, w_3$) ve eşiklerin ($0.15, 0.40$) kararlılığını test etmek için:
1. $w_2$ (Bld-Flood) ve $w_3$ (Road-Flood) ağırlıkları $\pm %20$ oranında pertürbe edilir.
2. Tüm hücrelerin risk sıralaması çıkarılır ve sıralamalar arasındaki **Spearman Sıra Korelasyon Katsayısı ($\rho$)** hesaplanır.
3. Hücrelerin kategori geçişleri (Low $\leftrightarrow$ Medium $\leftrightarrow$ High) izlenir. Kararlılık katsayısı $\rho > 0.90$ seviyesinde olduğu doğrulanarak sistemin küçük ağırlık değişimlerine karşı aşırı hassas olmadığı garanti edilir.

> [!WARNING]
> **Etik ve Bilimsel Sorumluluk Beyanı:**  
> Sel Etki Skoru kesinlikle bir inşaat hasarı, yapısal çökme riski, can kaybı tahmini veya resmi seyrüsefer güvenliği ölçümü değildir. Bu metrik yalnızca havadan alınan görüntüdeki piksellerin semantik segmentasyonuna dayalı **göreli bir görsel önceliklendirme göstergesidir**.

---

## 5. Bilimsel Doğrulama Çerçevesi (Görev 4)

Bölgesel etki analizinin ne kadar güvenilir olduğunu akademik olarak kanıtlamak için, modelin tahmin ettiği hücre oranları ile zemin gerçeği (Ground Truth) maskesinden elde edilen oranlar bağımsız test kümesi (448 görüntü) üzerinde karşılaştırılacaktır.

```
       Model Tahmin Maskesi               Ground Truth Maskesi
     [r, c] Hücre Oranları:              [r, c] Hücre Oranları:
   f_water, f_bld, f_road              f_water, f_bld, f_road
           │                                      │
           └──────────────────┬───────────────────┘
                              ▼
                 Hata & Uyum Metrikleri:
         • Hücre Bazında Sınıf Oranı MAE & RMSE
         • Sel Etki Skoru MAE & Pearson/Spearman Korelasyonu
         • Kategori Matrisi & Cohen's Kappa Katsayısı
```

### 5.1 Değerlendirilecek Ölçümler ve Formülleri

$M$ toplam hücre sayısını ($M = \text{Görüntü Sayısı} \times G \times G$) temsil etmek üzere:

1. **Hücre Bazında Sınıf Oranı MAE (Mean Absolute Error):**
   $$\text{MAE}_k = \frac{1}{M} \sum_{i=1}^{M} |f_k^{\text{pred}}(i) - f_k^{\text{GT}}(i)|$$

2. **Hücre Bazında Sınıf Oranı RMSE (Root Mean Squared Error):**
   $$\text{RMSE}_k = \sqrt{\frac{1}{M} \sum_{i=1}^{M} (f_k^{\text{pred}}(i) - f_k^{\text{GT}}(i))^2}$$

3. **Etki Skoru Hata ve Korelasyon Ölçümleri:**
   $$\text{MAE}_{\text{impact}} = \frac{1}{M} \sum_{i=1}^{M} |\mathcal{S}^{\text{pred}}(i) - \mathcal{S}^{\text{GT}}(i)|$$
   - **Pearson Korelasyonu ($r$):** Tahmin skoru ile gerçek skor arasındaki doğrusal uyum.
   - **Spearman Sıra Korelasyonu ($\rho$):** Hücrelerin göreli risk sıralamasındaki uyumu.

4. **Kategori Uyumu (Categorical Agreement) ve Cohen's Kappa:**
   - 3x3 Konfüzyon Matrisi: $\text{Kategori}^{\text{pred}} \in \{\text{Low}, \text{Med}, \text{High}\}$ vs $\text{Kategori}^{\text{GT}} \in \{\text{Low}, \text{Med}, \text{High}\}$
   - **Kategori Doğruluğu (Category Accuracy):** Köşegen toplamı / Toplam hücre sayısı.
   - **Cohen's Kappa ($\kappa$):**
     $$\kappa = \frac{P_o - P_e}{1 - P_e}$$
     ($P_o$: Gözlenen kategori uyumu, $P_e$: Şans eseri beklenen kategori uyumu). $\kappa > 0.70$ olması "Güçlü Uyum", $\kappa > 0.80$ "Neredeyse Mükemmel Uyum" olarak değerlendirilir.

---

## 6. U-Net v2 ile DeepLabV3+ Karşılaştırmalı Analiz Mimarisi

Arayüzde iki model yalnızca tek tek değil, aynı anda yan yana karşılaştırmalı olarak da çalıştırılabilecektir:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       KARŞILAŞTIRMALI ANALİZ MOTORU                         │
├──────────────────────────────────────┬──────────────────────────────────────┤
│               U-Net v2               │             DeepLabV3+               │
├──────────────────────────────────────┼──────────────────────────────────────┤
│ • Segmentasyon Maskesi               │ • Segmentasyon Maskesi               │
│ • Hücre Bazlı Etki Isı Haritası      │ • Hücre Bazlı Etki Isı Haritası      │
│ • Tespit Edilen Yüksek Riskli Hücre  │ • Tespit Edilen Yüksek Riskli Hücre  │
│ • Çıkarım Süresi: ~12 ms             │ • Çıkarım Süresi: ~24 ms             │
├──────────────────────────────────────┴──────────────────────────────────────┤
│                         FARK HARİTASI (DELTA MAP)                            │
│  ΔS(r, c) = |S_DeepLab(r, c) - S_UNet(r, c)|                                │
│  Hangi modelin sel yollarını veya binaları daha hassas yakaladığının farkı  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Kullanıcı Arayüzü (UI) Mimarisi ve Teknoloji Seçimi (Görev 5)

### 7.1 Teknoloji Karşılaştırması ve Karar

| Teknoloji | Web / Masaüstü | Kurulum / Bağımlılık Durumu | Etkileşim ve Bileşenler | Karar |
| :--- | :---: | :---: | :---: | :---: |
| **Streamlit** | **Web (Tarayıcı)** | Tek komutla pip kurulabilir (`pip install streamlit`) | Çok sekmeli, interaktif slider, renkli metrik kartları, resim üzerinde şeffaf kaplama, grafikler, JSON/PDF dışa aktarma | **(Birincil Tercih)** Modern, esnek ve görsel açıdan zengin afet kontrol paneli |
| **Tkinter** | Masaüstü | Python içinde hazır (`tkinter: available`) | Standart masaüstü penceresi, Canvas üzerinde tıklanabilir grid hücreleri | **(Yedek / Çevrimdışı Tercih)** Harici paket kurulamayan kısıtlı ortamlar için tam uyumlu |
| **Gradio** | Web | Pip kurulumu gerekir | Form tabanlı, blok yapısı grid seçimi için Streamlit kadar esnek değil | Elendi |

**Uygulama Stratejisi:**  
Arayüz motoru **modüler bir backend** üzerine inşa edilecektir (`src/analysis/regional_analyzer.py`). Bu sayede hem birincil tercih olan modern **Streamlit Web Dashboard** (`app.py`), hem de istenirse çevrimdışı masaüstü **Tkinter GUI** (`gui.py`) aynı backend fonksiyonlarını çağırabilecektir.

### 7.2 Kullanıcı Akışı ve Arayüz Düzeni (Wireframe)

```
===================================================================================
 AFET GÖRÜNTÜ ANALİZİ VE BÖLGESEL ETKİ ÖNCELİKLENDİRME SİSTEMİ (FLOODNET)
===================================================================================
 [ Sol Panel: Kontroller ]            [ Ana Panel: Görselleştirme & Karşılaştırma ]
 -------------------------            ---------------------------------------------
 1. Görüntü Kaynağı:                  Sekmeler: [ Tekli Model Analizi ] [ Karşılaştırma ] [ Rapor ]
    (o) Test Kümesinden Seç           
    ( ) Yerel Görüntü Yükle           +-----------------------+ +-----------------------+
                                      |   Orijinal Görüntü    | |  Segmentasyon Maskesi  |
 2. Model Seçimi:                     |                       | |  (Lejant Renkli)      |
    [ DeepLabV3+ (Epoch 11) v ]       +-----------------------+ +-----------------------+
                                      +-----------------------+ +-----------------------+
 3. Grid Boyutu Ayarı:                | Bölgesel Etki Haritası| | Model Karşılaştırma / |
    Slider: [ 8x8 (64 Hücre) ]        | (Yeşil/Turuncu/Kırmızı| | Hata Haritası (Diff)  |
                                      +-----------------------+ +-----------------------+
 4. Öncelik Profili:                  
    [ Can Güvenliği / Arama v ]       Seçili Hücre Detay Paneli: Hücre (3, 4)
                                      -------------------------------------------------
 5. [ ANALİZİ BAŞLAT ]                Su Oranı: %18.4  | Su Basmış Bina: %34.2 | Su Basmış Yol: %21.0
                                      Sel Etki Skoru: 0.384  ==> DURUM: ORTA RİSK
 6. [ RAPORU DIŞA AKTAR (JSON/MD) ]
===================================================================================
```

---

## 8. Yeni Eklenecek Kod Modülleri ve Dizin Yapısı

Aşama 5 geliştirmesi kapsamında oluşturulacak yeni dosya ve modüller:

```
FloodNet-Project/
├── models/                     # (Mevcut kodlar - Dokunulmayacak)
│   ├── unet/unet.py
│   └── deeplabv3/deeplabv3.py
├── results/checkpoints/        # (Mevcut ağırlıklar - Dokunulmayacak)
│   ├── best_unet_v2.pth
│   └── best_deeplabv3plus.pth
├── src/
│   ├── analysis/               # [YENİ MODÜL DİZİNİ]
│   │   ├── __init__.py
│   │   ├── grid.py             # Maskeyi GxG hücrelere bölen ve piksel sayımı yapan motor
│   │   ├── impact_scorer.py    # Formül, ağırlık profilleri ve etki kategorizasyonu
│   │   ├── validation.py       # GT vs Pred MAE, RMSE, Pearson ve Cohen's Kappa hesaplayıcı
│   │   └── report_generator.py # Analiz özetini JSON ve Markdown raporu olarak derleyen modül
│   └── visualization/          # [YENİ GÖRSELLEŞTİRME MODÜLÜ]
│       ├── __init__.py
│       └── overlay.py          # Orijinal görüntü üzerine şeffaf grid ve risk kaplaması çizen modül
├── app.py                      # [YENİ] Streamlit Web Arayüzü Ana Giriş Noktası
├── tests/
│   └── test_stage5_analysis.py # [YENİ] Grid, Scorer ve Validation birim testleri
└── reports/
    └── STAGE_5_ARCHITECTURE_PLAN.md  # (Bu plan belgesi)
```

---

## 9. Aşama 5 Uygulama Adımları ve İş Paketleri (İş Sırası)

Aşama 5 geliştirmesi onay sonrasında aşağıdaki mantıksal sıra ile yürütülecektir:

### Adım 1: Grid ve Piksel Sayım Motorunun Geliştirilmesi (`src/analysis/grid.py`)
- Giriş: $[H, W]$ segmentasyon maskesi, grid boyutu $G$.
- Çıktı: $G \times G \times 10$ boyutunda sınıf frekans tensörü ve sınıf oranları tensörü.
- Tamamen vektörize NumPy matris işlemleri ile milisaniyeler seviyesinde çalışma.

### Adım 2: Sel Etki Skoru ve Risk Kategorizasyonu (`src/analysis/impact_scorer.py`)
- Formülün kodlanması, normalize ağırlıkların uygulanması.
- Düşük, Orta, Yüksek risk sınıflandırma matrisinin oluşturulması.
- Farklı profiller (Can Güvenliği, Lojistik, Eşit Ağırlıklı) için fonksiyonel arayüz.

### Adım 3: Bilimsel Doğrulama Motorunun Kodlanması (`src/analysis/validation.py`)
- Ground Truth maskesi ile Model Tahmin maskesinin hücre hücre karşılaştırılması.
- MAE, RMSE, Pearson korelasyonu ve Cohen's Kappa hesaplamaları.
- Test kümesindeki 448 görüntü için toplu metrik doğrulama betiği.

### Adım 4: Görselleştirme ve Şeffaf Kaplama Modülü (`src/visualization/overlay.py`)
- Orijinal görüntü üzerine OpenCV / PIL ile alfa kanalı üzerinden yarı şeffaf (alpha blending) risk renklendirmesi (Yeşil, Turuncu, Kırmızı).
- Hücre sınır çizgilerinin (grid overlay) çizilmesi ve tıklanabilir koordinat dönüşümü.

### Adım 5: Birim Testlerin Yazılması ve Doğrulanması (`tests/test_stage5_analysis.py`)
- Grid hücrelerinin toplam piksel sayısının orijinal görüntü piksel sayısına ($512 \times 512 = 262,144$) eşit olduğunun testi.
- Sentetik bilinen maskelerle (örn. tamamı su, tamamı bina) etki skorunun doğru hesaplandığının doğrulanması.
- Cohen's Kappa ve MAE hesaplama fonksiyonlarının doğrulanması.

### Adım 6: Etkileşimli Arayüzün (UI) Geliştirilmesi (`app.py`)
- Streamlit tabanlı kullanıcı arayüzü kodunun yazılması.
- U-Net v2 ve DeepLabV3+ modellerinin entegrasyonu.
- Tekli model inceleme, yan yana model kıyaslama, hücre detay kartları ve rapor dışa aktarma düğmelerinin tamamlanması.

---

## 10. Risk Yönetimi, Kısıtlar ve Güvenlik Tedbirleri

1. **Donanım ve VRAM Kısıtı (RTX 3050 4 GB):**
   - Çıkarım sırasında aynı anda iki model bellekte tutulurken VRAM tüketimi $\sim 750\text{ MB}$ seviyesinde kalacaktır. Bu değer 4 GB VRAM sınırının çok altında olup tamamen güvenlidir.
2. **Model ve Veri Bütünlüğü Koruması:**
   - `best_unet_v2.pth` ve `best_deeplabv3plus.pth` dosyaları salt-okunur modda açılacaktır. Hiçbir eğitim veya ağırlık güncellemesi yapılmayacaktır.
3. **Akademik / Bilimsel Kural:**
   - Test sonuçlarına bakılarak etki formülü ağırlıkları veya eşikleri aşırı uyarlanmayacak (overfitting engellenecektir). Raporlanan tüm metrikler önceden belirlenmiş parametrelerle hesaplanacaktır.
4. **Gerçek Dünya Güvenlik Notu:**
   - Arayüzün başlığında ve üretilen tüm raporlarda, bu sistemin görüntü analizine dayalı deneysel bir karar destek aracı olduğu, resmi acil afet yönetim planlarının yerine geçmeyeceği açık bir uyarı metni ile belirtilecektir.

---

## 11. Sonuç ve Onay Beklentisi

Aşama 5.0 mimari ve uygulama planı; mevcut U-Net v2 ve DeepLabV3+ modellerinin korunmasını, sağlam bir bölgesel ızgara matematiğini, akademik doğrulama metriklerini ve zengin bir kullanıcı arayüzünü kapsayacak şekilde eksiksiz olarak tanımlanmıştır.

**Bu aşamada çalışma kurallarına uygun olarak hiçbir model kodu değiştirilmemiş ve henüz uygulama koduna başlanmamıştır.**

Planın incelenip onaylanmasının ardından Adım 1'den itibaren kodlama sürecine geçilecektir.
