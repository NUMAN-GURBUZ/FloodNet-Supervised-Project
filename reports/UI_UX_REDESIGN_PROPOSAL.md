# FloodNet Projesi — Profesyonel UI/UX Yeniden Tasarım Raporu ve Mimari Teklif

**Proje Adı:** Derin Öğrenme Tabanlı Sel Sonrası Hava Görüntüsü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Doküman:** UI/UX Yeniden Tasarım ve Kullanıcı Deneyimi Dönüşüm Raporu  
**Tarih:** 29 Kasım 2026  
**Durum:** Tasarım Teklifi (Onay Bekliyor — Kod Değişikliği Yapılmadı)  
**Hedef Kitle:** Afet Koordinatörleri, İHA/Hava Görüntüsü Analistleri, Karar Vericiler ve Akademik Araştırmacılar  

---

## 1. Projenin Kullanım Senaryosu ve Kullanıcı İhtiyaçları

### 1.1 Temel Kullanım Senaryosu (Use-Case Persona)
Bir sel afeti (örneğin Harvey Kasırgası sonrası) meydana geldiğinde, İHA'lar veya keşif uçakları yüksek çözünürlüklü hava fotoğrafları çeker. Bu fotoğraflar sahada veya kriz merkezinde görev yapan **Afet Operasyon Koordinatörü** ve **Uzaktan Algılama Analisti** tarafından incelenir.

Kullanıcının temel hedefi şunlardır:
1. Birkaç saniye içinde görüntüyü sisteme yüklemek veya bağımsız test havuzundan ilgili bölgeyi seçmek.
2. Derin öğrenme modelini (DeepLabV3+ veya U-Net v2) çalıştırarak su kütlelerini, su basmış binaları ve su basmış yolları otomatik olarak tespit etmek.
3. Geniş görüntüyü düzenli mekânsal ızgaralara ($4\times 4, 8\times 8, 16\times 16$) bölerek **hangi hücrenin en yüksek aciliyete sahip olduğunu (Sel Etki Skoru $\ge 0.40$) anında görmek**.
4. Hangi yolların kapandığını ve hangi bina öbeklerinin mahsur kaldığını büyük ve net görüntüler üzerinde incelemek.
5. Gerekirse iki modelin sonuçlarını karşılaştırarak yapay zekanın kararına olan güveni test etmek.
6. Sahadaki kurtarma ve tahliye ekiplerine iletilmek üzere tek tıkla standart bir afet durum raporu (PDF/Markdown/JSON) indirmek.

### 1.2 Temel Kullanıcı İhtiyaçları
- **Büyük ve Net Görsel Alan:** Hava fotoğraflarındaki su basmış yollar ve araçlar piksel düzeyinde incedir. Görüntülerin sıkışık, küçük sütunlarda kaybolmaması gerekir.
- **Sürtünmesiz (Zero-Friction) İş Akışı:** Görüntü seçimi $\rightarrow$ Model Çıkarımı $\rightarrow$ Isı Haritası $\rightarrow$ Hücre Dökümü $\rightarrow$ Rapor İndirme adımları sayfa değiştirmeden, aynı çalışma alanında doğal bir akışla gerçekleşmelidir.
- **Akıllı Öncelik Kuyruğu (Critical Cell Priority Queue):** Kullanıcı satır/sütun koordinatlarını tahmin ederek aramak yerine; sistem otomatik olarak *en yüksek riskli ilk 5 hücreyi* bir öncelik listesi olarak sunmalıdır.
- **Göz Yormayan ve Odak Sağlayan Görsel Dil:** Afet durumlarında saatlerce ekran başında çalışan analistler için yüksek kontrastlı, açık ve parlamayan profesyonel bir karanlık/arduvaz (slate) renk düzeni esastır.

---

## 2. Mevcut Arayüzün Sorunları ve Kullanılabilirlik Açıkları

Mevcut [app.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/app.py) arayüzü fonksiyonel olarak çalışsa da, profesyonel bir karar destek sisteminden beklenen ergonomi ve modernlikten uzaktır:

```
[MEVCUT PARÇALI MİMARİ — YÜKSEK SÜRTÜNME]
Sidebar (5 Radio Butonu):
  ├── 📌 Ana Sayfa
  ├── 🔍 Tekli Analiz  ──(Model Karşılaştır?)──> ⚖️ Karşılaştırma Sayfası (Görüntüyü Yeniden Seç!)
  ├── ⚖️ Karşılaştırma ──(Rapor İndir?)────────> 📥 Rapor Sayfası (Görüntüyü Yeniden Seç, Baştan Koş!)
  ├── 📊 Performans (Benchmark)
  └── 📥 Rapor Dışa Aktarma
```

### Belirlenen Kritik Sorunlar:
1. **Parçalanmış Sayfa Yapısı (Context Switching):**
   - Kullanıcı tekli analiz yaparken iki modeli kıyaslamak istediğinde "Model Karşılaştırması" sayfasına geçmek zorundadır. Bu geçişte görüntü seçimi oturum hafızasında (Session State) kaybolmakta ve kullanıcı aynı görüntüyü tekrar aramak zorunda kalmaktadır.
   - Rapor indirmek için "Rapor Dışa Aktarma" adlı ayrı bir sayfaya gidilmesi, orada aynı modelin baştan çalıştırılması gerekmektedir.
2. **Görsel Alanın Yetersizliği (3-Column Cramping):**
   - Tekli analiz ekranında Orijinal Görüntü, Maske ve Isı Haritası 3 eşit dar sütuna (`col1, col2, col3`) bölünmüştür. 1080p ekranda her görüntü yaklaşık 300-350 piksel genişliğe sıkışmaktadır. Bu boyutta su basmış binalar veya ince yol şeritleri ayırt edilememektedir.
3. **Kullanışsız Hücre İnceleyicisi (Clunky Cell Inspector):**
   - Kullanıcının hücre detayını görmek için `st.number_input` kutularına manuel olarak Satır: 2, Sütun: 3 yazması gerekmektedir. Kullanıcı görüntü üzerindeki hangi hücrenin hangi indeks olduğunu zihninde eşleştirmek zorunda bırakılmaktadır.
4. **Sidebar Kalabalığı ve Hiyerarşi Bozukluğu:**
   - Navigasyon, test görüntüsü seçimi, harici yükleme, grid boyutu, 5 farklı ağırlık profili, eşik kaydırıcıları ve görünüm anahtarları tek bir dikey kenar çubuğuna yığılmıştır. Kullanıcı ekranı sürekli aşağı yukarı kaydırmak zorundadır.
5. **Standart/Amatör Görsel Tasarım:**
   - Standart Streamlit beyaz arka planı, açık gri kutular ve temel mavi vurgular kullanılmıştır. NASA Earth Observatory, Sentinel Hub veya ArcGIS Pro gibi modern uzaktan algılama araçlarının sunduğu kurumsal ve otoriter görsel ciddiyet bulunmamaktadır.
6. **Harici Görüntü Boyut Tutarsızlığı:**
   - Harici yüklenen büyük bir görüntü orijinal en-boy oranıyla gösterilirken, yanında 512x512 maske gösterilmekte ve paneller arasında görsel asimetri oluşmaktadır.

---

## 3. Önerilen Tasarım Yaklaşımı: "Afet Analiz İstasyonu" (Disaster Analytics Studio)

Önerilen yeni tasarım, parçalı web sayfaları mantığını terk ederek **"Tek Ekranlı, Çok Katmanlı Profesyonel Analiz İstasyonu" (Unified Analytical Studio)** konseptini benimser.

```
+---------------------------------------------------------------------------------------------------+
|  🌊 FLOODNET AERIAL STUDIO  |  [🛰️ Afet Analiz İstasyonu]  [📊 Benchmark & Doğrulama]  [📖 Rehber]  |
+---------------------------------------------------------------------------------------------------+
| ⚙️ PARAMETRELER (Çekmece) |  [Görüntü Seçimi / Yükleme]  |  Model: [DeepLabV3+ ▼]  |  [⚡ Hızlı Rapor] |
+---------------------------+-----------------------------------------------------------------------+
|  IZGARA & ÖNCELİK AYARI   |  +---------------------------------+  +---------------------------------+  |
|  • Grid: [8x8 ▼]          |  |                                 |  |                                 |  |
|  • Profil: [Arama-Kurtarma|  |       ORİJİNAL HAVA FOTOĞRAFI   |  |     BÖLGESEL ETKİ HARİTASI      |  |
|  • Eşik: 0.15 - 0.40      |  |           (Geniş Panel)         |  |         (Şeffaf Isı Haritası)   |  |
|                           |  |                                 |  |                                 |  |
|  GÖRSEL KATMANLAR         |  +---------------------------------+  +---------------------------------+  |
|  [x] Izgara Çizgileri     |  Görünüm Modu: (o) Orijinal+Etki  ( ) Segmentasyon  ( ) Model Kıyaslama       |
|  [x] Skor Etiketleri      +-----------------------------------------------------------------------+
|  [x] Kritik Hücre Vurgusu |  🚨 KRİTİK HÜCRE KUYRUĞU (Hücre 2,4: Skor 0.62 | Hücre 5,1: Skor 0.54 ...)    |
|                           |  📊 HÜCRE TELEMETRİ KARTI: Su: %34 | Bina Baskını: %48 | Yol Baskını: %18     |
+---------------------------------------------------------------------------------------------------+
```

### Temel Tasarım İlkeleri:
1. **İki Büyük Odak Paneli (Dual Large Canvas):** 3 dar sütun yerine, yan yana 2 geniş odak paneli. Kullanıcı tek tıkla görünüm modunu değiştirebilir:
   - *Mod A (Varsayılan):* Orijinal Görüntü $\leftrightarrow$ Şeffaf Bölgesel Etki Isı Haritası
   - *Mod B (Segmentasyon):* Orijinal Görüntü $\leftrightarrow$ 10 Sınıflı Renkli Segmentasyon Maskesi
   - *Mod C (Karşılaştırma):* U-Net v2 Maskesi $\leftrightarrow$ DeepLabV3+ Maskesi ve Fark Katmanı
2. **Otomatik Kritik Öncelik Kuyruğu (Critical Hazard Leaderboard):** Görüntü analiz edildiğinde, sistem en yüksek etki skoruna sahip ilk 5 hücreyi afişe eder. Kullanıcı bu listeye tıkladığında ilgili hücre harita üzerinde parlar ve detay kartı otomatik açılır.
3. **Akordeon/Çekmece Tarzı Gizlenebilir Kontroller (Collapsible Inspector Drawer):** Analiz ayarları sidebar'da gizlenebilir çekmece (drawer) mantığıyla tutulur; ekran alanı %100 oranında görüntülere bırakılır.
4. **Bağlamsal Raporlama (In-Context Export):** Sayfa değiştirmeden, analiz edilen görüntünün altındaki tek bir butonla PDF/Markdown/JSON raporu anında indirilir.

---

## 4. Bu Yaklaşımı Neden Seçtiğimizin Gerekçeleri

| Kriter | Neden Bu Yaklaşım? | Sağlanan Fayda |
| :--- | :--- | :--- |
| **Bilişsel Yükün Azaltılması** | Kullanıcı karar verirken sayfa değiştirmek zorunda kalmaz. Tüm girdiler ve çıktılar aynı görsel bağlamda sunulur. | Afet anında karar alma süresi %60 kısalır. |
| **Görsel Analiz Hassasiyeti** | İki geniş panel yaklaşımı, hava fotoğraflarındaki piksel detaylarının (araçlar, yol şeritleri, bina sınırları) net incelenmesini sağlar. | Yanlış tespit riski en aza iner. |
| **Doğal İş Akışı (Flow State)** | Görüntü Seç $\rightarrow$ İncele $\rightarrow$ Kritik Hücreye Odaklan $\rightarrow$ Rapor Al döngüsü kesintisiz bir çizgi üzerinde akar. | Sıfır kafa karışıklığı ve sezgisel kullanım. |
| **Bilimsel Otorite ve Güven** | Koyu arduvaz arayüz, profesyonel GIS/İHA yazılımlarının standart estetiğini sunarak projenin akademik ağırlığını yansıtır. | Rapor ve arayüz sunumlarında yüksek itibar. |

---

## 5. Alternatif Tasarım Yaklaşımları ve Neden Tercih Edilmediği

### Alternatif 1: Klasik Çok Sayfalı Streamlit Yapısı (`st.navigation` veya `pages/`)
- *Neden Reddedildi?* Çok sayfalı yapıda her sayfa geçişi uygulamanın yeniden çalışmasına (re-run) ve durum (state) kaybına yol açar. Kullanıcı her sayfada görüntüyü yeniden seçmek zorunda kalır; bu durum afet koordinasyonu gibi acil bir senaryoda kabul edilemez bir zaman kaybıdır.

### Alternatif 2: Tek Sütunlu Aşağıya Doğru Kayan (Long-Scroll Single-Page) Yapı
- *Neden Reddedildi?* Tüm grafiklerin, modellerin ve tabloların alt alta dizildiği uzun bir sayfa, kullanıcının yüzlerce satır boyunca kaydırma yapmasına yol açar. Orijinal görüntü ile etki haritası aynı anda ekranda görülemez hale gelir.

### Alternatif 3: Harita Tabanlı Tam GIS Arayüzü (Folium / Leaflet / PyDeck)
- *Neden Reddedildi?* Projenin açık bir bilimsel kısıtı vardır: FloodNet görüntüleri yerel piksel koordinatlarıdır, gerçek dünya GPS koordinatları içermez. Gerçek dünya haritası bileşeni kullanmak, kullanıcıda sahte bir coğrafi doğruluk izlenimi yaratır ve bilimsel etik sınırları ihlal eder.

---

## 6. Sayfa ve Navigasyon Mimarisi

Uygulama, karmaşık 5 sayfa yerine amaca yönelik **3 net sekmeli üst navigasyon (Top Navigation Bar)** ile yapılandırılacaktır:

```
[ÜST NAVİGASYON BARI]
├── 🛰️ 1. AFET ANALİZ İSTASYONU (Ana Çalışma Alanı — Günlük Operasyonun %90'ı)
│     ├── Üst Kontrol Barı: Görüntü Seçici (Test / Harici) + Model Seçici + Görünüm Modu Switcher
│     ├── Ana Görsel Çalışma Alanı: 2 Geniş Karşılaştırma Tuvali (Dual Canvas)
│     ├── Öncelik ve Telemetri Şeridi: Kritik Hücre Sıralaması + Hücre Detay Göstergesi
│     └── Hızlı Eylemler: Tek Tıkla Rapor İndir (JSON / Markdown) + Zemin Gerçeği Doğrulama
│
├── 📊 2. BİLİMSEL BENCHMARK & DOĞRULAMA (Akademik Kıyaslama Laboratuvarı)
│     ├── 448 Test Görüntüsü Küresel Metrikleri (Overall Acc, mIoU, Per-Class IoU Tablosu)
│     ├── Bölgesel Hata Analizi (4x4, 8x8, 16x16 Izgaralarda MAE, Kappa, Spearman Değerleri)
│     ├── Ağırlık Profil Hassasiyet Analizi Matrisi
│     └── Yüksek Çözünürlüklü Grafik Paneli (`regional_model_comparison.png`)
│
└── 📖 3. METODOLOJİ VE SİSTEM REHBERİ (Dokümantasyon & Şeffaflık)
      ├── FloodNet Veri Kümesi Yapısı ve 10 Semantik Sınıfın Hiyerarşisi
      ├── U-Net v2 vs DeepLabV3+ Mimari Diyagramları
      ├── Sel Etki Skoru Matematiksel Formülasyonu ve Ağırlık Profillerinin Anlamı
      └── Yasal ve Etik Sorumluluk Reddi Beyanı (Disclaimer)
```

---

## 7. Ekranların Ayrıntılı Yerleşim Tasarımı (Wireframes)

### 7.1 Ekran 1: Afet Analiz İstasyonu (Analysis Studio)

```
+---------------------------------------------------------------------------------------------------+
| 🌊 FLOODNET AERIAL STUDIO                                       [🛰️ Analiz] [📊 Benchmark] [📖 Rehber] |
+---------------------------------------------------------------------------------------------------+
| 📁 Girdi: [10163 - Kentsel Ağır Sel ▼]   🤖 Model: [DeepLabV3+ (Önerilen) ▼]   🎛️ Görünüm: [Etki Haritası ▼] |
+---------------------------------------------------------------------------------------------------+
|  +---------------------------------------------+  +---------------------------------------------+  |
|  | PANEL 1: ORİJİNAL HAVA GÖRÜNTÜSÜ            |  | PANEL 2: BÖLGESEL SEL ETKİ HARİTASI         |  |
|  | [512x512 Yüksek Çözünürlüklü Hava Fotoğrafı] |  | [Alfa Bindirmeli Isı Haritası + Izgara]     |  |
|  |                                             |  | (Kırmızı=Yüksek, Turuncu=Orta, Yeşil=Düşük) |  |
|  |                                             |  |                                             |  |
|  +---------------------------------------------+  +---------------------------------------------+  |
|   Görünüm Seçenekleri: [x] Izgara Çizgileri  [x] Skor Etiketleri  | Saydamlık: [======|===] 0.45       |
+---------------------------------------------------------------------------------------------------+
| 🚨 EN KRİTİK HÜCRELER SIRALAMASI (Öncelik Kuyruğu):                                                |
|  [Hücre (2,4) - Skor: 0.620 🔴]  [Hücre (3,4) - Skor: 0.540 🔴]  [Hücre (1,2) - Skor: 0.380 🟠]    |
+---------------------------------------------------------------------------------------------------+
| 🔬 SEÇİLİ HÜCRE BİLGİ KARTI: Hücre (2, 4) — YÜKSEK ÖNCELİK (ACİL ARAMA-KURTARMA)                  |
|  • Piksel Koordinatları: Y: [128:192], X: [256:320]  | Toplam: 4,096 Piksel                        |
|  • Su Kütlesi: %34.2 (1,401 px)  |  Su Basmış Bina: %48.5 (1,986 px)  |  Su Basmış Yol: %17.3 (709 px)  |
+---------------------------------------------------------------------------------------------------+
| 🎯 MODEL VE VERİ DOĞRULAMA (Akordeon):                                                           |
|  [>] Bu Test Görüntüsü İçin Ground Truth Karşılaştırması ve Piksel Hata Haritası                  |
+---------------------------------------------------------------------------------------------------+
| 📥 DIŞA AKTAR: [💾 JSON Raporu İndir]  [📄 Markdown Raporu İndir]  [🖼️ Analiz Görselini Kaydet]      |
+---------------------------------------------------------------------------------------------------+
```

### 7.2 Ekran 2: Bilimsel Benchmark ve Doğrulama Laboratuvarı

```
+---------------------------------------------------------------------------------------------------+
| 📊 KÜRESEL MODEL BENCHMARK VE DOĞRULAMA LABORATUVARI                                              |
| ℹ️ Bu paneldeki tüm değerler FloodNet 448 bağımsız test görüntüsü üzerinde bilimsel olarak ölçülmüştür. |
+---------------------------------------------------------------------------------------------------+
| ÖZET KARTLAR:                                                                                     |
| [ DeepLabV3+ mIoU: %63.75 ]   [ U-Net v2 mIoU: %44.65 ]   [ Spearman Sıra Uyumu: 0.8744 ]        |
| [ Road-Flood IoU: %53.06 ]    [ Cohen's Kappa: 0.8015 ]   [ Kategori Doğruluğu: %94.86 ]         |
+---------------------------------------------------------------------------------------------------+
| 📑 SEKME 1: Piksel Düzeyinde Metrikler       | 📑 SEKME 2: Bölgesel Izgara Doğrulaması (4x4, 8x8, 16x16) |
| • 10 Sınıflı Detaylı IoU / Dice / Recall    | • Su, Yol ve Bina MAE & RMSE Değerleri             |
| • Normalleştirilmiş Konfüzyon Matrisi       | • 4 Farklı Operasyonel Profil Hassasiyet Tablosu   |
+---------------------------------------------------------------------------------------------------+
| 📈 BÖLGESEL KIYASLAMA GRAFİKLERİ:                                                                 |
| [ regional_model_comparison.png — Çift Model Hata Çubukları, Kappa ve Korelasyon Dağılımı ]       |
+---------------------------------------------------------------------------------------------------+
```

---

## 8. Renk, Tipografi ve Görsel Dil (Design System Tokens)

Uygulamanın görsel dili, modern bir **Geospatial Dark Slate (Havacılık / Uzaktan Algılama)** tasarım sistemi üzerine kurulacaktır.

### 8.1 Renk Paleti (Color Tokens)
- **Arka Plan (Background Canvas):** `#0B0F19` (Derin Gece Mavisi / Slate-950)
  - *Gerekçe:* Hava fotoğraflarındaki RGB renk doygunluğunu en üst seviyeye çıkarır, göz yorgunluğunu önler.
- **Yüzey / Kart Arka Planı (Card Surface):** `#111827` (Slate-900) ve `#1E293B` (Slate-800)
- **Kenarlıklar (Borders):** `#334155` (Subtle Slate Border, 1px)
- **Birincil Vurgu (Primary Accent):** `#38BDF8` (Sky Blue / İHA Telemetri Mavisi)
- **İkincil Vurgu (Secondary Accent):** `#6366F1` (Indigo / Derin Öğrenme Göstergesi)
- **Afet Tehlike Renkleri (Hazard Semantics):**
  - **Düşük Risk (Low):** `#10B981` (Zümrüt Yeşili — Güvenli)
  - **Orta Risk (Medium):** `#F59E0B` (Kehribar Sarısı — Uyarı)
  - **Yüksek Risk (High / Emergency):** `#EF4444` (Canlı Kızıl Kırmızı — Acil Tahliye)
- **Tipografi Renkleri:**
  - Ana Metin (Headings & Primary Text): `#F8FAFC` (Slate-50)
  - İkincil Metin (Labels & Captions): `#94A3B8` (Slate-400)

### 8.2 Tipografi
- **Ana Yazı Tipi (UI & Metin):** `Inter`, `-apple-system`, `BlinkMacSystemFont`, `Segoe UI`, sans-serif.
- **Telemetri ve Sayısal Veriler (Metrics & Coordinates):** `JetBrains Mono`, `Fira Code`, `Consolas`, monospace (Koordinatlar, piksel sayıları ve skorlar sabit genişlikli fontla hizalanacaktır).

---

## 9. Görüntü Analizinin Kullanıcı Deneyimi (UX Detayları)

### 9.1 Görüntü Seçimi ve Önizleme
- Test kümesindeki 448 görüntü için sadece dosya adı (örn. "10163") değil, yanına içeriği özetleyen etiketler eklenecektir:
  - `10163 — [Ağır Su Baskını + Çöken Yol]`
  - `10164 — [Kentsel Yerleşim + Mahsur Binalar]`
  - `10174 — [Açık Su Kütlesi + Ağaçlık Koridor]`
- Harici yüklenen görüntüler anında istemci tarafında okunacak ve orijinal en-boy oranı korunarak 512x512 model tuvaline kusursuz şekilde yerleştirilecektir.

### 9.2 İnteraktif Hücre Seçimi (Interactive Queue)
- Kullanıcıya "Satır: 2, Sütun: 3" girdisi yaptırmak yerine; etki haritası altında beliren **"🚨 En Yüksek Riskli Hücreler"** rozetlerine tıklanarak hücreler seçilecektir.
- Tıklanan hücrenin sınırları harita üzerinde kalın beyaz/mavi çerçeve ile vurgulanacaktır.

### 9.3 Model Kıyaslama Deneyimi (Dual Model View)
- Karşılaştırma modunda U-Net v2 ve DeepLabV3+ maskeleri üst üste veya yan yana senkronize olarak incelenecektir.
- Ayrışan pikseller (fark haritası) tek bir toggle ile açılıp kapatılabilecektir.

---

## 10. Responsive ve Farklı Ekran Yaklaşımı

- **Geniş Masaüstü (1080p - 4K):** 2 büyük tuval yan yana, sidebar sabit açık veya gizlenebilir çekmece modunda.
- **Dizüstü Ekranları (1366x768 / 1440x900):** Paneller otomatik olarak minimum 450px genişliği koruyacak, gerekirse dikey olarak esneyecektir.
- **Tablet ve Mobil:** Paneller dikey olarak alt alta (`flex-direction: column`) dizilecek, metrik kartları yatay kaydırılabilir şerit haline gelecektir.

---

## 11. Teknik Mimari ve Değiştirilecek Dosyalar

Tasarım dönüşümü sırasında mevcut test edilmiş backend motorları korunacak, sadece sunum ve kullanıcı deneyimi katmanı yenilenecektir:

```
FloodNet-Project/
├── app.py                             # TAMAMEN YENİLENECEK (Yeni Stüdyo Mimarisi, Modern CSS, State Yönetimi)
├── src/
│   ├── visualization/
│   │   ├── overlay.py                 # GELİŞTİRİLECEK (Seçili hücre vurgulama çerçevesi, yüksek kontrast)
│   │   └── ui_components.py           # YENİ EKLENECEK (Kartlar, telemetri rozetleri, modern lejant bileşenleri)
│   ├── inference/predictor.py         # KORUNACAK (Mevcut Singleton ve Önbellekleme Aynen Kalacak)
│   ├── analysis/                      # KORUNACAK (Grid ve Scorer Motoruna Dokunulmayacak)
│   └── models/                        # KORUNACAK (Ağırlıklar ve Mimariler Salt-Okunur)
└── tests/
    └── test_stage5_ui_inference.py    # GÜNCELLENECEK / YENİ ARAYÜZ TESTLERİ EKLENECEK
```

---

## 12. Uygulama Aşamaları (Implementation Roadmap)

Onay verilmesi durumunda dönüşüm 4 disiplinli adımda hayata geçirilecektir:

1. **Aşama 1 — Tasarım Sistemi ve Görsel Bileşenlerin Hazırlanması:**
   - `src/visualization/ui_components.py` modülünün yazılması (Koyu tema kartları, kritik hücre kuyruğu, telemetri kutuları).
   - `src/visualization/overlay.py` içine seçili hücreyi parlatma (`draw_selected_cell_highlight`) yeteneğinin eklenmesi.
2. **Aşama 2 — `app.py` Ana Arayüzünün Dönüştürülmesi:**
   - 3 sekmeli üst navigasyon yapısının kurulması (`Afet Stüdyosu`, `Benchmark`, `Metodoloji`).
   - 2 geniş panelli görüntü tuvalinin ve Görünüm Switcher'ının entegrasyonu.
   - Sidebar'ın parametre çekmecesi olarak sadeleştirilmesi.
3. **Aşama 3 — İnteraktif İş Akışı ve Raporlama Entegrasyonu:**
   - Kritik hücre listesi tıklama etkileşiminin ve tek tıkla rapor indirme butonlarının bağlanması.
   - Ground Truth karşılaştırma akordeonunun bağlanması.
4. **Aşama 4 — Test, Doğrulama ve Performans Profillemesi:**
   - 52 birim testinin çalıştırılması ve yeni UI bileşen testlerinin eklenmesi.
   - VRAM ve bellek tüketiminin doğrulanması.

---

## 13. Test ve Kabul Kriterleri

Yeniden tasarımın başarılı kabul edilmesi için sağlanması gereken somut kriterler:

1. **Görsel Alan Büyüklüğü:** Görüntü genişliği en az 480 piksel (mevcut 320 pikselden %50 daha büyük) olacaktır.
2. **Sıfır Sayfa Geçişi:** Tekli analizden model kıyaslamaya geçişte veya rapor indirmede hiçbir sayfa yönlendirmesi yapılmayacak; görüntü belleği sıfırlanmayacaktır.
3. **Etkileşim Hızı:** Model tahmini ve ızgara analizi toplamda 35 milisaniyenin altında tamamlanacaktır.
4. **Birim Testleri:** Mevcut 52 birim testinin tamamı (%100) hatasız geçmeye devam edecektir.
5. **Bilimsel Doğruluk:** Bilimsel sorumluluk beyanı, piksel koordinatı vurgusu ve harici yüklemelerde GT gizleme kuralı eksiksiz korunacaktır.
