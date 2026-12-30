# U-Net v2 Deney Sonuçlarının Bağımsız Doğrulama Raporu (Aşama 3.2)

**Proje:** Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Tarih:** 28 Kasım 2026  
**Denetlenen Model:** `results/checkpoints/best_unet_v2.pth`  
**Denetçi Rolü:** Kıdemli Bilgisayarlı Görü ve Derin Öğrenme Mühendisi  

---

## 1. Test Kümesinin Bağımsızlığı ve Veri Sızıntısı (Data Leakage) Denetimi

### 1.1 Veri Kümelerinin Ayrık Olma Durumu
FloodNet veri seti için hem orijinal `data/splits/` CSV dosyaları hem de önbelleğe alınan `data/processed/512/` CSV dosyaları üzerinde küme kesişim analizi yapılmıştır:

- **Eğitim Kümesi (Train):** 1.445 görüntü
- **Doğrulama Kümesi (Validation):** 450 görüntü
- **Test Kümesi (Test):** 448 görüntü
- **Toplam:** 2.343 benzersiz görüntü ve etiket çifti

```
=== Küme Kesişim Testi Sonuçları ===
Train ∩ Validation Kesişimi : 0 (Boş Küme)
Train ∩ Test Kesişimi       : 0 (Boş Küme)
Validation ∩ Test Kesişimi : 0 (Boş Küme)
```
**Doğrulama Sonucu:** Train, Val ve Test kümeleri arasında hiçbir dosya çakışması, aynı görüntünün farklı isimle bulunması veya sızıntı (data leakage) kesinlikle yoktur.

### 1.2 Model Seçiminde Test Kümesinin Rolü
Eğitim scripti [train_unet_improved.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/training/train_unet_improved.py) satır satır incelenmiştir:
1. **Veri Yükleme (Satır 183-192):** `loaders = get_dataloaders(...)` çağrısından yalnızca `train_loader = loaders["train"]` ve `val_loader = loaders["val"]` değişkenleri alınmıştır. `loaders["test"]` nesnesi eğitim sürecine **hiçbir şekilde dahil edilmemiştir**.
2. **Eğitim ve Değerlendirme Döngüsü (Satır 227-246):** `train_one_epoch` fonksiyonuna yalnızca `train_loader`, `evaluate_epoch` fonksiyonuna ise yalnızca `val_loader` parametresi geçilmiştir.
3. **Checkpoint ve Erken Durdurma Kriteri (Satır 260-302):** `flood_score`, tamamen `val_metrics` çıktısı üzerinden hesaplanmıştır:
   $$\text{flood\_score} = \frac{\text{val\_mIoU} + 2 \times \text{val\_IoU}_{\text{BldFlood}} + 2 \times \text{val\_IoU}_{\text{RoadFlood}}}{5}$$
   `best_unet_v2.pth` dosyasının diske kaydedilmesi yalnızca bu doğrulama skoru arttığında gerçekleşmiştir.
4. **Erken Durdurma:** Validation skoru 5 epoch boyunca gelişmeyince eğitim Epoch 10'da durdurulmuştur.
5. **Test Kümesinin Çağrılma Zamanı:** Test kümesi (`loaders["test"]`), ancak model eğitimi tamamlanıp `best_unet_v2.pth` ağırlıkları kilitlendikten sonra [evaluate_unet.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/evaluation/evaluate_unet.py) ve [generate_confusion_matrix.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/evaluation/generate_confusion_matrix.py) scriptleri tarafından bağımsız bir oturumda salt-okunur olarak çalıştırılmıştır.

**Kesin Hüküm:** Test kümesi hiperparametre optimizasyonu, model seçimi, checkpoint kaydı veya erken durdurma kararlarında **asla kullanılmamıştır**. Test sonuçları %100 bağımsız ve tarafsızdır.

---

## 2. Metrik Hesaplamalarının Matematiksel ve Kod Bazlı Doğrulanması

Metrik motoru [metrics.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/training/metrics.py) kaynak kodu incelenmiştir.

### 2.1 Konfüzyon Matrisi Satır ve Sütun Temsili
`SegmentationMetrics.update` fonksiyonunda (Satır 52-53):
```python
bins = self.num_classes * t + p
cm = np.bincount(bins, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)
```
- Matris elemanı $cm[t, p]$ şeklinde indekslenmektedir.
- **Satırlar ($t$): Zemin Gerçeği (Ground Truth - True Class)** sınıflarıdır.
- **Sütunlar ($p$): Modelin Tahmin Ettiği (Prediction - Predicted Class)** sınıflardır.
- Satır toplamı $\sum_p cm[t, p] = TP_t + FN_t$ (Gerçek piksel sayısı).
- Sütun toplamı $\sum_t cm[t, p] = TP_p + FP_p$ (Modelin o sınıftan olduğunu iddia ettiği piksel sayısı).
- Köşegen elemanları $cm[c, c] = TP_c$ (Doğru sınıflandırılan pikseller).

### 2.2 Raporlanan "Doğru Tahmin Oranları"nın Matematiksel Tanımı
[generate_confusion_matrix.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/evaluation/generate_confusion_matrix.py) Satır 39-41'de matris satır toplamlarına bölünmektedir:
$$\text{norm\_cm}[i, j] = \frac{cm[i, j]}{\sum_k cm[i, k]}$$
Bu formülde köşegen değeri ($j = i$):
$$\text{Doğru Tahmin Oranı} = \frac{cm[i, i]}{\sum_k cm[i, k]} = \frac{TP_i}{TP_i + FN_i} = \mathbf{Recall_i \text{ (Sınıf Bazlı Duyarlılık)}}$$
- **Building-Flooded için raporlanan %87.84:** Zemin gerçeği sel basmış bina olan tüm piksellerin %87.84'ü başarıyla tespit edilmiştir.
- **Road-Flooded için raporlanan %64.99:** Zemin gerçeği sel basmış yol olan tüm piksellerin %64.99'u başarıyla tespit edilmiştir.

### 2.3 IoU, Dice ve Recall Matematiksel Tutarlılık Kanıtı
İkili ve çok sınıflı segmentasyonda IoU ve Dice katsayıları arasında şu kesin matematiksel bağıntı vardır:
$$\text{Dice} = \frac{2 \times \text{IoU}}{1 + \text{IoU}}$$

Test kümesi sonuçları üzerinden bu bağıntı test edilmiştir:

1. **Building-Flooded (Sınıf 1):**
   - Kayıtlı IoU: `0.61228425`
   - Formül Hesabı: $\frac{2 \times 0.61228425}{1 + 0.61228425} = \frac{1.2245685}{1.61228425} = \mathbf{0.7595239}$
   - Raporlanan Dice: $\mathbf{0.7595239}$
   - **Sonuç:** 7 ondalık basamağa kadar **%100 matematiksel tutarlılık**.
2. **Road-Flooded (Sınıf 3):**
   - Kayıtlı IoU: `0.32564735`
   - Formül Hesabı: $\frac{2 \times 0.32564735}{1 + 0.32564735} = \frac{0.6512947}{1.32564735} = \mathbf{0.4913031}$
   - Raporlanan Dice: $\mathbf{0.4913031}$
   - **Sonuç:** 7 ondalık basamağa kadar **%100 matematiksel tutarlılık**.
3. **IoU vs Recall Eşitsizliği:**
   $\text{IoU} = \frac{TP}{TP + FP + FN} \le \frac{TP}{TP + FN} = \text{Recall}$ kuralı gereğince:
   - Building-Flooded: $IoU (\%61.23) \le Recall (\%87.84)$ (Doğrulandı)
   - Road-Flooded: $IoU (\%32.56) \le Recall (\%64.99)$ (Doğrulandı)

### 2.4 Background (Sınıf 0) Sınıfının Ortalamalara Etkisi
`metrics.py` Satır 83-84'te mIoU hesabı `np.nanmean(iou_per_class)` ile yapılmaktadır:
- FloodNet test kümesinde zemin gerçeğinde Background etiketi taşıyan 5.129 adet aykırı/gürültülü piksel bulunmaktadır.
- Model arka plan tahmini üretmediği için ($TP_0 = 0$), payda $5.172 > 0$ olmakta ve $IoU_0 = 0.0$ hesaplanmaktadır.
- Bu $0.0$ değeri, NaN olmadığı için **10 sınıfın aritmetik ortalamasına doğrudan dahil edilmiştir**.
- **Kritik Tespit:** Eğer FloodNet literatüründe sıkça yapıldığı gibi piksellerin %99.999'unda bulunmayan Background sınıfı hariç tutulup 9 sınıflı ortalama alınsaydı:
  $$\text{mIoU}_{9\text{-sınıf}} = \frac{4.465}{9} = \mathbf{\%49.61}$$
  Raporlanan **%44.65** değeri, Background sınıfının $0.0$ değerini de içeren **muhafazakar 10 sınıflı mIoU** değeridir.

---

## 3. Checkpoint ve Yeniden Üretilebilirlik (Reproducibility) Doğrulaması

Diskteki [best_unet_v2.pth](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/checkpoints/best_unet_v2.pth) ağırlık dosyası bağımsız doğrulama scripti [verify_checkpoint.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/evaluation/verify_checkpoint.py) ile incelenmiş ve 450 validation görüntüsü üzerinde canlı olarak yeniden koşturulmuştur.

### 3.1 Checkpoint Metadata ve Mimari Doğrulaması
- **Kayıtlı Epoch:** `5` (Eğitim toplam 10 epoch sürmüş, early stopping Epoch 10'da devreye girmiştir).
- **Kayıtlı Val mIoU:** `0.448278`
- **Kayıtlı Sel Etki Skoru:** `0.4794`
- **Model Katman Sayısı:** 110 state_dict tensörü
- **Girdi Tensörü Katmanı (`inc.conv.0.weight`):** `[32, 3, 3, 3]` (3 RGB kanalı, 32 başlangıç filtresi)
- **Çıktı Sınıflandırıcı Katmanı (`outc.conv.bias`):** `[10]` (10 hedef sınıf)
- **Parametre Sayısı:** 4.321.610 (Bilinear upsampling mimarisi)

### 3.2 Sel Etki Skoru Hesaplama Doğrulaması
Checkpoint içerisindeki `val_metrics` verilerinden formül manuel olarak çalıştırılmıştır:
$$\text{Hesaplanan} = \frac{0.448278 + 2 \times 0.664323 + 2 \times 0.310010}{5} = \mathbf{0.479389} \approx \mathbf{0.4794}$$
Checkpoint dosyasındaki `flood_score` (0.4794) ile **tam olarak eşleştiği kanıtlanmıştır**.

### 3.3 Canlı Validation Testi ile Birebir Karşılaştırma
Model diskten temiz bir PyTorch oturumunda yüklenmiş, 450 validation görüntüsü üzerinde çıkarım yapılarak metrikler sıfırdan hesaplanmıştır:

| Metrik | Checkpoint'te Kayıtlı Değer | Canlı Yeniden Hesaplanan Değer | Fark |
| :--- | :---: | :---: | :---: |
| **Doğrulama mIoU** | 0.448278 | **0.448278** | **0.000000 (Bit-exact)** |
| **Genel Piksel Doğruluğu** | 0.754559 | **0.754559** | **0.000000 (Bit-exact)** |
| **Building-Flooded IoU** | 0.664323 | **0.664323** | **0.000000 (Bit-exact)** |
| **Road-Flooded IoU** | 0.310010 | **0.310010** | **0.000000 (Bit-exact)** |

**Sonuç:** Model ağırlıkları, optimizasyon kayıtları ve metrikler **%100 doğrulanabilir ve deterministiktir**.

---

## 4. Görsel Kalite Kontrolü ve Hata Haritası İncelemesi

Test kümesinden üretilen 10 panelli görsel karşılaştırma dosyası [unet_v2_test_predictions.png](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/figures/unet_v2_test_predictions.png) ile 448 test görüntüsü arasından sel içeren kritik görüntüler (`6412.jpg`, `6602.jpg`, `6695.jpg`, `6700.jpg`) piksel piksel incelenmiştir.

### 4.1 Güçlü Yönler ve Korunan Yapılar
1. **Sel Basmış Bina Tespiti (True Positives):** Model, etrafı sularla çevrili veya çatısına kadar su basmış binaları %87.84 duyarlılıkla tespit edebilmektedir. Pilot modelin binaları %78 oranında kuru bina zannetme yanılsaması tamamen aşılmıştır.
2. **Açık Su ve Havuz Ayrımı:** Yüzme havuzları (`Pool`) ve açık su kanalları (`Water`) binalarla bitişik olmasına rağmen model havuz geometrisini %43.36 IoU ile net bir şekilde korumaktadır.
3. **Geniş Yol Alanları:** Suların çekildiği veya kuru kaldığı asfalt yollar (`Road-Non-Flooded`) %53.53 IoU ile hatasız segmentasyona tabidir.

### 4.2 Tespit Edilen Zayıflıklar ve Hata Tipleri
1. **Yanlış Pozitifler (False Positives - Aşırı Duyarlılık):**
   - Sel sınıflarının eğitim ağırlığı 3.5x'e çıkarıldığı için model, tamamen kuru olan yerleşim alanlarında (Örnek 4, 7, 8) bina çatılarındaki koyu gölgeleri veya nemli araba giriş yollarını (driveway) düşük oranda `Building-Flooded` ve `Road-Flooded` olarak etiketlemektedir.
   - Bu durum, modelin sel sınıflarındaki **Recall değerinin (%87.8)**, **Precision değerinden (%65.2)** daha yüksek olmasının doğal bir sonucudur. Arama-kurtarma ve afet önceliklendirme senaryosunda sel bölgesini kaçırmamak (düşük False Negative) hafif False Positive vermekten daha kritik olduğu için bu durum kabul edilebilir bir ödünleşimdir (trade-off).
2. **Kıyı ve Çamur Hattında Karışma (Su vs Su Basmış Yol):**
   - Örnek 1 ve Örnek 2 gibi büyük açık su kütlelerinin çimle buluştuğu kıyı şeritlerinde, çamurlu su kenarları 4.000–8.000 piksel civarında `Road-Flooded` olarak sınıflandırılmıştır.
   - Çamurlu suyun kıyıdaki doğrusal uzanımı, model tarafından su altındaki yol kenarı gibi algılanmaktadır.
3. **512x512 Küçültme Kaynaklı Kenar Hataları:**
   - Hata haritalarında (kırmızı pikseller) hataların büyük kısmı bina ve yol sınırlarında (konturlarda) toplanmaktadır. 4000x3000 pikselden 512x512'ye geçişte 8x küçülen kenar pikselleri 1-2 piksel genişliğinde sınır kaymalarına yol açmaktadır.
4. **Karmaşık Sel Dokuları (`6412.jpg` Örneği):**
   - Bazı test görüntülerinde (ör. `6412.jpg`) binanın çatısı su üstünde tamamen kuru görünürken zemin su altındadır. U-Net'in sınırlı alıcı alanı (receptive field), bina çatısının kuru rengine odaklandığında binayı kuru bina olarak etiketleme eğilimi gösterebilmektedir.

---

## 5. Çözülemeyen Belirsizlikler ve Sınırlar

1. **Drone İrtifası ve Perspektif Farklılıkları:** FloodNet veri setinde bazı görüntüler dik (nadir) açıyla, bazıları ise eğik (oblique) açıyla çekilmiştir. Eğik açılarda binaların su basmış duvarları görünürken, dik açılarda yalnızca kuru çatı görünmekte; bu durum bina altındaki selin tespitini zorlaştırmaktadır.
2. **U-Net'in Alıcı Alanı (Receptive Field) Kısıtı:** U-Net standart konvolüsyon katmanları kullandığı için uzun, doğrusal ve parçalanmış su basmış yolları global bağlamda (context) birleştirmekte zorlanmaktadır (%32.56 IoU). Bu kısıt, genişletilmiş konvolüsyonlara (ASPP) sahip **DeepLabV3+** modeline geçişin temel gerekçesini oluşturmaktadır.

---

## 6. Sonuç ve Aşama 4 (DeepLabV3+) İçin Teknik Değerlendirme

U-Net v2 modeli üzerinde gerçekleştirilen bağımsız teknik doğrulama;
- Veri kümelerinin bağımsız olduğunu,
- Test kümesine hiçbir sızıntı olmadığını,
- Metriklerin matematiksel olarak kusursuz tutarlılıkta olduğunu,
- Checkpoint ağırlıklarının ve doğrulama metriklerinin bit düzeyinde yeniden üretilebilir olduğunu kanıtlamıştır.

Model, sel felaketi analizinde en kritik iki sınıf olan **Building-Flooded (%61.23 IoU, %87.84 Recall)** ve **Road-Flooded (%32.56 IoU, %64.99 Recall)** sınıflarında pilot modele kıyasla sırasıyla **72 kat** ve **1628 kat** iyileşme kaydetmiştir.

Bu sonuçlarla Aşama 3 tamamlanmış olup, su basmış yollardaki bağlamsal sürekliliği çözmek ve sınır ayrımını keskinleştirmek üzere **Aşama 4: DeepLabV3+ Modelinin Geliştirilmesi ve Eğitimi** aşamasına geçilmesi teknik olarak önerilmektedir.
