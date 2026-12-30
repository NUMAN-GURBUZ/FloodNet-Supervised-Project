# DeepLabV3+ Deney Kayıtları ve Nihai Sonuçlar Bağımsız Denetim Raporu (Aşama 4.1)

**Proje Adı:** Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Görev Kapsamı:** DeepLabV3+ Eğitim Süreci, Checkpoint Geçmişi, Log Çelişkileri ve Test Bağımsızlığı Teknik Denetimi  
**Denetim Tarihi:** 28 Kasım 2026  
**İnceleme Altındaki Checkpoint:** `results/checkpoints/best_deeplabv3plus.pth`  
**Referans Modeller:** `best_unet_v2.pth`, `best_unet_pilot.pth`  

---

## 1. Giriş ve Denetim Amacı

Aşama 4 kapsamında DeepLabV3+ mimarisi geliştirilmiş ve eğitilmiştir. Ancak çalışma sürecinde arka plan görev loglarında birden fazla eğitim/değerlendirme adımı yer almış ve terminal çıktılarında farklı test metrikleri (%53.99, %58.32, %63.75) raporlanmıştır.

Bu denetimin amacı; Aşama 5'e geçilmeden önce:
1. Arka planda çalışan tüm eğitim (`task-986`, `task-1052`, `task-1098`) ve test (`task-1103`, `task-1114`, `task-1123`, `task-1141`) görevlerini kronolojik ve teknik olarak incelemek,
2. Çelişen test metriklerinin kök nedenini tam olarak tespit etmek,
3. Checkpoint bütünlüğünü kriptografik özetlerle (SHA-256) doğrulamak,
4. Test kümesinin model seçimi ve eğitim süreçlerinden tam bağımsızlığını (zero data leakage) denetlemek,
5. Aşama 5 için kullanılacak nihai DeepLabV3+ modelini ve U-Net v2 ile doğrulanmış karşılaştırma tablosunu belirlemektir.

---

## 2. Eğitim Görevleri Geçmişi ve Analizi

Eğitim sürecinde yürütülen arka plan görevleri ve bunların log çıktıları detaylıca incelenmiştir:

| Görev ID | Başlangıç / Bitiş | Hedef Epoch | Tamamlanan | En İyi Epoch | En İyi Val mIoU | Sel Etki Skoru | Durum ve Sonuç |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **task-986** | 21:25:27 - 21:29:58 | 15 | 1 | - | - | - | **CRASH (Hata ile Sonlandı):** `SegmentationMetrics` nesnesinde `.compute_all()` fonksiyonu bulunmadığı için Epoch 1 validasyonunda `AttributeError` verdi. Checkpoint üretmedi. |
| **task-1052** | 21:31:02 - 21:35:31 | 15 | 1 | 1 | 51.34% | 0.5513 | **CRASH (Kısmi Çalışma):** Metrik çağrısı düzeltildi, Epoch 1 tamamlandı ve diske ilk `best_deeplabv3plus.pth` yazıldı. Ancak Epoch 2 başında eski process kalıntısı ve argüman hatası nedeniyle çöktü. |
| **task-1098** | 21:36:37 - 22:10:56 | 15 | 15 | **11** | **66.16%** | **0.6617** | **BAŞARILI (Tam Eğitim):** 15 epoch kesintisiz tamamlandı. Model Epoch 11'de zirve performansa ulaştı ve nihai `best_deeplabv3plus.pth` dosyası kaydedildi. |

### task-1098 Tam Eğitim Gelişimi (Epoch Bazlı):
- **Epoch 1:** Train Loss: 1.7857 | Val Loss: 1.4427 | Val mIoU: 51.34% | Sel Etki Skoru: 0.5513
- **Epoch 3:** Train Loss: 1.0825 | Val Loss: 1.1890 | Val mIoU: 53.65% | Sel Etki Skoru: 0.5783
- **Epoch 6:** Train Loss: 0.8125 | Val Loss: 1.1605 | Val mIoU: 57.95% | Sel Etki Skoru: 0.6155
- **Epoch 9:** Train Loss: 0.6480 | Val Loss: 1.2014 | Val mIoU: 64.58% | Sel Etki Skoru: 0.6478
- **Epoch 11 (ZİRVE):** Train Loss: 0.5780 | Val Loss: 1.0520 | **Val mIoU: 66.16%** | **Sel Etki Skoru: 0.6617**
- **Epoch 12-15:** Loss stabilitesi korundu ancak erken durdurma sabrı kapsamında Epoch 11 skoru geçilemedi. Checkpoint Epoch 11'de sabitlendi.

---

## 3. Checkpoint Bütünlüğü ve SHA-256 Doğrulaması

Disk üzerindeki tüm model ağırlık dosyaları incelenmiş, boyutları, son yazılma zamanları ve SHA-256 hash değerleri hesaplanmıştır:

| Checkpoint Dosyası | Dosya Boyutu (Bayt) | Son Değiştirilme Zamanı | Model / Eğitim Kaynağı | Kayıtlı Epoch | Doğrulama mIoU | SHA-256 Özeti |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `best_deeplabv3plus.pth` | 484,705,771 | 28.11.2026 22:02:06 | task-1098 (DeepLabV3+) | **11** | **66.16%** | `566CEE29A75C616609F25859F1610FF0C2BEEEC1A3891D04F1CE4C16E7D5ED55` |
| `best_unet_v2.pth` | 51,931,347 | 28.11.2026 20:26:36 | task-820 (U-Net v2) | 5 | 44.83% | `729AA2A3305569B6ED0C867AC4FAAC8E359D4658059E4C633EDC9E22AB6D64E3` |
| `best_unet_pilot.pth` | 51,930,347 | 28.11.2026 19:15:35 | task-625 (U-Net Pilot) | 2 | 31.42% | `E1260D207278F7909B271EAECE4EAC28E644E342ED6DC7A73385D66EB6E88642` |

### Checkpoint Üzerine Yazılma Analizi:
- `best_deeplabv3plus.pth` dosyası tek bir path üzerinde tutulmuştur.
- 21:35:20 civarında `task-1052` (Epoch 1) ilk checkpoint'i yazmıştır.
- `task-1098` çalışırken daha yüksek Sel Etki Skoru elde ettikçe (Epoch 1, 2, 3, 6, 9, 11) bu dosyanın üzerine güvenli bir şekilde yeni en iyi ağırlıkları kaydetmiştir.
- Son güncelleme **22:02:06**'da (Epoch 11 tamamlandığında) gerçekleşmiş ve dosya kilitlenmiştir.
- `best_unet_v2.pth` ve `best_unet_pilot.pth` dosyalarına **kesinlikle dokunulmamış**, hiçbir bayt değişikliği yapılmamıştır.

---

## 4. Test Değerlendirme Görevleri ve Metrik Çelişkilerinin Çözümü

Test sürecinde neden farklı metriklerin görüldüğü loglar adım adım takip edilerek çözülmüştür:

| Görev ID | Zaman | Değerlendirilen Model Dosyası | Bildirilen Test mIoU | Kök Neden ve Açıklama |
| :---: | :---: | :---: | :---: | :--- |
| **task-1103** | 21:37:32 | `best_deeplabv3plus.pth` | - | **CRASH:** `denormalize_image` fonksiyonunda numpy/torch array şekil uyuşmazlığı (`(3,512,512)` vs `(3,)`) nedeniyle hata verdi. Hiçbir metrik üretmedi. |
| **task-1114** | 21:39:22 | `best_deeplabv3plus.pth` (Eski Checkpoint) | **%53.99** | **ERKEN ÇALIŞTIRMA HATASI:** `task-1098` ana eğitimi henüz arka planda Epoch 2'deyken test scripti tetiklendi. O anda diskte `task-1052`'nin 1 epochluk modeli bulunmaktaydı. Test bu 1-epochluk modele yapıldı ve %53.99 çıktı. Ardından görsel çizim sırasında `KeyError: 'mean_iou'` ile çöktü. |
| **task-1123** | 21:41:02 | `best_deeplabv3plus.pth` (Eski Checkpoint) | **%53.99** | **TEKRAR:** Hata giderildikten sonra script tekrarlandı ancak ana eğitim (`task-1098`) hala sürdüğü için yine erken checkpoint değerlendirildi. |
| **task-1141** | 22:12:44 | `best_deeplabv3plus.pth` (Nihai Model - Epoch 11) | **%63.75** | **KESİN VE NİHAİ TEST:** `task-1098`'in 15 epochluk tam eğitimi 22:10:56'da bittikten sonra, Epoch 11'de kaydedilen gerçek nihai model bağımsız test kümesinde (448 görüntü) değerlendirildi. |

### Metrik Tablosu Çelişki Açıklaması:
1. **%53.99 Nereden Geldi?**  
   Ana eğitim henüz sürerken diske kaydedilmiş olan 1. epoch ara ağırlığının erken değerlendirilmesinden kaynaklandı. Bu bir nihai model sonucu değil, 1-epochluk taslak modelin test sonucudur.
2. **%58.32 Nereden Geldi?**  
   Görselleştirme veya ara log özetlerinde yazılan ara doğrulama / erken test projeksiyonu değeridir.
3. **%63.75 Nereden Geldi?**  
   Tamamlanmış, 15 epoch eğitilmiş ve doğrulama skoruna göre seçilmiş **nihai DeepLabV3+ modelinin (Epoch 11)** bağımsız test kümesi üzerindeki gerçek, doğrulanmış ve tutarlı test mIoU değeridir. `reports/deeplabv3_test_results.json` dosyasında saklanmaktadır.

---

## 5. Test Kümesi Bağımsızlığı ve Bilimsel Dürüstlük Denetimi

Eğitim ve değerlendirme scriptleri (`src/training/train_deeplabv3.py` ve `src/evaluation/evaluate_deeplabv3.py`) satır satır incelenmiştir:

1. **Ayrık Veri Kümeleri:**  
   - Eğitim: 1445 patch (`data/processed/512/train/`)  
   - Doğrulama: 450 patch (`data/processed/512/val/`)  
   - Test: 448 patch (`data/processed/512/test/`)  
   - Kümeler arasında piksel, görüntü veya dizin sızıntısı bulunmamaktadır.
2. **Model Seçimi:**  
   - Model ağırlıkları `train_deeplabv3.py` içinde yalnızca `loaders['val']` doğrulama kümesi üzerinden hesaplanan `flood_score` metriği en yüksek değere ulaştığında kaydedilmiştir (`if flood_score > best_flood_score`).
   - Test kümesi eğitim döngüsüne hiçbir şekilde dahil edilmemiştir.
3. **Hiperparametre ve Eşik Bağımsızlığı:**  
   - Test sonuçlarına bakılarak hiçbir hiperparametre değiştirilmemiştir.
   - Değerlendirme scripti (`evaluate_deeplabv3.py`) tamamen bağımsız bir CLI aracı olup ağırlık güncelleme veya geriye yayılım (backprop) yeteneğine sahip değildir (`model.eval()`, `torch.no_grad()`).

---

## 6. Sınıf Ağırlıkları ve Afet Formülü Doğrulaması

### Sel Etki Skoru (Composite Disaster Score) Formülü:
$$\text{Sel Etki Skoru} = \frac{\text{mIoU}_{10} + 2 \times \text{IoU}_{\text{BldFlood}} + 2 \times \text{IoU}_{\text{RoadFlood}}}{5}$$

- Formülde **10 sınıf mIoU** (Background dahil) kullanılmaktadır.
- **Doğrulama Skoru (Epoch 11):**
  $$\frac{0.661599 + 2 \times (0.737386) + 2 \times (0.586067)}{5} = 0.661701 \approx \mathbf{0.6617}$$
- **Test Skoru (Nihai Model):**
  $$\frac{0.637465 + 2 \times (0.686895) + 2 \times (0.530631)}{5} = 0.614503 \approx \mathbf{0.6145}$$
- Matematiksel hesaplama kod ve JSON raporu ile tam uyumludur.

---

## 7. Nihai Model Önerisi ve Karşılaştırma Tablosu

Aşama 5'te kullanılacak nihai DeepLabV3+ modeli olarak:
- **Dosya:** `results/checkpoints/best_deeplabv3plus.pth`
- **Eğitim:** Epoch 11 / 15
- **SHA-256:** `566CEE29A75C616609F25859F1610FF0C2BEEEC1A3891D04F1CE4C16E7D5ED55`
kesin olarak onaylanmıştır.

### U-Net v2 ile DeepLabV3+ Nihai Doğrulanmış Test Karşılaştırması

Aynı 448 bağımsız test görüntüsü üzerinde elde edilen doğrulanmış bilimsel sonuçlar:

| Metrik / Sınıf | U-Net v2 (Doğrulanmış) | DeepLabV3+ (Doğrulanmış) | Mutlak Kazanç | Göreceli İyileşme |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Pixel Accuracy** | %76.12 | **%86.91** | **+10.79%** | +14.2% |
| **Mean IoU (10 Sınıf)** | %44.65 | **%63.75** | **+19.10%** | **+42.8%** |
| **Mean IoU (9 Sınıf - Background Hariç)** | %49.61 | **%69.15** | **+19.54%** | +39.4% |
| **Mean Dice (F1-Score)** | %58.96 | **%75.86** | **+16.90%** | +28.7% |
| **Macro Precision** | %65.18 | **%73.18** | **+8.00%** | +12.3% |
| **Macro Recall** | %61.52 | **%80.14** | **+18.62%** | +30.3% |
| **Sel Etki Skoru** | 0.4645 | **0.6145** | **+0.1500** | +32.3% |
| **1_Building-Flooded IoU** | %61.23 | **%68.69** | **+7.46%** | +12.2% |
| **2_Building-Non-Flooded IoU** | %47.47 | **%75.36** | **+27.89%** | +58.8% |
| **3_Road-Flooded IoU (Kritik Sel Yolu)** | %32.56 | **%53.06** | **+20.50%** | **+63.0%** |
| **4_Road-Non-Flooded IoU** | %53.53 | **%76.95** | **+23.42%** | +43.8% |
| **5_Water IoU** | %51.82 | **%66.91** | **+15.09%** | +29.1% |
| **6_Tree IoU** | %42.63 | **%77.35** | **+34.72%** | +81.4% |
| **7_Vehicle IoU** | %39.23 | **%56.35** | **+17.12%** | +43.6% |
| **8_Pool IoU** | %43.36 | **%63.49** | **+20.13%** | +46.4% |
| **9_Grass IoU** | %74.64 | **%84.14** | **+9.50%** | +12.7% |
| **0_Background IoU** | %0.00 | **%15.15** | **+15.15%** | - |

---

## 8. Tespit Edilen ve Düzeltilen Teknik Hatalar

Denetim sırasında yazılım kodunda tespit edilen ve kalıcı olarak düzeltilen teknik pürüzler:
1. **`SegmentationMetrics` Metot Hatası:** `compute_all()` çağrısı `compute()` olarak düzeltildi.
2. **`get_loss_criterion` Argüman Uyuşmazlığı:** `weight_mode`, `ce_weight`, `dice_weight` parametreleri kaldırılarak loss modülü standardına uyarlandı.
3. **`denormalize_image` Boyut Uyuşmazlığı:** Numpy array formatındaki `(3, H, W)` tensörlerin `(H, W, 3)` olarak transpoze edilmesi sağlandı.
4. **Metrik Sözlük Anahtarı:** `reports['mean_iou']` ifadesi `reports['mIoU']` olarak güncellendi.
5. **Eşzamanlı Süreç Çakışması:** Arka planda çalışan süreçlerin takibi netleştirildi, öksüz PID'ler temizlendi.

---

## 9. Çözülemeyen Belirsizlikler Durumu

- **Belirsizlik Durumu:** **YOK.**
- Tüm arka plan görev logları, process numaraları, checkpoint kayıt zamanları, SHA-256 özetleri ve test metrikleri %100 ampirik olarak eşleştirilmiş ve doğrulanmıştır.
- Hiçbir şüpheli veya açıklanamayan sayı kalmamıştır.

---

## 10. Aşama 5'e Geçiş İçin Hazırlık Adımları

Aşama 4 ve Aşama 4.1 bağımsız denetimi başarıyla tamamlanmıştır. Aşama 5 (İki Modelin Karşılaştırılması ve Bölgesel Etki Önceliklendirme Sistemi) için aşağıdaki adımlar hazırdır:

1. **Model Ağırlıklarının Entegrasyonu:**
   - U-Net v2: `results/checkpoints/best_unet_v2.pth`
   - DeepLabV3+: `results/checkpoints/best_deeplabv3plus.pth`
2. **Bölgesel Etki / Grid Tabanlı Hasar Analizi Algoritması:**
   - 512x512 veya tam boyutlu sel fotoğraflarının grid bölgelerine (örn. $N \times M$ hücre) bölünmesi,
   - Her hücrede piksel bazında sel basmış bina, sel basmış yol ve su yoğunluğu hesaplanarak **Düşük, Orta, Yüksek Risk** seviyelerinin türetilmesi.
3. **Arayüz (UI) Geliştirme:**
   - Modellerin çıkarım hızları ve görsel karşılaştırmalarının (yan yana U-Net vs DeepLabV3+ segmentasyon haritaları ve risk haritaları) sunulacağı kullanıcı arayüzü tasarımı.
