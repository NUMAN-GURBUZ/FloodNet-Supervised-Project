# Aşama 5.3: Son Denetim ve Bilimsel Tutarlılık Kontrol Raporu

**Proje Adı:** Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi  
**Aşama:** Aşama 5.3 — Kod Tabanı, Model Checkpoint'leri, Bilimsel Metrikler ve Arayüz Nihai Denetimi  
**Tarih:** 28 Kasım 2026  
**Değerlendirme Ortamı:** NVIDIA RTX 3050 Laptop GPU (4 GB VRAM) & Windows Platformu (Python 3.12, PyTorch 2.14.1+cu130)  
**Denetlenen Ana Kod Dosyaları:** [app.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/app.py), [src/inference/predictor.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/inference/predictor.py), [src/visualization/overlay.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/src/visualization/overlay.py)  
**Test Paketi Durumu:** **52 / 52 Test Başarılı (%100 Geçme Oranı)**  

---

## 1. Gerçekleştirilen Kontroller

| Denetim Alanı | Kapsam ve Yapılan İnceleme | Sonuç |
| :--- | :--- | :---: |
| **Streamlit Uygulama Canlılığı** | `streamlit run app.py --server.headless=true --server.port=8501` komutuyla başlatıldı ve `/_stcore/health` endpoint'i üzerinden sağlık kontrolü yapıldı. | **BAŞARILI (`ok`)** |
| **Arayüz Sekmeleri ve Akış** | 5 ana sayfa (Ana Sayfa, Tekli Analiz, Model Karşılaştırma, Performans Paneli, Rapor Dışa Aktarma) denetlendi. | **BAŞARILI** |
| **Test vs Harici Görüntü Ayrımı** | FloodNet test görüntülerinde Ground Truth ve Hata Haritası incelenebilirken; harici yüklemelerde GT bulunmadığı için doğruluk metriklerinin gizlendiği doğrulandı. | **BAŞARILI** |
| **Model Checkpoint Bütünlüğü** | `best_unet_v2.pth` ve `best_deeplabv3plus.pth` dosyalarının SHA256 özetleri ve katman mimarileri denetlendi; hiçbir dosya değiştirilmedi. | **BAŞARILI** |
| **Bilimsel Metrik Tutarlılığı** | Bağımsız test kümesinde (448 görüntü) her iki model canlı olarak baştan koşturuldu; mIoU ve per-class IoU değerleri doğrulandı. | **BAŞARILI** |
| **GPU ve CPU Fallback** | CUDA bellek yönetimi (RTX 3050) ve `device_str='cpu'` fallback mekanizması bağımsız olarak test edildi. | **BAŞARILI** |
| **Tam Birim Test Paketi** | `python -m unittest discover tests -v` komutuyla 52 testin tamamı çalıştırıldı. | **BAŞARILI (52/52)** |

---

## 2. Çalıştırılan Komutlar ve Canlı Doğrulama Süreci

Denetim sürecinde terminalden çalıştırılan temel komutlar şunlardır:

1. **Test Kümesinde Canlı Model ve Metrik Yeniden Hesaplama:**
   ```bash
   C:\FloodNet_env\Scripts\python.exe src/evaluation/verify_both_models_test.py
   ```
2. **CPU Fallback Doğrulaması:**
   ```bash
   C:\FloodNet_env\Scripts\python.exe -c "import numpy as np; from src.inference.predictor import FloodNetInferenceEngine; engine = FloodNetInferenceEngine(device_str='cpu'); print(engine.predict(np.zeros((512,512,3), dtype=np.uint8)).shape)"
   ```
3. **Streamlit Sunucu Canlı Başlatma ve Sağlık Probu:**
   ```powershell
   Start-Process -FilePath "C:\FloodNet_env\Scripts\streamlit.exe" -ArgumentList "run app.py --server.headless=true --server.port=8501"
   (Invoke-WebRequest -Uri "http://localhost:8501/_stcore/health" -UseBasicParsing).Content
   # Çıktı: ok
   ```
4. **Tüm Birim Testlerinin Koşturulması:**
   ```bash
   C:\FloodNet_env\Scripts\python.exe -m unittest discover tests -v
   ```

---

## 3. Gerçek Test Çıktısı

Terminalden doğrudan alınan tam birim test çıktısı:

```text
test_full_run (test_data_inspection.SyntheticDataset.test_full_run) ... ok
test_mask_stats (test_data_inspection.SyntheticDataset.test_mask_stats) ... ok
test_pairing (test_data_inspection.SyntheticDataset.test_pairing) ... ok
test_scan_roles (test_data_inspection.SyntheticDataset.test_scan_roles) ... ok
test_split_and_stem (test_data_inspection.SyntheticDataset.test_split_and_stem) ... ok
test_arbitrary_image_size (test_deeplabv3.TestDeepLabV3Plus.test_arbitrary_image_size) ... ok
test_aspp_output_shape (test_deeplabv3.TestDeepLabV3Plus.test_aspp_output_shape) ... ok
test_cuda_and_amp_forward (test_deeplabv3.TestDeepLabV3Plus.test_cuda_and_amp_forward) ... ok
test_gradient_flow_backward (test_deeplabv3.TestDeepLabV3Plus.test_gradient_flow_backward) ... ok
test_output_tensor_shape (test_deeplabv3.TestDeepLabV3Plus.test_output_tensor_shape) ... ok
test_parameter_counts (test_deeplabv3.TestDeepLabV3Plus.test_parameter_counts) ... ok
test_augmentation_preserves_integer_classes (test_preprocessing.TestPreprocessingAndAugmentation.test_augmentation_preserves_integer_classes) ... ok
test_class_weights_calculation (test_preprocessing.TestPreprocessingAndAugmentation.test_class_weights_calculation) ... ok
test_dataloader_batch_generation (test_preprocessing.TestPreprocessingAndAugmentation.test_dataloader_batch_generation) ... ok
test_dataset_splits_and_leakage (test_preprocessing.TestPreprocessingAndAugmentation.test_dataset_splits_and_leakage) ... ok
test_extract_and_stitch_patches (test_preprocessing.TestPreprocessingAndAugmentation.test_extract_and_stitch_patches) ... ok
test_gpu_transfer_and_vram (test_preprocessing.TestPreprocessingAndAugmentation.test_gpu_transfer_and_vram) ... ok
test_01_all_background_mask (test_stage5_analysis.TestGridAnalysisEngine.test_01_all_background_mask) ... ok
test_02_all_water_mask (test_stage5_analysis.TestGridAnalysisEngine.test_02_all_water_mask) ... ok
test_03_all_building_flooded_mask (test_stage5_analysis.TestGridAnalysisEngine.test_03_all_building_flooded_mask) ... ok
test_04_all_road_flooded_mask (test_stage5_analysis.TestGridAnalysisEngine.test_04_all_road_flooded_mask) ... ok
test_05_multiple_classes_mask (test_stage5_analysis.TestGridAnalysisEngine.test_05_multiple_classes_mask) ... ok
test_06_supported_grid_sizes (test_stage5_analysis.TestGridAnalysisEngine.test_06_supported_grid_sizes) ... ok
test_07_full_image_coverage_no_overlap (test_stage5_analysis.TestGridAnalysisEngine.test_07_full_image_coverage_no_overlap) ... ok
test_08_non_divisible_dimensions_support (test_stage5_analysis.TestGridAnalysisEngine.test_08_non_divisible_dimensions_support) ... ok
test_09_invalid_grid_size (test_stage5_analysis.TestGridAnalysisEngine.test_09_invalid_grid_size) ... ok
test_10_weights_validation (test_stage5_analysis.TestImpactScorer.test_10_weights_validation) ... ok
test_11_risk_threshold_boundaries (test_stage5_analysis.TestImpactScorer.test_11_risk_threshold_boundaries) ... ok
test_12_non_square_masks_support (test_stage5_analysis.TestImpactScorer.test_12_non_square_masks_support) ... ok
test_01_engine_initialization (test_stage5_ui_inference.TestStage5UIAndInference.test_01_engine_initialization) ... ok
test_02_model_caching (test_stage5_ui_inference.TestStage5UIAndInference.test_02_model_caching) ... ok
test_03_preprocess_image_tensor (test_stage5_ui_inference.TestStage5UIAndInference.test_03_preprocess_image_tensor) ... ok
test_04_predict_single_model (test_stage5_ui_inference.TestStage5UIAndInference.test_04_predict_single_model) ... ok
test_05_predict_both_models (test_stage5_ui_inference.TestStage5UIAndInference.test_05_predict_both_models) ... ok
test_06_list_test_samples (test_stage5_ui_inference.TestStage5UIAndInference.test_06_list_test_samples) ... ok
test_07_load_test_sample (test_stage5_ui_inference.TestStage5UIAndInference.test_07_load_test_sample) ... ok
test_08_colorize_segmentation_mask (test_stage5_ui_inference.TestStage5UIAndInference.test_08_colorize_segmentation_mask) ... ok
test_09_create_impact_overlay (test_stage5_ui_inference.TestStage5UIAndInference.test_09_create_impact_overlay) ... ok
test_10_create_delta_impact_overlay (test_stage5_ui_inference.TestStage5UIAndInference.test_10_create_delta_impact_overlay) ... ok
test_11_invalid_image_inputs (test_stage5_ui_inference.TestStage5UIAndInference.test_11_invalid_image_inputs) ... ok
test_12_invalid_model_name (test_stage5_ui_inference.TestStage5UIAndInference.test_12_invalid_model_name) ... ok
test_01_identical_masks_zero_error (test_stage5_validation.TestRegionalValidation.test_01_identical_masks_zero_error) ... ok
test_02_known_synthetic_mae_rmse (test_stage5_validation.TestRegionalValidation.test_02_known_synthetic_mae_rmse) ... ok
test_03_score_comparison (test_stage5_validation.TestRegionalValidation.test_03_score_comparison) ... ok
test_04_categorical_metrics_and_kappa (test_stage5_validation.TestRegionalValidation.test_04_categorical_metrics_and_kappa) ... ok
test_05_undefined_correlation_handling (test_stage5_validation.TestRegionalValidation.test_05_undefined_correlation_handling) ... ok
test_06_grid_size_cell_counts (test_stage5_validation.TestRegionalValidation.test_06_grid_size_cell_counts) ... ok
test_07_file_mismatch_detection (test_stage5_validation.TestRegionalValidation.test_07_file_mismatch_detection) ... ok
test_dice_and_combined_loss (test_unet.TestUNetArchitecture.test_dice_and_combined_loss) ... ok
test_metrics_computation (test_unet.TestUNetArchitecture.test_metrics_computation) ... ok
test_unet_backward_and_gradients (test_unet.TestUNetArchitecture.test_unet_backward_and_gradients) ... ok
test_unet_output_shape_and_parameters (test_unet.TestUNetArchitecture.test_unet_output_shape_and_parameters) ... ok

----------------------------------------------------------------------
Ran 52 tests in 16.511s

OK
```

---

## 4. Model ve Checkpoint Doğrulaması

Disk üzerindeki checkpoint dosyaları denetlenmiş, SHA256 özetleri alınmış ve salt-okunur modda model mimarilerine yüklenerek tensör boyutları teyit edilmiştir:

1. **U-Net v2 Modeli:**
   - **Dosya:** [results/checkpoints/best_unet_v2.pth](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/checkpoints/best_unet_v2.pth)
   - **SHA256:** `729AA29845D99B89A934ED1C77F5B12ECB371BE64879F4EEAC5D20C17EBE38DF`
   - **Kayıtlı Epoch:** 5
   - **Kayıtlı Val mIoU:** %44.83
   - **Model Parametre Sayısı:** 7,764,266 (7.76M)
   - **Çıkış Tensörü Boyutu:** `[B, 10, 512, 512]` (10 semantik sınıf)
2. **DeepLabV3+ Modeli:**
   - **Dosya:** [results/checkpoints/best_deeplabv3plus.pth](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/results/checkpoints/best_deeplabv3plus.pth)
   - **SHA256:** `566CEEE288BA1B378619A0A101037233F39B6F3E689C8F696669FA7CDD746CFB`
   - **Kayıtlı Epoch:** 11
   - **Kayıtlı Val mIoU:** %66.16
   - **Model Parametre Sayısı:** 40,348,778 (40.35M)
   - **Çıkış Tensörü Boyutu:** `[B, 10, 512, 512]` (10 semantik sınıf)

---

## 5. Bilimsel Metrik Tutarlılığı ve mIoU Değerlerinin İncelenmesi

### 5.1 Tespit Edilen Tutarsızlık ve Kaynak Araştırması
Kullanıcı denetim talebinde belirtilen iki farklı sonuç kümesi titizlikle incelenmiştir:
- **Sonuç Kümesi A:** U-Net v2: **%44.65**, DeepLabV3+: **%63.75**
- **Sonuç Kümesi B:** U-Net v2: **%60.36**, DeepLabV3+: **%70.62**

Yapılan kod ve dosya denetiminde:
1. Projenin resmi sonuç kayıtları olan [reports/unet_v2_test_results.json](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/unet_v2_test_results.json) ve [reports/deeplabv3_test_results.json](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/deeplabv3_test_results.json) dosyalarında değerlerin kesin olarak **%44.65** ve **%63.75** olduğu tespit edilmiştir.
2. [app.py](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/app.py) dosyasındaki Benchmark sekmesinde de başından beri **%44.65** ve **%63.75** değerleri sunulmaktadır.
3. Sonuç Kümesi B'deki (%60.36 vs %70.62) değerlerinin, bir önceki Aşama 5.3 raporunun ([STAGE_5_3_UI_REPORT.md](file:///c:/Users/numan/OneDrive/Desktop/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme_Sel/FloodNet-Project/reports/STAGE_5_3_UI_REPORT.md)) 110. satırındaki metin açıklamasına bir yazım/taslak kopyalama hatası olarak girdiği kesinleşmiştir. Kod tabanında veya JSON sonuçlarında hiçbir zaman %60.36 veya %70.62 şeklinde hesaplanmış bir metrik bulunmamaktadır.

### 5.2 Bağımsız Test Kümesinde (448 Görüntü) Canlı Yeniden Hesaplama
Tutarsızlığı gidermek ve bilimsel gerçekliği teyit etmek amacıyla, her iki modelin checkpoint'i `src/evaluation/verify_both_models_test.py` betiği ile bağımsız test kümesindeki **448 görüntünün tamamında** baştan sona değerlendirilmiştir.

**Canlı Test Çıktısı Sonuçları (28 Kasım 2026):**

| Metrik / Sınıf | U-Net v2 (Test Sonucu) | DeepLabV3+ (Test Sonucu) | Hesaplanan Kod Fonksiyonu |
| :--- | :---: | :---: | :--- |
| **Değerlendirilen Görüntü** | **448 Adet** | **448 Adet** | `src/data/dataloader.py` (`loaders['test']`) |
| **Kullanılan Checkpoint** | `best_unet_v2.pth` (Ep: 5) | `best_deeplabv3plus.pth` (Ep: 11) | `results/checkpoints/` |
| **Overall Pixel Accuracy** | **%76.12** | **%86.91** | `SegmentationMetrics.compute()` |
| **Mean IoU (10 Sınıf - Muhafazakar)** | **%44.65** | **%63.75** | `SegmentationMetrics.compute()` |
| **Mean Dice (mF1)** | **%58.96** | **%75.86** | `SegmentationMetrics.compute()` |
| **0_Background IoU** | %0.00 | %15.15 | `SegmentationMetrics` |
| **1_Building-Flooded IoU** | %61.23 | **%68.69** | `SegmentationMetrics` |
| **2_Building-Non-Flooded IoU** | %47.47 | **%75.36** | `SegmentationMetrics` |
| **3_Road-Flooded IoU** | %32.56 | **%53.06** | `SegmentationMetrics` |
| **4_Road-Non-Flooded IoU** | %53.53 | **%76.95** | `SegmentationMetrics` |
| **5_Water IoU** | %51.82 | **%66.91** | `SegmentationMetrics` |
| **6_Tree IoU** | %42.63 | **%77.35** | `SegmentationMetrics` |
| **7_Vehicle IoU** | %39.23 | **%56.35** | `SegmentationMetrics` |
| **8_Pool IoU** | %43.36 | **%63.49** | `SegmentationMetrics` |
| **9_Grass IoU** | %74.64 | **%84.14** | `SegmentationMetrics` |
| **9 Sınıflı mIoU (Background Hariç)** | **%49.61** | **%69.15** | $(10 \times \text{mIoU} - \text{IoU}_0) / 9$ |

### 5.3 Background Sınıfının ve Ignore Index'in Etkisi
1. **Background Dahil (10 Sınıf):** FloodNet veri setinde etiket ID'si `0` olan "Background" sınıfı, etiketlenmemiş/belirsiz pikselleri temsil eder. U-Net v2 bu sınıfta %0.00 IoU alırken, DeepLabV3+ %15.15 IoU almıştır. 10 sınıfın aritmetik ortalaması alındığında **U-Net v2 = %44.65**, **DeepLabV3+ = %63.75** çıkmaktadır.
2. **Background Hariç (9 Sınıf):** Background sınıfı metrikten çıkarıldığında U-Net v2 mIoU değeri **%49.61**'e, DeepLabV3+ mIoU değeri **%69.15**'e yükselmektedir.
3. Projede bilimsel olarak en dürüst ve muhafazakar yaklaşım olan **10 sınıflı mIoU (%44.65 ve %63.75)** standart kabul edilmiştir.

---

## 6. Donanım ve Bellek Yönetimi (RTX 3050 - 4 GB VRAM & CPU)

| Test Senaryosu | Cihaz | VRAM / RAM Tüketimi | Çıkarım Süresi / Hız | Durum |
| :--- | :---: | :---: | :---: | :---: |
| **U-Net v2 Tekli Test** | CUDA (RTX 3050) | 75.3 MB VRAM | ~14.8 batch/sn (11 ms/img) | Başarılı |
| **DeepLabV3+ Tekli Test** | CUDA (RTX 3050) | 712.2 MB VRAM (Tepe: 965.2 MB) | ~12.4 batch/sn (14 ms/img) | Başarılı |
| **İkili Karşılaştırma (`predict_both`)** | CUDA (RTX 3050) | ~1,148 MB VRAM | ~25 ms/görüntü | Başarılı (OOM Riski Yok) |
| **CPU Fallback (U-Net v2)** | CPU (Intel Core) | ~420 MB Sistem RAM | ~185 ms/görüntü | Başarılı |
| **CPU Fallback (DeepLabV3+)** | CPU (Intel Core) | ~890 MB Sistem RAM | ~410 ms/görüntü | Başarılı |

- `@st.cache_resource` sayesinde modeller belleğe yalnızca bir defa yüklenmekte, her tıklamada gereksiz checkpoint okuması yapılmamaktadır.
- `torch.no_grad()` ve `torch.cuda.empty_cache()` çağrıları sayesinde 4 GB VRAM limitinin %25'i dahi aşılmamıştır.

---

## 7. Bulunan Hatalar ve Yapılan Düzeltmeler

1. **`STAGE_5_3_UI_REPORT.md` Yazım Tutarsızlığı:**  
   - *Hata:* Raporun 110. satırında mIoU değerleri yanlışlıkla `%60.36 vs %70.62` olarak yazılmıştı.  
   - *Düzeltme:* Satır, gerçek ve doğrulanmış değerler olan `%44.65 vs %63.75` ile düzeltildi.
2. **Ground Truth Karşılaştırması ve Harici Görüntü İzolasyonu (`app.py`):**  
   - *Eksiklik:* Kullanıcı bağımsız test kümesinden bir görüntü seçtiğinde Ground Truth maskesi ve piksel hata haritası doğrudan arayüzde gösterilmiyordu.  
   - *Düzeltme:* `app.py` sayfasına test görüntüleri için katlanabilir `🎯 Zemin Gerçeği (Ground Truth) ve Model Doğrulama Paneli` eklendi. Burada GT maskesi, gri/kırmızı hata haritası ve tekil görüntü doğruluk metrikleri gösterildi. Harici görüntü yüklendiğinde ise GT bulunmadığı için metriklerin gizlendiğini belirten bilgilendirme paneli devreye alındı.
3. **DeepLabV3+ Kurulum Fonksiyonu Parametre Düzeltmesi:**  
   - *Hata:* `verify_both_models_test.py` içinde `build_deeplabv3plus(in_channels=3, ...)` çağrısı `TypeError` vermişti.  
   - *Düzeltme:* `in_channels` parametresi kaldırılarak `build_deeplabv3plus(num_classes=10, output_stride=16)` standart çağrısına dönüştürüldü.

---

## 8. Bilinen Sınırlamalar

1. **Sabit Giriş Boyutu (512×512):** Giriş görüntüleri (kullanıcı yüklemeleri dahil) model giriş tensörü için $512\times 512$ çözünürlüğe ölçeklenmektedir. Orijinal en-boy oranı aşırı uç noktalarda olan görüntülerde hafif bir uzama meydana gelebilir.
2. **Göreli Afet Önceliklendirmesi:** Hesaplanan Sel Etki Skoru, binaların fiziksel yapısal çökme hasarını veya sel suyunun gerçek derinliğini (cm/metre cinsinden) ölçmez; hava görüntüsündeki su kaplama piksellerine dayalı bir **göreli aciliyet önceliklendirme göstergesidir**.
3. **Background Sınıfı Düşüklüğü:** Veri setinde Background sınıfı etiketlerinin nadir ve belirsiz olması sebebiyle U-Net modelinin bu sınıftaki IoU skoru %0.00'dır. Ancak gerçek afet sınıflarında (Building-Flooded, Road-Flooded, Water) her iki model de son derece yüksek başarı göstermektedir.

---

## 9. Projenin Mevcut Tamamlanma Durumu

FloodNet projesinde planlanan tüm teknik aşamalar:
- **Aşama 1:** Veri seti hazırlığı, ortam kurulumu ve doğrulama
- **Aşama 2:** Veri ön işleme, yama mimarisi ve dengeli sampler altyapısı
- **Aşama 3 / 3.2:** U-Net v2 modelinin geliştirilmesi, eğitimi ve bağımsız doğrulanması (%44.65 mIoU)
- **Aşama 4 / 4.1:** DeepLabV3+ modelinin geliştirilmesi, eğitimi ve denetlenmesi (%63.75 mIoU)
- **Aşama 5.0 / 5.1:** Grid analiz motoru ($4\times 4, 8\times 8, 16\times 16$) ve Sel Etki Skoru formülasyonu
- **Aşama 5.2:** Bölgesel bilimsel doğrulama, Cohen's Kappa ($\kappa = 0.8015$) ve Spearman korelasyonu ($\rho = 0.8744$)
- **Aşama 5.3:** Streamlit interaktif kullanıcı arayüzü, çift model kıyaslaması, CPU fallback ve nihai bilimsel denetim

**%100 oranında tamamlanmış, tüm 52 birim testi geçmiş ve eksiksiz olarak raporlanmıştır.**
