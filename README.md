# Derin Öğrenme Tabanlı Sel Sonrası Görüntü Analizi ve Bölgesel Etki Önceliklendirme Sistemi

FloodNet Supervised v1.0 hava görüntüleri üzerinde **U-Net** ve **DeepLabV3+** ile piksel bazlı
segmentasyon; ardından bölgesel etkilenme oranına göre düşük / orta / yüksek etki önceliklendirmesi
ve iki modelin karşılaştırıldığı bir arayüz.

> **Durum: Tamamlandı (Aşama 5.3).** U-Net v2 ve DeepLabV3+ modelleri eğitildi, 448 görüntülük test
> kümesinde değerlendirildi (mIoU: U-Net v2 %44,6, DeepLabV3+ %63,7) ve Streamlit arayüzüne eklendi.

## Klasör yapısı

```
230542012_YMH463_Kodlar/
├── app.py                      # Streamlit arayüzü
├── kurulum.command             # Mac kurulumu (bir kez çalıştırılır)
├── baslat.command              # Arayüzü başlatır (Mac)
├── MAC_KURULUM.md              # Mac kurulum rehberi
├── requirements.txt            # Bağımlılıklar (Windows)
├── requirements-mac.txt        # Bağımlılıklar (Mac)
├── dataset.py, dataloader.py, preprocessing.py, augmentation.py   # src/ modüllerine kısayollar
├── data/
│   ├── raw/                    # Ham veri (veya FLOODNET_ROOT ile başka bir klasör)
│   ├── processed/512/          # 512×512 görüntü ve maskeler (depoda yok, Adım 3)
│   └── splits/                 # Eşleşen görüntü-maske listeleri (<split>_pairs.csv)
├── models/                     # Model mimarileri (ağırlıklar results/checkpoints/ altında)
│   ├── unet/unet.py            # U-Net
│   └── deeplabv3/deeplabv3.py  # DeepLabV3+ (ResNet-50 + ASPP)
├── src/
│   ├── config.py               # Yol ayarları (FLOODNET_ROOT desteği)
│   ├── data/                   # İndirme, inceleme, sınıf tanımları, Dataset ve DataLoader
│   ├── preprocessing/          # 512×512 önbellekleme, veri artırma, sınıf ağırlıkları
│   ├── training/               # Eğitim betikleri, kayıp fonksiyonları, metrikler
│   ├── evaluation/             # Test değerlendirmesi, karışıklık matrisi, checkpoint doğrulama
│   ├── inference/              # Model yükleme ve tahmin
│   ├── analysis/               # Izgara analizi, sel etki skoru, bölgesel model karşılaştırması
│   ├── visualization/          # Isı haritası, arayüz bileşenleri, rapor üretimi
│   └── utils/                  # Ortam ve GPU kontrolleri
├── results/
│   ├── checkpoints/            # Eğitilmiş ağırlıklar (depoda yok, Adım 2)
│   ├── figures/                # Eğitim eğrileri, tahmin örnekleri, karışıklık matrisleri
│   └── *_training_history.json # Eğitim geçmişleri
├── reports/                    # Veri seti, model ve doğrulama raporları
└── tests/                      # Birim testleri (unittest)
```

## Depoda / zip'te bulunmayan klasörler

Dosya boyutunu küçük tutmak için aşağıdaki üç klasör GitHub deposuna ve zip dosyasına **dahil edilmemiştir**
(`.gitignore` içinde tanımlıdır). Projeyi kullanmadan önce yeniden oluşturulmaları gerekir:

| Klasör | Boyut | İçerik | Nasıl elde edilir? |
|---|---:|---|---|
| `.venv/` | ~1,1 GB | Python kütüphaneleri | [Adım 1](#adım-1-python-ortamını-kurma) |
| `results/checkpoints/` | ~831 MB | Eğitilmiş modeller (`.pth`) | [Adım 2](#adım-2-eğitilmiş-modelleri-ekleme) |
| `data/processed/512/` | ~308 MB | 512×512 görüntü ve maskeler | [Adım 3](#adım-3-veri-setini-hazırlama) |

Neye ihtiyacınız var?

| Amaç | Adım 1 | Adım 2 | Adım 3 |
|---|:---:|:---:|:---:|
| Arayüzde kendi fotoğrafınızı analiz etmek | ✔ | ✔ | – |
| Arayüzde "Test Kümesi" görüntülerini kullanmak | ✔ | ✔ | ✔ |
| Modelleri yeniden eğitmek | ✔ | – | ✔ |

## Kurulum

Tüm komutlar proje klasörünün içinde (`app.py` dosyasının bulunduğu yerde) çalıştırılır. Python 3.12 önerilir.

### Adım 1: Python ortamını kurma

**Mac (Apple Silicon):** Terminal'de proje klasörüne girip kurulum betiğini bir kez çalıştırın.
Betik gerekirse `uv` ve Python 3.12'yi de kurar; internet bağlantısı gerekir.

```bash
bash kurulum.command
```

Modeller henüz eklenmediyse betik model testini atlar, kurulum yine tamamlanır.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # NVIDIA GPU için
pip install -r requirements.txt
pip install streamlit pandas
python -m src.utils.check_env      # ortam kontrolü
```

NVIDIA ekran kartı yoksa üçüncü satır yerine `pip install torch torchvision` kullanın.

### Adım 2: Eğitilmiş modelleri ekleme

Arayüz şu iki dosyayı kullanır. Dosya adları birebir aynı olmalıdır:

```
results/checkpoints/best_unet_v2.pth          (~52 MB)
results/checkpoints/best_deeplabv3plus.pth    (~485 MB)
```

**Seçenek A – Hazır modelleri kopyalama (önerilen):** Dosyaları proje sahibinden alın, klasörü oluşturup içine kopyalayın.

```bash
mkdir -p results/checkpoints
```

**Seçenek B – Yeniden eğitme:** Önce Adım 3'ü tamamlayın. NVIDIA GPU önerilir (proje RTX 3050 4 GB ile
geliştirildi); Mac'te eğitim işlemcide çalışır ve çok yavaştır. Sonuçlar rapordaki değerlerden biraz farklı çıkabilir.

```bash
# Yalnızca Mac: eğitim için gereken ek paket
~/.local/bin/uv pip install --python .venv/bin/python albumentations
source .venv/bin/activate

# Mac ve Windows
python -m src.training.train_unet_improved     # best_unet_v2.pth
python -m src.training.train_deeplabv3         # best_deeplabv3plus.pth
```

### Adım 3: Veri setini hazırlama

Ham veri seti ~13 GB'tır; zip ve açılmış hâli için ~30 GB boş alan gerekir. Veriyi proje klasörünün dışında tutmak önerilir.

Mac:

```bash
source .venv/bin/activate
export FLOODNET_ROOT="$HOME/Datasets/FloodNet"
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
$env:FLOODNET_ROOT = "C:\Datasets\FloodNet"
```

Ardından aynı terminal penceresinde:

```bash
python -m src.data.download --info             # boyutu ve hedef klasörü gösterir
python -m src.data.download --yes              # indirir ve açar
python -m src.preprocessing.cache_dataset      # data/processed/512 klasörünü oluşturur
```

Son komut 1445 eğitim, 450 doğrulama ve 448 test çiftini 512×512 boyutunda kaydeder. Bittikten sonra ham veri
arayüz ve eğitim için gerekmez.

## Arayüzü çalıştırma

**Mac:**

```bash
bash baslat.command
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

Tarayıcıda http://localhost:8501 açılır. Kapatmak için terminalde `Ctrl + C` tuşlarına basın.

## Sık karşılaşılan sorunlar

| Mesaj | Çözüm |
|---|---|
| `Sanal ortam bulunamadi` | Adım 1'i uygulayın. |
| `checkpoint dosyası bulunamadı` | Adım 2'yi uygulayın; dosya adlarını kontrol edin. |
| `Test görüntüsü dizini bulunamadı` | Adım 3'ü uygulayın veya arayüzde kendi fotoğrafınızı yükleyin. |
| `name 'A' is not defined` | `albumentations` eksik; Adım 2, Seçenek B'deki ek paketi kurun. |

## Testler

```bash
python -m unittest discover -s tests -t . -v
```

Testlerin tamamı için modeller, işlenmiş veri ve `albumentations` gerekir; eksiklerse ilgili testler hata verir.

Veri seti incelemesinin ayrıntıları: [reports/DATASET_REPORT.md](reports/DATASET_REPORT.md)

## Veri seti

Projede **FloodNet Supervised v1.0** veri seti kullanılmaktadır. FloodNet, Harvey Kasırgası sonrasında
DJI Mavic Pro insansız hava araçlarıyla çekilmiş yüksek çözünürlüklü görüntülerden ve bunların piksel
bazlı semantik segmentasyon maskelerinden oluşur.

**Bağlantılar**

- Veri seti (resmî GitHub deposu): https://github.com/BinaLab/FloodNet-Supervised_v1.0
- Doğrudan indirme: [Dropbox](https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc?rlkey=ao2493wzl1cltonowjdbrnp7f&e=2&dl=0) (~13,06 GB)
- Makale: https://ieeexplore.ieee.org/document/9460988

**İçerik:** 2343 görüntü-maske çifti; görüntüler JPG (4000×3000 veya 4592×3072), maskeler tek kanallı PNG.

| Bölüm | Görüntü sayısı |
|---|---:|
| Eğitim (train) | 1445 |
| Doğrulama (val) | 450 |
| Test | 448 |

**Sınıflar (10 adet)**

| ID | Sınıf | Açıklama |
|:---:|---|---|
| 0 | Background | Arka plan |
| 1 | Building-Flooded | Selden etkilenmiş bina |
| 2 | Building-Non-Flooded | Selden etkilenmemiş bina |
| 3 | Road-Flooded | Su altında kalmış yol |
| 4 | Road-Non-Flooded | Su altında kalmamış yol |
| 5 | Water | Su |
| 6 | Tree | Ağaç |
| 7 | Vehicle | Araç |
| 8 | Pool | Havuz |
| 9 | Grass | Çim |

**Lisans:** [CDLA-Permissive-1.0](https://cdla.io/permissive-1-0/)

**Kaynak:** M. Rahnemoonfar ve ark., "FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood
Scene Understanding", *IEEE Access*, 9, 89644-89654, 2021. DOI: 10.1109/ACCESS.2021.3090981
