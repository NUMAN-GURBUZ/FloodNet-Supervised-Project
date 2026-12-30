# Otomatik Veri Seti İnceleme Özeti

- Tarih: 2026-11-28 15:24
- Kök klasör: `C:\Datasets\FloodNet\FloodNet-Supervised_v1.0`

## Keşfedilen klasörler

| Klasör | Split | Rol | Dosya | Uzantılar | Örnek mod | Çelişki |
|---|---|---|---|---|---|---|
| `test\test-label-img` | test | mask | 448 | {'.png': 448} | L | - |
| `test\test-org-img` | test | image | 448 | {'.jpg': 448} | RGB | - |
| `train\train-label-img` | train | mask | 1445 | {'.png': 1445} | L | - |
| `train\train-org-img` | train | image | 1445 | {'.jpg': 1445} | RGB | - |
| `val\val-label-img` | val | mask | 450 | {'.png': 450} | L | - |
| `val\val-org-img` | val | image | 450 | {'.jpg': 450} | RGB | - |

## Eşleşme durumu

| Split | Eşleşen çift | Maskesiz görüntü | Görüntüsüz maske | Tekrarlı anahtar |
|---|---|---|---|---|
| test | 448 | 0 | 0 | 0 |
| train | 1445 | 0 | 0 | 0 |
| val | 450 | 0 | 0 | 0 |

Split'ler arası ortak dosya adı (sızıntı kontrolü): yok

## Sınıf dağılımı

### test (448 çift, maske modları: {'L': 448}, çözünürlükler: {'4000x3000': 383, '4592x3072': 65})

| Değer | Aday sınıf | Piksel % | Görüntü sayısı | Görüntü % |
|---|---|---|---|---|
| 0 | Background | 2.143 | 40 | 8.9 |
| 1 | Building-Flooded | 1.868 | 47 | 10.5 |
| 2 | Building-Non-Flooded | 3.392 | 173 | 38.6 |
| 3 | Road-Flooded | 2.529 | 49 | 10.9 |
| 4 | Road-Non-Flooded | 5.904 | 234 | 52.2 |
| 5 | Water | 10.914 | 183 | 40.8 |
| 6 | Tree | 17.842 | 364 | 81.2 |
| 7 | Vehicle | 0.165 | 166 | 37.1 |
| 8 | Pool | 0.192 | 96 | 21.4 |
| 9 | Grass | 55.051 | 414 | 92.4 |

### train (1445 çift, maske modları: {'L': 1445}, çözünürlükler: {'4000x3000': 1228, '4592x3072': 217})

| Değer | Aday sınıf | Piksel % | Görüntü sayısı | Görüntü % |
|---|---|---|---|---|
| 0 | Background | 1.735 | 98 | 6.8 |
| 1 | Building-Flooded | 1.790 | 149 | 10.3 |
| 2 | Building-Non-Flooded | 3.217 | 540 | 37.4 |
| 3 | Road-Flooded | 3.142 | 162 | 11.2 |
| 4 | Road-Non-Flooded | 5.430 | 711 | 49.2 |
| 5 | Water | 11.121 | 668 | 46.2 |
| 6 | Tree | 17.463 | 1156 | 80.0 |
| 7 | Vehicle | 0.183 | 496 | 34.3 |
| 8 | Pool | 0.208 | 331 | 22.9 |
| 9 | Grass | 55.711 | 1331 | 92.1 |

### val (450 çift, maske modları: {'L': 450}, çözünürlükler: {'4000x3000': 380, '4592x3072': 70})

| Değer | Aday sınıf | Piksel % | Görüntü sayısı | Görüntü % |
|---|---|---|---|---|
| 0 | Background | 2.284 | 34 | 7.6 |
| 1 | Building-Flooded | 1.989 | 49 | 10.9 |
| 2 | Building-Non-Flooded | 2.834 | 167 | 37.1 |
| 3 | Road-Flooded | 2.841 | 53 | 11.8 |
| 4 | Road-Non-Flooded | 5.791 | 230 | 51.1 |
| 5 | Water | 11.294 | 208 | 46.2 |
| 6 | Tree | 18.662 | 362 | 80.4 |
| 7 | Vehicle | 0.177 | 151 | 33.6 |
| 8 | Pool | 0.193 | 104 | 23.1 |
| 9 | Grass | 53.936 | 416 | 92.4 |

## Değerlendirme

- Sınıf dengesizliği [test]: %1.0 altı sınıflar: 7:Vehicle (%0.17), 8:Pool (%0.19).
- [test] en sık / en nadir sınıf piksel oranı: 333x.
- [test] birden fazla görüntü çözünürlüğü var: {'4000x3000': 383, '4592x3072': 65}.
- Sınıf dengesizliği [train]: %1.0 altı sınıflar: 7:Vehicle (%0.18), 8:Pool (%0.21).
- [train] en sık / en nadir sınıf piksel oranı: 304x.
- [train] birden fazla görüntü çözünürlüğü var: {'4000x3000': 1228, '4592x3072': 217}.
- Sınıf dengesizliği [val]: %1.0 altı sınıflar: 7:Vehicle (%0.18), 8:Pool (%0.19).
- [val] en sık / en nadir sınıf piksel oranı: 305x.
- [val] birden fazla görüntü çözünürlüğü var: {'4000x3000': 380, '4592x3072': 70}.
- Sel ayrımı: değer 1 (aday 'Building-Flooded') 245 etiketli görüntüde bulundu.
- Sel ayrımı: değer 3 (aday 'Road-Flooded') 264 etiketli görüntüde bulundu.

## Görseller

- `C:\Users\numan\OneDrive\Desktop\Görüntü_İşleme_Sel\FloodNet-Project\results\figures\samples_test.png`
- `C:\Users\numan\OneDrive\Desktop\Görüntü_İşleme_Sel\FloodNet-Project\results\figures\samples_train.png`
- `C:\Users\numan\OneDrive\Desktop\Görüntü_İşleme_Sel\FloodNet-Project\results\figures\samples_val.png`
- `C:\Users\numan\OneDrive\Desktop\Görüntü_İşleme_Sel\FloodNet-Project\results\figures\class_distribution.png`
