"""U-Net Mimarisi — FloodNet Semantik Segmentasyon.

Bu modül, Ronneberger ve ark. (2015) tarafından önerilen U-Net mimarisini
hava fotoğraflarında 10 sınıflı segmentasyon ve RTX 3050 (4 GB VRAM) donanım
optimizasyonuna uygun olarak uygular.

Mimari Bölümleri:
1. DoubleConv: İki adet ardışık [Conv2d 3x3 -> BatchNorm2d -> ReLU] bloğu.
2. Down (Encoder): MaxPool2d (2x2) ile mekânsal boyut küçültme ve DoubleConv.
3. Up (Decoder): Çift doğrusal (bilinear) veya ConvTranspose2d ile büyütme,
   ardından encoder'dan gelen atlama bağlantısı (skip connection) ile kanal
   birleştirme (concatenation) ve DoubleConv.
4. OutConv: Son katmanda 1x1 konvolüsyon ile 10 sınıflı logit haritası üretimi.

Girdi Tensörü:  [B, 3, H, W]
Çıktı Tensörü: [B, num_classes, H, W] (Logits)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """[Conv2d (3x3) -> BatchNorm2d -> ReLU] x 2 bloğu."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None) -> None:
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Down(nn.Module):
    """Encoder Aşaması: 2x2 MaxPool ile yarıya indirme ardından DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.mpconv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mpconv(x)


class Up(nn.Module):
    """Decoder Aşaması: Büyütme, Skip Connection birleştirme ve DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True) -> None:
        super().__init__()
        self.bilinear = bilinear
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        x1: Decoder'dan gelen önceki özellik haritası (büyütülecek).
        x2: Encoder'dan gelen skip connection özellik haritası.
        """
        x1 = self.up(x1)

        # Giriş boyutlarında tek sayılı fark varsa padding uygula
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        if diff_y != 0 or diff_x != 0:
            x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                            diff_y // 2, diff_y - diff_y // 2])

        # Skip connection: Kanal boyutunda (dim=1) birleştirme
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """1x1 Konvolüsyon ile sınıf sayısına eşleme."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """FloodNet için 10 sınıflı U-Net segmentasyon modeli."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        init_features: int = 32,
        bilinear: bool = True,
    ) -> None:
        """
        Args:
            in_channels: Giriş kanal sayısı (RGB için 3).
            num_classes: Çıktı sınıf sayısı (FloodNet için 10).
            init_features: İlk katman filtre sayısı (RTX 3050 4GB için 32 önerilir, ~7.8M parametre).
            bilinear: True ise çift doğrusal büyütme (daha az bellek ve parametre), False ise ConvTranspose2d.
        """
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        f = init_features

        # 1. Encoder (Aşağı Örnekleme)
        self.inc = DoubleConv(in_channels, f)                 # f = 32
        self.down1 = Down(f, f * 2)                           # 64
        self.down2 = Down(f * 2, f * 4)                       # 128
        self.down3 = Down(f * 4, f * 8)                       # 256
        factor = 2 if bilinear else 1
        self.down4 = Down(f * 8, f * 16 // factor)            # 512 // 2 = 256 (bilinear)

        # 2. Decoder (Yukarı Örnekleme ve Atlama Bağlantıları)
        self.up1 = Up(f * 16, f * 8 // factor, bilinear)
        self.up2 = Up(f * 8, f * 4 // factor, bilinear)
        self.up3 = Up(f * 4, f * 2 // factor, bilinear)
        self.up4 = Up(f * 2, f, bilinear)

        # 3. Çıkış Katmanı
        self.outc = OutConv(f, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder aşaması ve özellik haritalarının (skip connection) saklanması
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder aşaması ve skip connection birleştirmeleri
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Çıkış logit tensörü
        logits = self.outc(x)
        return logits

    def count_parameters(self) -> int:
        """Eğitilebilir parametre sayısını döndürür."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_unet(
    in_channels: int = 3,
    num_classes: int = 10,
    init_features: int = 32,
    bilinear: bool = True,
) -> UNet:
    """Yardımcı model üretim fonksiyonu."""
    return UNet(
        in_channels=in_channels,
        num_classes=num_classes,
        init_features=init_features,
        bilinear=bilinear,
    )
