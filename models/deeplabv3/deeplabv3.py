"""DeepLabV3+ Mimarisi — FloodNet Semantik Segmentasyon.

Bu modül, Chen ve ark. (2018) tarafından önerilen DeepLabV3+ mimarisini
ResNet-50 omurgası (backbone), Atrous Spatial Pyramid Pooling (ASPP) ve
Decoder modülü ile RTX 3050 (4 GB VRAM) donanım optimizasyonuna uygun olarak uygular.

Mimari Bölümleri:
1. ResNet-50 Backbone:
   - Dilation (atrous convolution) ile output_stride=16 veya output_stride=8 desteği.
   - Low-level features: Layer 1 çıkışı (256 kanal, 1/4 çözünürlük).
   - High-level features: Layer 4 çıkışı (2048 kanal, 1/16 çözünürlük).
2. ASPP (Atrous Spatial Pyramid Pooling):
   - 1x1 Conv (256)
   - 3x3 Atrous Conv (rate=6, 256)
   - 3x3 Atrous Conv (rate=12, 256)
   - 3x3 Atrous Conv (rate=18, 256)
   - Global Average Pooling -> 1x1 Conv (256) -> Bilinear Upsample
   - Concat (5 x 256 = 1280) -> 1x1 Conv (256) -> BatchNorm -> ReLU -> Dropout
3. Decoder:
   - Low-level features 1x1 Conv ile 48 kanala indirgenir.
   - ASPP çıkışı 4x büyütülür (bilinear).
   - [ASPP (256) + Low-Level (48)] concat -> 304 kanal.
   - 3x3 Conv -> BN -> ReLU x 2 -> 256 kanal.
   - Son 1x1 Conv ile num_classes (10) logit üretimi.
   - Orijinal görüntü boyutuna (4x) bilinear büyütme.

Girdi Tensörü:  [B, 3, H, W]
Çıktı Tensörü: [B, num_classes, H, W] (Logits)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ASPPConv(nn.Sequential):
    """Atrous (Dilated) Konvolüsyon Bloğu: Conv2d -> BatchNorm2d -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ASPPPooling(nn.Sequential):
    """Global Ortalama Havuzlama (Image Pooling) Bloğu."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling Modülü."""

    def __init__(
        self,
        in_channels: int = 2048,
        atrous_rates: tuple[int, int, int] = (6, 12, 18),
        out_channels: int = 256,
        dropout_p: float = 0.5,
    ) -> None:
        super().__init__()
        modules = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        ]

        rates = tuple(atrous_rates)
        for rate in rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = [conv(x) for conv in self.convs]
        res = torch.cat(res, dim=1)
        return self.project(res)


class DeepLabV3PlusDecoder(nn.Module):
    """DeepLabV3+ Decoder Modülü: Düşük seviyeli ve yüksek seviyeli özellikleri kaynaştırır."""

    def __init__(
        self,
        low_level_channels: int = 256,
        aspp_channels: int = 256,
        num_classes: int = 10,
        low_level_reduced_channels: int = 48,
    ) -> None:
        super().__init__()
        # Düşük seviyeli özellikleri (ResNet Layer 1) sıkıştırma
        self.project_low = nn.Sequential(
            nn.Conv2d(low_level_channels, low_level_reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(low_level_reduced_channels),
            nn.ReLU(inplace=True),
        )

        # Birleşik özellik haritasını işleme (48 + 256 = 304)
        total_channels = low_level_reduced_channels + aspp_channels
        self.classifier = nn.Sequential(
            nn.Conv2d(total_channels, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x_aspp: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        x_low = self.project_low(x_low)
        # ASPP çıkışını low-level boyutuna (1/4 çözünürlük) büyüt
        x_aspp = F.interpolate(x_aspp, size=x_low.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x_aspp, x_low], dim=1)
        return self.classifier(x)


class DeepLabV3Plus(nn.Module):
    """ResNet-50 Omurgalı DeepLabV3+ Semantik Segmentasyon Modeli."""

    def __init__(
        self,
        num_classes: int = 10,
        pretrained_backbone: bool = True,
        output_stride: int = 16,
        aspp_rates: tuple[int, int, int] = (6, 12, 18),
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.output_stride = output_stride

        # 1. ResNet-50 Omurgasını Yükle
        if pretrained_backbone:
            weights = models.ResNet50_Weights.DEFAULT
        else:
            weights = None

        resnet = models.resnet50(weights=weights)

        # İlk stem katmanları (1/4 çözünürlük)
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )

        # Layer 1: Low-level features (256 kanal, 1/4 çözünürlük)
        self.layer1 = resnet.layer1

        # Layer 2: 1/8 çözünürlük (512 kanal)
        self.layer2 = resnet.layer2

        # Output Stride = 16 için:
        # Layer 3: stride=2, dilation=1 -> 1/16 çözünürlük (1024 kanal)
        # Layer 4: stride=1, dilation=2 -> 1/16 çözünürlük (2048 kanal)
        if output_stride == 16:
            self.layer3 = resnet.layer3
            self.layer4 = self._make_dilated_layer(resnet.layer4, dilation=2)
            rates = aspp_rates
        elif output_stride == 8:
            self.layer3 = self._make_dilated_layer(resnet.layer3, dilation=2)
            self.layer4 = self._make_dilated_layer(resnet.layer4, dilation=4)
            rates = (12, 24, 36)
        else:
            raise ValueError(f"Desteklenmeyen output_stride: {output_stride}. Yalnızca 8 veya 16 olmalıdır.")

        # 2. ASPP Modülü (2048 -> 256)
        self.aspp = ASPP(in_channels=2048, atrous_rates=rates, out_channels=256)

        # 3. Decoder Modülü
        self.decoder = DeepLabV3PlusDecoder(
            low_level_channels=256,
            aspp_channels=256,
            num_classes=num_classes,
            low_level_reduced_channels=48,
        )

    def _make_dilated_layer(self, layer: nn.Sequential, dilation: int) -> nn.Sequential:
        """ResNet bloğunun stride'ını 1 yaparak dilated conv uygular."""
        for name, block in layer.named_children():
            # İlk bottleneck bloğundaki downsample stride'ını 1 yap
            if block.downsample is not None:
                block.downsample[0].stride = (1, 1)
            # 3x3 evrişimi dilated yap
            block.conv2.stride = (1, 1)
            block.conv2.dilation = (dilation, dilation)
            block.conv2.padding = (dilation, dilation)
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        # Stem ve Low-level
        x_stem = self.stem(x)
        x_low = self.layer1(x_stem)  # 256 kanal, 1/4

        # High-level
        x = self.layer2(x_low)       # 512 kanal, 1/8
        x = self.layer3(x)           # 1024 kanal, 1/16
        x = self.layer4(x)           # 2048 kanal, 1/16

        # ASPP
        x_aspp = self.aspp(x)        # 256 kanal, 1/16

        # Decoder
        x_dec = self.decoder(x_aspp, x_low)  # num_classes kanal, 1/4

        # Orijinal boyuta büyütme (1/4 -> 1/1)
        out = F.interpolate(x_dec, size=input_size, mode="bilinear", align_corners=False)
        return out


def build_deeplabv3plus(
    num_classes: int = 10,
    pretrained_backbone: bool = True,
    output_stride: int = 16,
) -> DeepLabV3Plus:
    """DeepLabV3+ model nesnesini oluşturur ve döndürür."""
    return DeepLabV3Plus(
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
        output_stride=output_stride,
    )


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Modelin toplam ve eğitilebilir parametre sayılarını hesaplar."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone = sum(
        p.numel()
        for name, p in model.named_parameters()
        if "stem" in name or "layer" in name
    )
    head = total - backbone
    return {
        "total": total,
        "trainable": trainable,
        "backbone": backbone,
        "aspp_decoder_head": head,
    }
