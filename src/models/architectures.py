"""
U-Net architectures for binary lobe segmentation. Outputs are sigmoid probabilities.
"""

import torch
import torch.nn as nn

from src.models.se_ppm import PyramidPoolingModule, SELayer

SUPERVISION_WEIGHTS = (0.4, 0.3, 0.2, 0.1)


class UpsampleConv(nn.Module):
    """Bilinear upsample + 3x3 conv — artifact-free alternative to ConvTranspose2d."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class DoubleConv(nn.Module):
    """Double convolution block: Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> Dropout."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """
    Classic U-Net for binary segmentation. Simple baseline without a pretrained encoder.
    """

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 1,
        base_channels: int = 64,
        dropout: float = 0.2,
        use_se: bool = False,
        use_ppm: bool = False,
        se_reduction: int = 16,
        ppm_bins: tuple = (1, 2, 3, 6),
        deep_supervision: bool = False,
        supervision_weights: tuple = SUPERVISION_WEIGHTS,
    ):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels (1 for binary lobe mask).
            base_channels: Base number of channels (default: 64).
            dropout: Dropout probability in the decoder (default: 0.2).
            use_se: Channel attention on the bottleneck input.
            use_ppm: Pyramid pooling on the bottleneck input, before squeeze-and-excitation.
            se_reduction: Reduction ratio for squeeze-and-excitation.
            ppm_bins: Pool sizes for pyramid pooling.
            deep_supervision: Extra 1x1 heads on decoder stages dec2, dec3, and dec4.
            supervision_weights: Loss weights for full resolution, then dec2, dec3, dec4.
        """
        super().__init__()
        self.deep_supervision = bool(deep_supervision)
        self.supervision_weights = tuple(float(weight) for weight in supervision_weights)
        if self.deep_supervision and len(self.supervision_weights) != 4:
            raise ValueError(
                "deep supervision expects 4 weights "
                f"(full, dec2, dec3, dec4), got {len(self.supervision_weights)}"
            )

        # Encoder (contracting path) - no dropout (keep features)
        self.enc1 = DoubleConv(in_channels, base_channels, dropout=0.0)
        self.enc2 = DoubleConv(base_channels, base_channels * 2, dropout=0.0)
        self.enc3 = DoubleConv(base_channels * 2, base_channels * 4, dropout=0.0)
        self.enc4 = DoubleConv(base_channels * 4, base_channels * 8, dropout=0.0)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        deep_channels = base_channels * 8
        self.ppm = PyramidPoolingModule(deep_channels, tuple(ppm_bins)) if use_ppm else None
        self.se = SELayer(deep_channels, se_reduction) if use_se else None

        # Bottleneck
        self.bottleneck = DoubleConv(deep_channels, base_channels * 16)

        # Decoder (expanding path) - add dropout for regularization
        self.up4 = UpsampleConv(base_channels * 16, base_channels * 8)
        self.dec4 = DoubleConv(base_channels * 16, base_channels * 8, dropout=dropout)

        self.up3 = UpsampleConv(base_channels * 8, base_channels * 4)
        self.dec3 = DoubleConv(base_channels * 8, base_channels * 4, dropout=dropout)

        self.up2 = UpsampleConv(base_channels * 4, base_channels * 2)
        self.dec2 = DoubleConv(base_channels * 4, base_channels * 2, dropout=dropout)

        self.up1 = UpsampleConv(base_channels * 2, base_channels)
        self.dec1 = DoubleConv(base_channels * 2, base_channels, dropout=dropout)

        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        self.aux_heads = None
        if self.deep_supervision:
            self.aux_heads = nn.ModuleList([
                nn.Conv2d(base_channels * 2, out_channels, kernel_size=1),
                nn.Conv2d(base_channels * 4, out_channels, kernel_size=1),
                nn.Conv2d(base_channels * 8, out_channels, kernel_size=1),
            ])

    def _decoder_features(
        self, x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))

        bottleneck_input = self.pool(enc4)
        if self.ppm is not None:
            bottleneck_input = self.ppm(bottleneck_input)
        if self.se is not None:
            bottleneck_input = self.se(bottleneck_input)
        bottleneck = self.bottleneck(bottleneck_input)

        dec4 = self.dec4(torch.cat([self.up4(bottleneck), enc4], dim=1))
        dec3 = self.dec3(torch.cat([self.up3(dec4), enc3], dim=1))
        dec2 = self.dec2(torch.cat([self.up2(dec3), enc2], dim=1))
        dec1 = self.dec1(torch.cat([self.up1(dec2), enc1], dim=1))
        return dec1, dec2, dec3, dec4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dec1, _, _, _ = self._decoder_features(x)
        return torch.sigmoid(self.final_conv(dec1))

    def forward_scales(
        self, x: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if not self.deep_supervision:
            raise ValueError("forward_scales requires deep_supervision=True")
        dec1, dec2, dec3, dec4 = self._decoder_features(x)
        full = torch.sigmoid(self.final_conv(dec1))
        coarser = tuple(
            torch.sigmoid(head(features))
            for head, features in zip(self.aux_heads, (dec2, dec3, dec4))
        )
        return full, coarser
