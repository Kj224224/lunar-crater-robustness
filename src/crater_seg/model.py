"""Lightweight ResNet18-UNet model and BCE+Dice loss for 2-channel crater segmentation."""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet18UNet(nn.Module):
    """U-Net with a ResNet18 encoder outputting 2 channels: [crater_interior, crater_rim]."""

    def __init__(self, pretrained: bool = True, out_channels: int = 2):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        enc = resnet18(weights=weights)

        self.enc1 = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # /2, 64
        self.pool = enc.maxpool  # /4
        self.enc2 = enc.layer1  # /4, 64
        self.enc3 = enc.layer2  # /8, 128
        self.enc4 = enc.layer3  # /16, 256
        self.enc5 = enc.layer4  # /32, 512

        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)
        self.dec0 = DecoderBlock(32, 0, 32)
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        s5 = self.enc5(s4)

        d4 = self.dec4(s5, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, None)
        return self.head(d0)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    tgt = targets.float()
    num = 2.0 * torch.sum(probs * tgt, dim=(1, 2)) + eps
    den = torch.sum(probs + tgt, dim=(1, 2)) + eps
    return torch.mean(1.0 - num / den)


class CraterSegLoss(nn.Module):
    """Combined BCE + SoftDice loss across interior and rim channels (computed in fp32 for AMP safety)."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, rim_loss_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.rim_loss_weight = rim_loss_weight
        self.register_buffer("rim_pos_weight", torch.tensor([5.0], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        int_logits, rim_logits = logits_f[:, 0], logits_f[:, 1]
        int_tgt, rim_tgt = targets_f[:, 0], targets_f[:, 1]

        int_bce = F.binary_cross_entropy_with_logits(int_logits, int_tgt)
        int_dice = soft_dice_loss(int_logits, int_tgt)
        loss_int = self.bce_weight * int_bce + self.dice_weight * int_dice

        rim_bce = F.binary_cross_entropy_with_logits(rim_logits, rim_tgt, pos_weight=self.rim_pos_weight)
        rim_dice = soft_dice_loss(rim_logits, rim_tgt)
        loss_rim = self.bce_weight * rim_bce + self.dice_weight * rim_dice

        return loss_int + self.rim_loss_weight * loss_rim
