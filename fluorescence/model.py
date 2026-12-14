"""Five-scale reproduction candidate; connection details are assumptions.

The downsampling path uses unweighted encoder features. Attention acts on
the four skip features and on the bottleneck. Output is binary LOGITS.
"""

import torch
from torch import nn
from torch.nn import functional as F


EXPERIMENTS = {
    "E0": ("none", False),
    "E1": ("se", False),
    "E2": ("se", True),
    "E1b": ("cbam", False),
}


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        layers = []
        for i in range(3):
            layers.extend([
                nn.Conv2d(in_channels if i == 0 else out_channels,
                          out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
            ])
        super().__init__(*layers)


class SpatialAttention(nn.Module):
    """CBAM spatial branch: channel average/max -> 7x7 -> sigmoid."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        summary = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)
        return x * self.conv(summary).sigmoid()


class ChannelAttention(nn.Module):
    """SE uses ONLY global average pooling; CBAM also uses global maximum."""

    def __init__(self, channels, kind="se", reduction=16):
        super().__init__()
        if kind not in ("se", "cbam"):
            raise ValueError("channel attention must be se or cbam")
        self.kind = kind
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                                 nn.Conv2d(hidden, channels, 1))

    def forward(self, x):
        weights = self.mlp(x.mean((2, 3), keepdim=True))
        if self.kind == "cbam":
            weights = weights + self.mlp(x.amax((2, 3), keepdim=True))
        return x * weights.sigmoid()


class FluorescenceUNet(nn.Module):
    channels = (16, 32, 64, 128, 256)

    def __init__(self, experiment="E0"):
        super().__init__()
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {experiment}")
        self.experiment = experiment
        self.attention_kind, self.red_gate = EXPERIMENTS[experiment]
        self.encoder = nn.ModuleList([
            ConvBlock(3 if i == 0 else self.channels[i - 1], c)
            for i, c in enumerate(self.channels)
        ])
        self.attention = nn.ModuleList([
            nn.Identity() if self.attention_kind == "none" else
            SpatialAttention() if i < 2 else ChannelAttention(c, self.attention_kind)
            for i, c in enumerate(self.channels)
        ])
        self.decoder = nn.ModuleList([
            ConvBlock(384, 128), ConvBlock(192, 64),
            ConvBlock(96, 32), ConvBlock(48, 16),
        ])
        self.head = nn.Conv2d(16, 1, 1)
        self.red = nn.Conv2d(1, 1, 3, padding=1) if self.red_gate else None
        if self.red is not None:
            # Engineering initialization, not a parameter confirmed by the author.
            nn.init.zeros_(self.red.weight)
            nn.init.constant_(self.red.bias, 2.0)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 16:
            raise ValueError("Expected N x 3 x H x W RGB, H and W >= 16")
        skips = []
        z = x
        for i, block in enumerate(self.encoder):
            z = block(z)
            skips.append(self.attention[i](z))
            if i < 4:
                z = F.max_pool2d(z, 2)
        z = skips[-1]
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            # https://docs.pytorch.org/docs/2.4/generated/torch.nn.functional.interpolate.html
            z = F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            z = block(torch.cat((z, skip), 1))
        logits = self.head(z)
        if self.red is not None:
            gate_logits = self.red(x[:, :1])  # raw R/255, not R/B
            # sigmoid(result) == sigmoid(logits) * sigmoid(gate_logits).
            # Equivalent logits avoid clamping probabilities before BCE.
            denominator = torch.logsumexp(torch.stack(
                (torch.zeros_like(logits), logits, gate_logits)), dim=0)
            logits = logits + gate_logits - denominator
        return logits


def segmentation_loss(logits, target, valid, bce_weight=1.0, dice_weight=1.0):
    """Per-image valid-pixel BCE + soft Dice; padding has exactly zero weight."""
    if logits.shape != target.shape or logits.shape != valid.shape:
        raise ValueError("logits, target and valid must have identical shapes")
    dims = (1, 2, 3)
    valid = valid.to(logits.dtype)
    counts = valid.sum(dims)
    if (counts == 0).any():
        raise ValueError("Every image needs at least one valid pixel")
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none")
           * valid).sum(dims) / counts
    probability = logits.sigmoid() * valid
    truth = target * valid
    dice = (2 * (probability * truth).sum(dims) + 1e-6) / (
        probability.sum(dims) + truth.sum(dims) + 1e-6)
    return (bce_weight * bce + dice_weight * (1 - dice)).mean()
