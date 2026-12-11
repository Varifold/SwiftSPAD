"""Residual U-Net, the baseline backbone of the SwiftSPAD paper.

Layer names match the original training code, so checkpoints trained with it can be loaded after
``swiftspad convert`` (which only moves the keys under ``backbone.``).
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import BACKBONES


class DoubleConvRes(nn.Module):
    """Two 3x3 conv-BN layers with a residual connection (1x1 conv when the width changes)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.residual_conv = (nn.Identity() if in_channels == out_channels
                              else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual_conv(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual
        return self.relu(out)


@BACKBONES.register("unet")
class UNet(nn.Module):
    """U-Net with residual double-conv blocks.

    Args:
        in_channels: input channels (filled in automatically from the frontend).
        depths: widths of the encoder levels; there are ``len(depths) - 1`` poolings.
        out_channels: output channels (1 for grayscale).
        upscale: integer factor by which a final transposed convolution enlarges the output. Use it when the
            frontend has a stride > 1 (it is filled in automatically in that case).
        final_activation: ``"sigmoid"`` (as in the paper) or ``None``.
    """

    def __init__(self, in_channels: int, depths: Sequence[int] = (64, 128, 256), out_channels: int = 1,
                 upscale: int = 1, final_activation: Optional[str] = "sigmoid"):
        super().__init__()
        if final_activation not in (None, "none", "sigmoid"):
            raise ValueError(f"final_activation must be 'sigmoid' or None, got {final_activation!r}")
        self.upscale = int(upscale)
        self.final_activation = None if final_activation in (None, "none") else final_activation

        self.entry_conv = nn.Identity()

        widths = [int(in_channels)] + [int(d) for d in depths]
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        for i in range(len(widths) - 1):
            self.encoders.append(DoubleConvRes(widths[i], widths[i + 1]))
            if i < len(widths) - 2:
                self.pools.append(nn.MaxPool2d(2))

        self.upsamplers = nn.ModuleList()
        self.decoders = nn.ModuleList()
        reversed_widths = widths[::-1]
        for i in range(len(reversed_widths) - 2):
            self.upsamplers.append(nn.ConvTranspose2d(reversed_widths[i], reversed_widths[i + 1], kernel_size=2, stride=2))
            self.decoders.append(DoubleConvRes(reversed_widths[i + 1] * 2, reversed_widths[i + 1]))

        if self.upscale > 1:
            self.final_upsampler = nn.ConvTranspose2d(widths[1], widths[0], kernel_size=self.upscale, stride=self.upscale)
            self.final_decoder_block = DoubleConvRes(widths[0], widths[0])
            self.final_conv = nn.Conv2d(widths[0], out_channels, kernel_size=1, bias=True)
        else:
            self.final_upsampler = nn.Identity()
            self.final_decoder_block = nn.Identity()
            self.final_conv = nn.Conv2d(widths[1], out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.entry_conv(x)

        skips = []
        for i, encoder in enumerate(self.encoders):
            out = encoder(out)
            if i < len(self.pools):
                skips.append(out)
                out = self.pools[i](out)

        skips = skips[::-1]
        for i, decoder in enumerate(self.decoders):
            out = self.upsamplers[i](out)
            if out.shape != skips[i].shape:
                out = F.interpolate(out, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            out = torch.cat([out, skips[i]], dim=1)
            out = decoder(out)

        out = self.final_upsampler(out)
        out = self.final_decoder_block(out)
        out = self.final_conv(out)
        if self.final_activation == "sigmoid":
            out = torch.sigmoid(out)
        return out
