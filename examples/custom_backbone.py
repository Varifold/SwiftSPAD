"""Two example backbones that plug into SwiftSPAD without registering or installing anything.

Point a config at a class in this file with ``name: examples/custom_backbone.py:<ClassName>`` (paths are
relative to the folder you run ``swiftspad`` from). See ``examples/custom_backbone.yaml``.

A backbone is any ``nn.Module`` that maps the frontend features to the restored image:

* input  (B, C_in, H, W), where C_in is passed to the constructor argument ``in_channels``
  (rename it with ``backbone.in_channels_arg``);
* output (B, C_out, H, W) with values in [0, 1] (C_out = 1 for grayscale).

With ``backbone.flatten_groups: false`` and a frontend with several groups, the backbone instead receives
(B, G, C, H, W), which suits video models that keep a time axis.
"""
import torch
import torch.nn as nn


class TinyResNet(nn.Module):
    """A small residual CNN at full resolution."""

    def __init__(self, in_channels: int, width: int = 32, blocks: int = 4):
        super().__init__()
        self.head = nn.Conv2d(in_channels, width, 3, padding=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
                          nn.Conv2d(width, width, 3, padding=1))
            for _ in range(blocks)
        )
        self.tail = nn.Conv2d(width, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.head(x)
        for block in self.blocks:
            h = h + block(h)
        return torch.sigmoid(self.tail(h))


class GroupFusionNet(nn.Module):
    """Takes grouped features (B, G, C, H, W): processes every group, then fuses them with learned weights.

    Use with a frontend that has ``groups > 1`` and ``backbone.flatten_groups: false``.
    """

    def __init__(self, in_channels: int, groups: int, width: int = 32):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv2d(in_channels, width, 3, padding=1), nn.ReLU(inplace=True),
                                    nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True))
        self.group_logits = nn.Parameter(torch.zeros(groups))
        self.decode = nn.Conv2d(width, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, g, c, h, w = x.shape
        feats = self.encode(x.reshape(b * g, c, h, w)).reshape(b, g, -1, h, w)
        weights = torch.softmax(self.group_logits, dim=0).view(1, g, 1, 1, 1)
        return torch.sigmoid(self.decode((weights * feats).sum(dim=1)))
