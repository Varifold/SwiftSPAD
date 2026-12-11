"""Frontend + backbone wrapper and the config-driven model builder."""
from __future__ import annotations

import warnings
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

from .frontends import build_frontend
from .registry import BACKBONES, accepts_argument, import_plugins

# Keys of the ``backbone`` config section that are not passed to the backbone constructor.
BACKBONE_RESERVED_KEYS = ("name", "in_channels_arg", "adapter_channels", "flatten_groups")


class SPADRestorationModel(nn.Module):
    """SPAD frames (B, T, H, W) -> frontend -> optional 1x1 adapter -> backbone -> image.

    If the frontend returns grouped features (B, G, C, H, W), they are flattened to (B, G*C, H, W) unless
    ``flatten_groups`` is False, in which case the backbone receives the 5-D tensor (for video backbones).
    """

    def __init__(self, frontend: nn.Module, backbone: nn.Module, adapter: Optional[nn.Module] = None,
                 flatten_groups: bool = True):
        super().__init__()
        self.frontend = frontend
        self.adapter = adapter if adapter is not None else nn.Identity()
        self.backbone = backbone
        self.flatten_groups = flatten_groups

    @property
    def num_frames(self) -> int:
        """Number of SPAD frames the model expects per sample (groups x frames per group)."""
        return getattr(self.frontend, "num_frames") * getattr(self.frontend, "groups", 1)

    def features(self, spad: torch.Tensor) -> torch.Tensor:
        feats = self.frontend(spad)
        if feats.dim() == 5 and self.flatten_groups:
            feats = feats.flatten(1, 2)
        return self.adapter(feats)

    def forward(self, spad: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.features(spad))


def backbone_input_channels(frontend: nn.Module, flatten_groups: bool = True) -> int:
    channels = int(frontend.out_channels)
    groups = int(getattr(frontend, "groups", 1))
    return channels * groups if flatten_groups else channels


def build_model(cfg: Mapping[str, Any]) -> SPADRestorationModel:
    """Build a :class:`SPADRestorationModel` from the ``frontend`` and ``backbone`` sections of a config.

    The backbone section holds ``name`` (registered name, import path or file path) plus the constructor's
    keyword arguments. The number of frontend channels is passed to the argument named by ``in_channels_arg``
    (default ``in_channels``; set it to null if your backbone does not take one). With ``adapter_channels``
    set, a learnable 1x1 convolution first maps the frontend channels to that number, which lets you use a
    backbone with a fixed input width (for example 3 for RGB models).
    """
    import_plugins(cfg.get("imports"))
    frontend = build_frontend(cfg.get("frontend", {}))

    bcfg = dict(cfg.get("backbone") or {"name": "unet"})
    name = bcfg.pop("name", "unet")
    in_arg = bcfg.pop("in_channels_arg", "in_channels")
    adapter_channels = bcfg.pop("adapter_channels", None)
    flatten = bool(bcfg.pop("flatten_groups", True))

    feat_channels = backbone_input_channels(frontend, flatten)
    adapter = None
    backbone_in = feat_channels
    if adapter_channels is not None and int(adapter_channels) != feat_channels:
        if not flatten and getattr(frontend, "groups", 1) > 1:
            raise ValueError("adapter_channels needs flatten_groups: true")
        adapter = nn.Conv2d(feat_channels, int(adapter_channels), kernel_size=1)
        backbone_in = int(adapter_channels)

    backbone_cls = BACKBONES.get(name)
    if in_arg and in_arg not in bcfg:
        if accepts_argument(backbone_cls, in_arg):
            bcfg[in_arg] = backbone_in
        else:
            warnings.warn(
                f"backbone '{name}' has no '{in_arg}' argument, so the input width ({backbone_in} channels) is not "
                f"passed to it; set backbone.in_channels_arg or backbone.adapter_channels if needed",
                stacklevel=2,
            )
    stride = int(getattr(frontend, "stride", 1))
    if stride > 1 and "upscale" not in bcfg and accepts_argument(backbone_cls, "upscale", allow_var_kwargs=False):
        bcfg["upscale"] = stride
    backbone = backbone_cls(**bcfg)
    return SPADRestorationModel(frontend, backbone, adapter=adapter, flatten_groups=flatten)


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
