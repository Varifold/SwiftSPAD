"""Frontends: turn a stack of binary SPAD frames into feature maps for a backbone.

Every frontend takes a tensor of shape (B, T, H, W) with T = groups * num_frames. Each group of
``num_frames`` consecutive frames is processed separately with the same weights. With one group the
output has shape (B, C, H', W'); with several groups it has shape (B, G, C, H', W').
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import FRONTENDS, filter_kwargs


def conv_output_size(size: int, kernel_size: int, stride: int) -> int:
    """Output size of a convolution with 'same' padding (kernel_size // 2)."""
    return (size + 2 * (kernel_size // 2) - kernel_size) // stride + 1


class Frontend(nn.Module):
    """Base class for frontends.

    Subclasses set ``num_frames`` (frames per group), ``groups``, ``out_channels`` (channels per group) and
    ``stride``, and may override :meth:`output_size` and :meth:`macs`.
    """

    num_frames: int
    out_channels: int
    groups: int = 1
    stride: int = 1

    @property
    def total_frames(self) -> int:
        return self.num_frames * self.groups

    def _split_groups(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        if x.dim() != 4:
            raise ValueError(f"expected SPAD frames of shape (B, T, H, W), got {tuple(x.shape)}")
        b, t, h, w = x.shape
        if t != self.total_frames:
            raise ValueError(
                f"{type(self).__name__} expects T = groups x num_frames = {self.groups} x {self.num_frames} "
                f"= {self.total_frames} frames, got {t}"
            )
        return x.reshape(b * self.groups, self.num_frames, h, w), b

    def _merge_groups(self, y: torch.Tensor, batch: int) -> torch.Tensor:
        if self.groups == 1:
            return y
        return y.reshape(batch, self.groups, *y.shape[1:])

    def output_size(self, height: int, width: int) -> Tuple[int, int]:
        return height, width

    def macs(self, height: int, width: int) -> int:
        """Multiply-accumulate operations for one input sample of size (T, height, width)."""
        return 0

    def extra_repr(self) -> str:
        return f"num_frames={self.num_frames}, groups={self.groups}, out_channels={self.out_channels}"


@FRONTENDS.register("swiftspad", aliases=("kernel", "separable"))
class SwiftSPADFrontend(Frontend):
    r"""Learnable depthwise-separable spatio-temporal filter (SwiftSPAD).

    Output channel c has a K x K spatial kernel W_c and a temporal kernel h_c with one weight per frame:

        Z_c = W_c * sum_t h_c(t) X_t        (temporal-first, Pathway A in the paper)
            = sum_t h_c(t) (W_c * X_t)      (spatial-first, Pathway B)

    The two orders give the same result because both steps are linear; ``order`` only changes how the result
    is computed. Temporal-first is cheaper on CPUs and GPUs and is the default.

    Args:
        num_frames: frames per group (M in the paper).
        channels: number of output channels (C).
        kernel_size: size K of the spatial kernel; must be odd.
        stride: stride of the spatial convolution.
        groups: number of consecutive frame groups processed with the same weights.
        order: ``"temporal_first"`` or ``"spatial_first"``.
        temporal_init_std: standard deviation of the normal initialisation of the temporal kernels.
    """

    def __init__(
        self,
        num_frames: int = 24,
        channels: int = 4,
        kernel_size: int = 5,
        stride: int = 1,
        groups: int = 1,
        order: str = "temporal_first",
        temporal_init_std: float = 0.02,
    ):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if order not in ("temporal_first", "spatial_first"):
            raise ValueError(f"order must be 'temporal_first' or 'spatial_first', got {order!r}")
        self.num_frames = int(num_frames)
        self.groups = int(groups)
        self.out_channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.order = order
        self.temporal_init_std = float(temporal_init_std)
        self.spatial_weight = nn.Parameter(torch.empty(self.out_channels, 1, self.kernel_size, self.kernel_size))
        self.temporal_weight = nn.Parameter(torch.empty(self.out_channels, self.num_frames))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Same as the original per-channel modules: PyTorch's default Conv2d initialisation for the spatial
        # kernels and N(0, 0.02^2) for the temporal kernels.
        nn.init.kaiming_uniform_(self.spatial_weight, a=math.sqrt(5))
        nn.init.normal_(self.temporal_weight, mean=0.0, std=self.temporal_init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, batch = self._split_groups(x)
        pad = self.kernel_size // 2
        if self.order == "temporal_first":
            y = torch.einsum("nthw,ct->nchw", x, self.temporal_weight)
            y = F.conv2d(y, self.spatial_weight, stride=self.stride, padding=pad, groups=self.out_channels)
        else:
            n, t, h, w = x.shape
            y = F.conv2d(x.reshape(n * t, 1, h, w), self.spatial_weight, stride=self.stride, padding=pad)
            y = y.reshape(n, t, self.out_channels, y.shape[-2], y.shape[-1])
            y = torch.einsum("ntchw,ct->nchw", y, self.temporal_weight)
        return self._merge_groups(y, batch)

    def output_size(self, height: int, width: int) -> Tuple[int, int]:
        return (conv_output_size(height, self.kernel_size, self.stride),
                conv_output_size(width, self.kernel_size, self.stride))

    def macs(self, height: int, width: int) -> int:
        ho, wo = self.output_size(height, width)
        c, m, k2 = self.out_channels, self.num_frames, self.kernel_size ** 2
        if self.order == "temporal_first":
            per_group = c * m * height * width + c * k2 * ho * wo
        else:
            per_group = m * c * k2 * ho * wo + m * c * ho * wo
        return self.groups * per_group

    def extra_repr(self) -> str:
        return (f"num_frames={self.num_frames}, channels={self.out_channels}, kernel_size={self.kernel_size}, "
                f"stride={self.stride}, groups={self.groups}, order={self.order}")


@FRONTENDS.register("mean", aliases=("average", "group_mean"))
class MeanFrontend(Frontend):
    """Fixed frame averaging, the standard baseline.

    With several groups this gives one average per group (the (G, K) inputs used with QUIVER-style models).
    If ``channels`` is set, a learnable 1x1 convolution maps each average to that many channels, so the
    baseline can feed a backbone with the same input width as SwiftSPAD.
    """

    def __init__(self, num_frames: int = 24, groups: int = 1, channels: Optional[int] = None):
        super().__init__()
        self.num_frames = int(num_frames)
        self.groups = int(groups)
        self.project = nn.Conv2d(1, int(channels), kernel_size=1) if channels else None
        self.out_channels = int(channels) if channels else 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, batch = self._split_groups(x)
        y = x.mean(dim=1, keepdim=True)
        if self.project is not None:
            y = self.project(y)
        return self._merge_groups(y, batch)

    def macs(self, height: int, width: int) -> int:
        per_group = self.num_frames * height * width
        if self.project is not None:
            per_group += self.out_channels * height * width
        return self.groups * per_group


@FRONTENDS.register("raw", aliases=("identity", "stack"))
class RawFrontend(Frontend):
    """Passes the binary frames through unchanged; every frame becomes an input channel."""

    def __init__(self, num_frames: int = 24, groups: int = 1):
        super().__init__()
        self.num_frames = int(num_frames)
        self.groups = int(groups)
        self.out_channels = self.num_frames

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, batch = self._split_groups(x)
        return self._merge_groups(x, batch)


@FRONTENDS.register("conv3d", aliases=("3d", "full3d"))
class Conv3DFrontend(Frontend):
    """Full (non-separable) spatio-temporal convolution, the 3D-Conv frontend of the efficiency comparison.

    Each output channel has one dense num_frames x K x K kernel, so the frontend has C * M * K^2 weights
    instead of the C * (M + K^2) of SwiftSPAD. The temporal extent covers the whole group, so the time axis
    disappears from the output.
    """

    def __init__(self, num_frames: int = 24, channels: int = 4, kernel_size: int = 5, stride: int = 1,
                 groups: int = 1, bias: bool = False):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.num_frames = int(num_frames)
        self.groups = int(groups)
        self.out_channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.conv = nn.Conv3d(1, self.out_channels, kernel_size=(self.num_frames, self.kernel_size, self.kernel_size),
                              stride=(1, self.stride, self.stride), padding=(0, self.kernel_size // 2, self.kernel_size // 2),
                              bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, batch = self._split_groups(x)
        y = self.conv(x.unsqueeze(1)).squeeze(2)
        return self._merge_groups(y, batch)

    def output_size(self, height: int, width: int) -> Tuple[int, int]:
        return (conv_output_size(height, self.kernel_size, self.stride),
                conv_output_size(width, self.kernel_size, self.stride))

    def macs(self, height: int, width: int) -> int:
        ho, wo = self.output_size(height, width)
        return self.groups * self.out_channels * self.num_frames * self.kernel_size ** 2 * ho * wo


def build_frontend(cfg: Any) -> nn.Module:
    """Build a frontend from a config mapping such as ``{"type": "swiftspad", "channels": 4}``.

    ``type`` may be a registered name or an import/file path to your own module. Your own frontends should
    subclass :class:`Frontend` (or at least define ``num_frames``, ``groups`` and ``out_channels``).
    """
    if isinstance(cfg, nn.Module):
        return cfg
    cfg = dict(cfg or {})
    kind = cfg.pop("type", "swiftspad")
    cls = FRONTENDS.get(kind)
    frontend = cls(**filter_kwargs(cls, cfg, what=f"frontend '{kind}'"))
    for attr in ("num_frames", "out_channels"):
        if not hasattr(frontend, attr):
            raise TypeError(f"frontend '{kind}' must define the attribute '{attr}' (subclass swiftspad.Frontend)")
    return frontend


def frontend_summary(frontend: nn.Module) -> Mapping[str, Any]:
    return {
        "type": type(frontend).__name__,
        "num_frames": getattr(frontend, "num_frames", None),
        "groups": getattr(frontend, "groups", 1),
        "out_channels": getattr(frontend, "out_channels", None),
        "parameters": sum(p.numel() for p in frontend.parameters()),
    }
