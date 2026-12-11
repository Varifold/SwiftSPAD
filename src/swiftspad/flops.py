"""Operation and parameter counts.

Counts follow the convention of fvcore, which the original code used: one multiply-add counts as one
operation. Papers, including the SwiftSPAD paper, report these numbers as "GFLOPs". The counter covers
convolution, transposed convolution, linear and normalisation layers (BatchNorm in evaluation mode counts 2
operations per element with an affine transform and 1 without; GroupNorm, LayerNorm and InstanceNorm count 5
and 4). Operations outside these layers, such as attention matrix products or state-space scans, are not
counted, so use a full profiler for backbones built on them.

Frontends report their own count through ``Frontend.macs``; for SwiftSPAD this is the cost of the chosen
pathway (temporal-first by default).
"""
from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn as nn

_CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_CONV_T = (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)
_BATCH_NORM = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
_OTHER_NORM = (nn.GroupNorm, nn.LayerNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)


def count_ops(module: nn.Module, *inputs: torch.Tensor) -> int:
    """Operations of the layers run by ``module(*inputs)`` (module in evaluation mode)."""
    total = 0

    def conv_hook(m, inp, out):
        nonlocal total
        total += out.numel() * (m.in_channels // m.groups) * math.prod(m.kernel_size)

    def conv_t_hook(m, inp, out):
        nonlocal total
        total += inp[0].numel() * (m.out_channels // m.groups) * math.prod(m.kernel_size)

    def linear_hook(m, inp, out):
        nonlocal total
        total += out.numel() * m.in_features

    def batch_norm_hook(m, inp, out):
        nonlocal total
        total += inp[0].numel() * (2 if m.affine else 1)

    def norm_hook(m, inp, out):
        nonlocal total
        affine = getattr(m, "affine", getattr(m, "elementwise_affine", False))
        total += inp[0].numel() * (5 if affine else 4)

    hooks = []
    for m in module.modules():
        if isinstance(m, _CONV):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, _CONV_T):
            hooks.append(m.register_forward_hook(conv_t_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, _BATCH_NORM):
            hooks.append(m.register_forward_hook(batch_norm_hook))
        elif isinstance(m, _OTHER_NORM):
            hooks.append(m.register_forward_hook(norm_hook))
    try:
        with torch.no_grad():
            module(*inputs)
    finally:
        for h in hooks:
            h.remove()
    return total


def model_complexity(model: nn.Module, height: int = 256, width: int = 256, device: Any = "cpu") -> Dict[str, Any]:
    """Operations and parameters of the frontend, adapter and backbone of a :class:`SPADRestorationModel`."""
    model = model.to(device).eval()
    x = torch.zeros(1, model.num_frames, height, width, device=device)
    frontend = model.frontend
    frontend_ops = int(frontend.macs(height, width)) if hasattr(frontend, "macs") else count_ops(frontend, x)
    with torch.no_grad():
        feats = frontend(x)
        if feats.dim() == 5 and model.flatten_groups:
            feats = feats.flatten(1, 2)
    adapter_ops = count_ops(model.adapter, feats)
    with torch.no_grad():
        feats = model.adapter(feats)
    backbone_ops = count_ops(model.backbone, feats)
    params = {name: sum(p.numel() for p in getattr(model, name).parameters())
              for name in ("frontend", "adapter", "backbone")}
    return {
        "height": height,
        "width": width,
        "frontend": type(frontend).__name__,
        "backbone": type(model.backbone).__name__,
        "frontend_ops": frontend_ops,
        "adapter_ops": adapter_ops,
        "backbone_ops": backbone_ops,
        "total_ops": frontend_ops + adapter_ops + backbone_ops,
        "frontend_params": params["frontend"],
        "adapter_params": params["adapter"],
        "backbone_params": params["backbone"],
        "feature_shape": list(feats.shape[1:]),
    }


def format_complexity(c: Dict[str, Any]) -> str:
    def g(v):
        return f"{v / 1e9:10.4f}"

    share = 100.0 * c["frontend_ops"] / c["backbone_ops"] if c["backbone_ops"] else float("nan")
    lines = [
        f"input {c['height']} x {c['width']}; features into the backbone: {c['feature_shape']}",
        f"{'part':10s} {'module':22s} {'GFLOPs':>10s} {'params':>12s}",
        f"{'frontend':10s} {c['frontend']:22s} {g(c['frontend_ops'])} {c['frontend_params']:12,d}"
        f"   ({share:.2f}% of backbone)",
    ]
    if c["adapter_params"]:
        lines.append(f"{'adapter':10s} {'1x1 conv':22s} {g(c['adapter_ops'])} {c['adapter_params']:12,d}")
    lines += [
        f"{'backbone':10s} {c['backbone']:22s} {g(c['backbone_ops'])} {c['backbone_params']:12,d}",
        f"{'total':10s} {'':22s} {g(c['total_ops'])} "
        f"{c['frontend_params'] + c['adapter_params'] + c['backbone_params']:12,d}",
        "GFLOPs count one multiply-add as one operation (the fvcore convention).",
    ]
    return "\n".join(lines)
