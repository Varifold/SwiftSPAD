"""Loading checkpoints, including those written by the original training code.

The original code stored the SwiftSPAD frontend as one module per channel
(``frontend.units.{i}.spatial.weight`` of shape (1, 1, K, K) and ``frontend.units.{i}.temporal.h`` of shape (T,))
and the U-Net layers at the top level (``encoders.0.conv1.weight``, ...). This library keeps the frontend as two
tensors (``frontend.spatial_weight`` (C, 1, K, K) and ``frontend.temporal_weight`` (C, T)) and the backbone under
``backbone.``. The functions here translate between the two.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

UNET_PREFIXES = ("entry_conv.", "encoders.", "pools.", "upsamplers.", "decoders.", "final_upsampler.",
                 "final_decoder_block.", "final_conv.")
_UNIT_KEY = re.compile(r"^frontend\.units\.(\d+)\.(spatial\.weight|temporal\.h)$")
_STATE_DICT_KEYS = ("model", "params_ema", "params", "state_dict", "model_state_dict", "net")


def _looks_like_state_dict(obj: Any) -> bool:
    return isinstance(obj, Mapping) and len(obj) > 0 and all(isinstance(v, torch.Tensor) for v in obj.values())


def torch_load(path: str, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only
        return torch.load(path, map_location=map_location)


def extract_state_dict(obj: Any) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]]]:
    """Return (state_dict, config) from a loaded checkpoint of this library, BasicSR or a bare state dict."""
    if _looks_like_state_dict(obj):
        return dict(obj), None
    if isinstance(obj, Mapping):
        for key in _STATE_DICT_KEYS:
            if _looks_like_state_dict(obj.get(key)):
                config = obj.get("config") if isinstance(obj.get("config"), Mapping) else None
                return dict(obj[key]), config
    raise ValueError("could not find a state dict in the checkpoint")


def strip_prefix(state_dict: Mapping[str, torch.Tensor], prefix: str = "module.") -> Dict[str, torch.Tensor]:
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state_dict.items()}


def is_legacy_state_dict(state_dict: Mapping[str, torch.Tensor]) -> bool:
    return any(_UNIT_KEY.match(k) or k.startswith(UNET_PREFIXES) for k in state_dict)


def convert_legacy_state_dict(state_dict: Mapping[str, torch.Tensor], keep_backbone: bool = True
                              ) -> Tuple["OrderedDict[str, torch.Tensor]", Dict[str, Any]]:
    """Translate an original-code state dict to this library's layout.

    Returns the new state dict and ``info`` with the inferred ``frontend`` and ``backbone`` config sections
    (``None`` when they cannot be inferred) and the list of ``dropped`` keys (for example the layers of a
    backbone that is not part of this library).
    """
    state_dict = strip_prefix(state_dict)
    units: Dict[int, Dict[str, torch.Tensor]] = {}
    new: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    dropped = []
    has_unet = False
    for key, value in state_dict.items():
        match = _UNIT_KEY.match(key)
        if match:
            units.setdefault(int(match.group(1)), {})[match.group(2)] = value
        elif key.startswith(UNET_PREFIXES):
            has_unet = True
            if keep_backbone:
                new["backbone." + key] = value
            else:
                dropped.append(key)
        elif key.startswith(("frontend.", "backbone.", "adapter.")):
            new[key] = value
        else:
            dropped.append(key)

    info: Dict[str, Any] = {"frontend": None, "backbone": None, "dropped": dropped}
    if units:
        indices = sorted(units)
        if indices != list(range(len(indices))) or any(len(units[i]) != 2 for i in indices):
            raise ValueError(f"incomplete legacy frontend: units {indices}")
        spatial = torch.stack([units[i]["spatial.weight"].reshape(1, *units[i]["spatial.weight"].shape[-2:])
                               for i in indices])
        temporal = torch.stack([units[i]["temporal.h"].reshape(-1) for i in indices])
        frontend_state = OrderedDict([("frontend.spatial_weight", spatial), ("frontend.temporal_weight", temporal)])
        new = OrderedDict(list(frontend_state.items()) + list(new.items()))
        info["frontend"] = {"type": "swiftspad", "num_frames": int(temporal.shape[1]),
                            "channels": int(spatial.shape[0]), "kernel_size": int(spatial.shape[-1])}
    if has_unet and keep_backbone:
        info["backbone"] = infer_unet_config(state_dict)
        upscale = info["backbone"].get("upscale", 1)
        if info["frontend"] is not None and upscale > 1:
            info["frontend"]["stride"] = upscale
    return new, info


def infer_unet_config(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
    """Recover the U-Net arguments from the shapes of its weights (keys without the ``backbone.`` prefix)."""
    depths = []
    i = 0
    while f"encoders.{i}.conv1.weight" in state_dict:
        depths.append(int(state_dict[f"encoders.{i}.conv1.weight"].shape[0]))
        i += 1
    if not depths:
        raise ValueError("no U-Net encoder weights found")
    cfg: Dict[str, Any] = {"name": "unet", "depths": depths,
                           "out_channels": int(state_dict["final_conv.weight"].shape[0])}
    if "final_upsampler.weight" in state_dict:
        cfg["upscale"] = int(state_dict["final_upsampler.weight"].shape[-1])
    return cfg


def load_state_dict_any(path: str, map_location: Any = "cpu") -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]]]:
    """Load a checkpoint and return (state dict in this library's layout, stored or inferred config)."""
    state_dict, config = extract_state_dict(torch_load(path, map_location))
    state_dict = strip_prefix(state_dict)
    if is_legacy_state_dict(state_dict):
        state_dict, info = convert_legacy_state_dict(state_dict)
        if config is None:
            config = {k: info[k] for k in ("frontend", "backbone") if info[k] is not None} or None
    return state_dict, config
