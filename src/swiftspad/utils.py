"""Small helpers: seeding, devices, batches, checkpoints, logging and image grids."""
from __future__ import annotations

import contextlib
import csv
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def resolve_device(name: str = "auto") -> torch.device:
    if name in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def unpack_batch(batch: Any, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """(spad, gt, names) from a dict batch (``spad``/``gt``, or BasicSR's ``lq``/``gt``) or a tuple batch."""
    if isinstance(batch, Mapping):
        spad = batch["spad"] if "spad" in batch else batch["lq"]
        gt = batch["gt"]
        names = batch.get("name")
    else:
        spad, gt = batch[0], batch[1]
        names = batch[2] if len(batch) > 2 else None
    if names is None or isinstance(names, torch.Tensor):
        names = [str(i) for i in range(spad.shape[0])]
    spad = spad.to(device, non_blocking=True).float()
    gt = gt.to(device, non_blocking=True).float()
    if gt.dim() == 3:
        gt = gt.unsqueeze(1)
    return spad, gt, list(names)


def autocast(device: torch.device, enabled: bool):
    """Mixed precision on CUDA when enabled; a no-op context otherwise."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else model


def save_checkpoint(path: Path, model: nn.Module, config: Mapping[str, Any], epoch: int,
                    metrics: Optional[Mapping[str, float]] = None, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
    from . import __version__

    state = {
        "model": unwrap(model).state_dict(),
        "config": dict(config),
        "epoch": int(epoch),
        "metrics": dict(metrics or {}),
        "swiftspad_version": __version__,
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


class CSVLogger:
    """Appends one row per epoch; new columns are added when they first appear."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows: List[Dict[str, Any]] = []

    def log(self, row: Mapping[str, Any]) -> None:
        self.rows.append(dict(row))
        fields: List[str] = []
        for r in self.rows:
            fields.extend(k for k in r if k not in fields)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """(C, H, W) or (H, W) float in [0, 1] -> uint8 (H, W) or (H, W, 3)."""
    image = image.detach().float().clamp(0, 1).cpu()
    if image.dim() == 3:
        image = image[0] if image.shape[0] != 3 else image.permute(1, 2, 0)
    return (image.numpy() * 255.0 + 0.5).astype(np.uint8)


def save_image(image: torch.Tensor, path: Path, display_gamma: float = 1.0) -> None:
    if display_gamma != 1.0:
        image = image.clamp(0, 1) ** (1.0 / display_gamma)
    Image.fromarray(to_uint8(image)).save(path)


def save_comparison_grid(spad: torch.Tensor, pred: torch.Tensor, gt: torch.Tensor, path: Path, max_rows: int = 4) -> None:
    """One row per sample: [mean of the binary frames | prediction | target]."""
    rows = []
    for i in range(min(max_rows, spad.shape[0])):
        cells = [spad[i].float().mean(0, keepdim=True), pred[i], gt[i]]
        arrays = [to_uint8(c) for c in cells]
        arrays = [a if a.ndim == 3 else np.repeat(a[..., None], 3, axis=2) for a in arrays]
        arrays = [a for a in arrays if a.shape[:2] == arrays[-1].shape[:2]]  # skip the input if sizes differ
        rows.append(np.concatenate(arrays, axis=1))
    if rows:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def format_metrics(metrics: Mapping[str, Any]) -> str:
    parts = []
    for key, value in metrics.items():
        parts.append(f"{key}={value:.5g}" if isinstance(value, float) else f"{key}={value}")
    return " ".join(parts)
