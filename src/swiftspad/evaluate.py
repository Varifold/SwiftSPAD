"""Evaluation and inference."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn

from .compat import load_state_dict_any
from .config import DEFAULT_CONFIG, apply_overrides, deep_merge, load_config
from .metrics import psnr, ssim
from .model import SPADRestorationModel, build_model
from .utils import autocast, save_comparison_grid, save_image, unpack_batch


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: Iterable, device: torch.device, vis_path: Optional[Path] = None,
                   num_vis: int = 4, save_dir: Optional[Path] = None, display_gamma: float = 1.0,
                   amp: bool = False) -> Dict[str, float]:
    """Mean per-image PSNR and SSIM over a loader; predictions are clamped to [0, 1]."""
    was_training = model.training
    model.eval()
    psnrs: List[torch.Tensor] = []
    ssims: List[torch.Tensor] = []
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    for b, batch in enumerate(loader):
        spad, gt, names = unpack_batch(batch, device)
        with autocast(device, amp):
            pred = model(spad)
        pred = pred.float().clamp(0, 1)
        if pred.shape != gt.shape:
            raise ValueError(f"model output {tuple(pred.shape)} does not match target {tuple(gt.shape)}")
        psnrs.append(psnr(pred, gt).cpu())
        ssims.append(ssim(pred, gt).cpu())
        if vis_path is not None and b == 0:
            save_comparison_grid(spad, pred, gt, vis_path, max_rows=num_vis)
        if save_dir is not None:
            for i, name in enumerate(names):
                save_image(pred[i], Path(save_dir) / f"{name}.png", display_gamma)
    model.train(was_training)
    if not psnrs:
        raise ValueError("the evaluation loader is empty")
    p, s = torch.cat(psnrs), torch.cat(ssims)
    return {"psnr": float(p.mean()), "ssim": float(s.mean()), "num_images": int(p.numel())}


def load_model(checkpoint: str, config: Optional[str] = None, overrides: Optional[Iterable[str]] = None,
               device: Any = "cpu", strict: bool = True) -> SPADRestorationModel:
    """Build a model and load weights.

    The config comes from ``config`` if given, otherwise from the checkpoint (checkpoints written by this
    library store it; for checkpoints of the original code it is inferred from the weight shapes).
    """
    state_dict, stored = load_state_dict_any(checkpoint)
    if config is not None:
        cfg = load_config(config, overrides)
    else:
        if stored is None:
            raise ValueError(f"{checkpoint} has no stored config; pass --config")
        cfg = apply_overrides(deep_merge(DEFAULT_CONFIG, stored), overrides)
    model = build_model(cfg)
    model.load_state_dict(state_dict, strict=strict)
    model.config = cfg  # type: ignore[attr-defined]
    return model.to(device).eval()


def load_stack(path: str, key: str = "spad") -> np.ndarray:
    """A (T, H, W) stack of binary frames from a .npy file or an .npz archive."""
    path = str(path)
    if path.endswith(".npz"):
        with np.load(path) as data:
            if key in data:
                return np.asarray(data[key])
            if len(data.files) == 1:
                return np.asarray(data[data.files[0]])
            raise KeyError(f"{path} has no array '{key}' (arrays: {data.files})")
    return np.asarray(np.load(path, mmap_mode="r"))


@torch.no_grad()
def predict_files(model: SPADRestorationModel, inputs: Iterable[str], output_dir: str, device: Any = "cpu",
                  start: int = 0, window_step: int = 0, display_gamma: float = 1.0, key: str = "spad",
                  save_npy: bool = False) -> List[Path]:
    """Reconstruct images from binary frame stacks.

    Uses ``model.num_frames`` frames starting at ``start``. With ``window_step > 0`` the window slides through the
    whole stack and one image is written per position (e.g. to turn a long recording into a video).
    """
    device = torch.device(device)
    model = model.to(device).eval()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = model.num_frames
    written: List[Path] = []
    for path in inputs:
        stack = load_stack(path, key)
        if stack.ndim != 3:
            raise ValueError(f"{path}: expected a (T, H, W) stack, got shape {stack.shape}")
        if stack.shape[0] < start + n:
            raise ValueError(f"{path}: has {stack.shape[0]} frames, needs {start + n}")
        starts = range(start, stack.shape[0] - n + 1, window_step) if window_step > 0 else [start]
        for s in starts:
            x = torch.from_numpy(np.ascontiguousarray(stack[s:s + n], dtype=np.float32))[None].to(device)
            pred = model(x)[0].float().clamp(0, 1)
            stem = Path(path).stem if window_step <= 0 else f"{Path(path).stem}_{s:06d}"
            target = out_dir / f"{stem}.png"
            save_image(pred, target, display_gamma)
            if save_npy:
                np.save(out_dir / f"{stem}.npy", pred.cpu().numpy())
            written.append(target)
    return written


def evaluate_checkpoint(checkpoint: str, config: Optional[str] = None, overrides: Optional[Iterable[str]] = None,
                        split: str = "val", device: str = "auto", batch_size: Optional[int] = None,
                        save_dir: Optional[str] = None, display_gamma: float = 1.0) -> Dict[str, float]:
    """Evaluate a checkpoint on the ``data.val`` (or ``data.<split>``) dataset of its config."""
    from torch.utils.data import DataLoader

    from .data import build_dataset
    from .utils import resolve_device

    dev = resolve_device(device)
    model = load_model(checkpoint, config, overrides, device=dev)
    cfg: Mapping[str, Any] = model.config  # type: ignore[attr-defined]
    spec = cfg["data"].get(split)
    if spec is None:
        raise ValueError(f"config has no data.{split} section")
    dataset = build_dataset(spec, num_frames=model.num_frames, split="train" if split == "train" else "test")
    loader = DataLoader(dataset, batch_size=batch_size or cfg["data"].get("val_batch_size") or cfg["data"]["batch_size"],
                        shuffle=False, num_workers=cfg["data"].get("num_workers", 0))
    return evaluate_model(model, loader, dev, save_dir=Path(save_dir) if save_dir else None, display_gamma=display_gamma)
