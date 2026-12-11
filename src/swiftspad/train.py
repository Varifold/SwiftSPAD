"""Training loop (a cleaned-up version of the original ``imnet_train.py``)."""
from __future__ import annotations

import copy
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .compat import load_state_dict_any
from .config import save_config
from .data import build_dataset
from .evaluate import evaluate_model
from .model import build_model, count_parameters
from .registry import import_object, import_plugins
from .utils import CSVLogger, autocast, format_metrics, resolve_device, save_checkpoint, set_seed, unpack_batch


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target) ** 2 + self.eps ** 2).mean()


LOSSES = {"l1": nn.L1Loss, "mse": nn.MSELoss, "l2": nn.MSELoss, "smooth_l1": nn.SmoothL1Loss,
          "charbonnier": CharbonnierLoss}


def build_loss(spec: Any) -> nn.Module:
    """``"l1"``, ``{"name": "charbonnier", "eps": 1e-3}`` or an import path to a loss class."""
    kwargs: Dict[str, Any] = {}
    if isinstance(spec, Mapping):
        kwargs = dict(spec)
        spec = kwargs.pop("name")
    cls = LOSSES.get(str(spec).lower()) or import_object(str(spec))
    return cls(**kwargs)


def build_optimizer(tcfg: Mapping[str, Any], params) -> torch.optim.Optimizer:
    name = str(tcfg.get("optimizer", "adam")).lower()
    lr = float(tcfg["lr"])
    weight_decay = float(tcfg.get("weight_decay") or 0.0)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=float(tcfg.get("momentum", 0.9)), weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r} (adam, adamw, sgd)")


def build_scheduler(tcfg: Mapping[str, Any], optimizer: torch.optim.Optimizer, epochs: int):
    name = tcfg.get("scheduler")
    if not name:
        return None
    name = str(name).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(tcfg.get("min_lr", 0.0)))
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(tcfg.get("step_size", 30)),
                                               gamma=float(tcfg.get("gamma", 0.5)))
    raise ValueError(f"unknown scheduler {name!r} (cosine, step)")


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def make_run_dir(cfg: Mapping[str, Any], run_dir: Optional[str] = None) -> Path:
    if run_dir:
        path = Path(run_dir)
    else:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = Path(cfg.get("output_dir", "experiments")) / f"{cfg.get('experiment', 'swiftspad')}_{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_loader(dataset: Dataset, cfg: Mapping[str, Any], train: bool, seed: int) -> DataLoader:
    dcfg = cfg["data"]
    batch_size = int(dcfg["batch_size"]) if train else int(dcfg.get("val_batch_size") or dcfg["batch_size"])
    workers = int(dcfg.get("num_workers") or 0)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=train and len(dataset) > batch_size,
                      generator=generator if train else None, persistent_workers=workers > 0)


def _init_weights(model: nn.Module, init: Mapping[str, Any]) -> None:
    if not init or not init.get("checkpoint"):
        return
    state_dict, _ = load_state_dict_any(init["checkpoint"])
    frontend_only = bool(init.get("frontend_only", False))
    if frontend_only:
        state_dict = {k: v for k, v in state_dict.items() if k.startswith("frontend.")}
    model.load_state_dict(state_dict, strict=bool(init.get("strict", not frontend_only)))
    if init.get("freeze_frontend"):
        for p in model.frontend.parameters():
            p.requires_grad_(False)


def train(cfg: Mapping[str, Any], run_dir: Optional[str] = None) -> Dict[str, Any]:
    """Train a model described by ``cfg`` (see :func:`swiftspad.config.load_config`).

    Writes ``config.yaml``, ``log.csv``, ``log.txt``, ``best.pth``, ``last.pth``, ``metrics.json`` and validation
    image grids (``samples/``) to the run folder and returns the contents of ``metrics.json``.
    """
    cfg = copy.deepcopy(dict(cfg))
    import_plugins(cfg.get("imports"))
    seed = int(cfg.get("seed", 0))
    set_seed(seed, bool(cfg.get("deterministic", True)))
    device = resolve_device(cfg.get("device", "auto"))
    tcfg = cfg["train"]
    epochs = int(tcfg["epochs"])

    model = build_model(cfg)
    _init_weights(model, cfg.get("init") or {})
    num_frames = model.num_frames
    train_set = build_dataset(cfg["data"].get("train"), num_frames=num_frames, split="train")
    if train_set is None:
        raise ValueError("the config needs a data.train section")
    val_set = build_dataset(cfg["data"].get("val"), num_frames=num_frames, split="test")
    train_loader = make_loader(train_set, cfg, train=True, seed=seed)
    val_loader = make_loader(val_set, cfg, train=False, seed=seed) if val_set is not None else None

    out = make_run_dir(cfg, run_dir)
    save_config(cfg, str(out / "config.yaml"))
    log_file = open(out / "log.txt", "a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    n_params = count_parameters(model)
    n_frontend = count_parameters(model.frontend)
    log(f"run folder: {out}")
    log(f"device: {device}; parameters: {n_params:,} (frontend {n_frontend:,}); frames per sample: {num_frames}")
    log(f"train samples: {len(train_set)}; validation samples: {len(val_set) if val_set is not None else 0}")

    model.to(device)
    net: nn.Module = model
    if device.type == "cuda" and torch.cuda.device_count() > 1 and tcfg.get("multi_gpu", True):
        net = nn.DataParallel(model)
        log(f"using DataParallel on {torch.cuda.device_count()} GPUs")
    optimizer = build_optimizer(tcfg, [p for p in model.parameters() if p.requires_grad])
    scheduler = build_scheduler(tcfg, optimizer, epochs)
    loss_fn = build_loss(tcfg.get("loss", "l1")).to(device)
    use_amp = bool(tcfg.get("amp")) and device.type == "cuda"
    scaler = _grad_scaler(use_amp)
    grad_clip = tcfg.get("grad_clip")
    max_steps = tcfg.get("max_steps_per_epoch")
    log_every = int(tcfg.get("log_every") or 0)
    val_every = max(1, int(tcfg.get("val_every") or 1))
    logger = CSVLogger(out / "log.csv")

    best: Dict[str, Any] = {"epoch": 0, "psnr": -math.inf, "ssim": math.nan}
    train_loss = math.nan
    try:
        for epoch in range(1, epochs + 1):
            net.train()
            total, count, start = 0.0, 0, time.time()
            for step, batch in enumerate(train_loader):
                spad, gt, _ = unpack_batch(batch, device)
                with autocast(device, use_amp):
                    pred = net(spad)
                if pred.shape != gt.shape:
                    raise ValueError(f"model output {tuple(pred.shape)} does not match target {tuple(gt.shape)}")
                loss = loss_fn(pred.float(), gt)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if grad_clip:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                scaler.step(optimizer)
                scaler.update()
                total += loss.item() * spad.shape[0]
                count += spad.shape[0]
                if log_every and (step + 1) % log_every == 0:
                    log(f"epoch {epoch} step {step + 1}/{len(train_loader)} loss {loss.item():.5f}")
                if max_steps and step + 1 >= int(max_steps):
                    break
            if scheduler is not None:
                scheduler.step()
            train_loss = total / max(count, 1)
            row: Dict[str, Any] = {"epoch": epoch, "train_loss": train_loss, "lr": optimizer.param_groups[0]["lr"],
                                   "seconds": round(time.time() - start, 1)}
            if val_loader is not None and (epoch % val_every == 0 or epoch == epochs):
                metrics = evaluate_model(net, val_loader, device, vis_path=out / "samples" / f"epoch_{epoch:04d}.png",
                                         num_vis=int(tcfg.get("num_vis", 4)), amp=use_amp)
                row.update(val_psnr=metrics["psnr"], val_ssim=metrics["ssim"])
                if metrics["psnr"] > best["psnr"]:
                    best = {"epoch": epoch, "psnr": metrics["psnr"], "ssim": metrics["ssim"]}
                    save_checkpoint(out / "best.pth", model, cfg, epoch, metrics)
            save_checkpoint(out / "last.pth", model, cfg, epoch, {"train_loss": train_loss}, optimizer)
            logger.log(row)
            log(format_metrics(row))
    finally:
        log_file.close()

    if val_loader is None:  # nothing to select on: the last model is the result
        save_checkpoint(out / "best.pth", model, cfg, epochs, {"train_loss": train_loss})
        best["epoch"] = epochs
    summary = {
        "run_dir": str(out),
        "best_epoch": best["epoch"],
        "best_psnr": None if best["psnr"] == -math.inf else best["psnr"],
        "best_ssim": None if isinstance(best["ssim"], float) and math.isnan(best["ssim"]) else best["ssim"],
        "final_train_loss": train_loss,
        "parameters": n_params,
        "frontend_parameters": n_frontend,
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
