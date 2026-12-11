"""YAML configs with inheritance (``_base_``) and ``key.sub=value`` command-line overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "experiment": "swiftspad",
    "output_dir": "experiments",
    "seed": 0,
    "device": "auto",          # "auto", "cpu", "cuda", "cuda:1", ...
    "deterministic": True,     # cuDNN deterministic mode, as in the original training script
    "imports": [],             # modules or .py files to import before building (for @register_* plugins)
    "frontend": {"type": "swiftspad"},
    "backbone": {"name": "unet"},
    "data": {
        "train": None,
        "val": None,
        "batch_size": 16,
        "val_batch_size": None,  # defaults to batch_size
        "num_workers": 4,
    },
    "train": {
        "epochs": 100,
        "optimizer": "adam",     # adam | adamw | sgd
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        "loss": "l1",            # l1 | mse | smooth_l1 | charbonnier | import path
        "scheduler": None,       # None | cosine | step
        "step_size": 30,         # for the step scheduler
        "gamma": 0.5,            # for the step scheduler
        "val_every": 5,
        "grad_clip": None,
        "amp": False,
        "max_steps_per_epoch": None,
        "log_every": 50,
        "num_vis": 4,            # validation samples drawn in the image grid
        "multi_gpu": True,       # DataParallel when several GPUs are visible
    },
    "init": {
        "checkpoint": None,      # start from these weights (this library's or the original code's checkpoints)
        "frontend_only": False,  # load only the frontend weights
        "freeze_frontend": False,
    },
}


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``.

    A mapping in ``override`` that contains ``_delete_: true`` replaces the mapping in ``base`` instead of being
    merged into it (useful when a derived config switches to a component with different arguments).
    """
    out = copy.deepcopy(dict(base))
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and value.get("_delete_"):
            out[key] = _strip_delete(value)
        elif isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = _strip_delete(value)
    return out


def _strip_delete(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _strip_delete(v) for k, v in value.items() if k != "_delete_"}
    return copy.deepcopy(value)


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML file, resolving ``_base_`` (a path or list of paths relative to the file)."""
    path = Path(path).expanduser()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    bases = cfg.pop("_base_", None)
    if bases is None:
        return cfg
    merged: Dict[str, Any] = {}
    for base in [bases] if isinstance(bases, str) else bases:
        merged = deep_merge(merged, load_yaml(str(path.parent / base)))
    return deep_merge(merged, cfg)


def parse_value(raw: str) -> Any:
    """Parse an override value with YAML rules, also accepting numbers such as ``1e-4``."""
    if raw == "":
        return ""
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        for cast in (int, float):
            try:
                return cast(value)
            except ValueError:
                pass
    return value


def parse_override(text: str) -> Tuple[str, Any]:
    if "=" not in text:
        raise ValueError(f"override must look like key.sub=value, got {text!r}")
    key, raw = text.split("=", 1)
    return key.strip(), parse_value(raw.strip())


def set_dotted(cfg: Dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def get_dotted(cfg: Mapping[str, Any], key: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    for item in overrides or []:
        key, value = parse_override(item)
        set_dotted(cfg, key, value)
    return cfg


def load_config(path: Optional[str] = None, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Defaults <- YAML file (with ``_base_``) <- overrides such as ``["train.epochs=10"]``."""
    cfg = deep_merge(DEFAULT_CONFIG, load_yaml(path) if path else {})
    return apply_overrides(cfg, overrides)


def save_config(cfg: Mapping[str, Any], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_plain(cfg), f, sort_keys=False)


def _plain(obj: Any) -> Any:
    """Convert tuples and other YAML-unfriendly values to plain types."""
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj
