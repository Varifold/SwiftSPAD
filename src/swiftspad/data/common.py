"""Shared helpers for the built-in datasets."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

PathLike = Union[str, Path]


def find_split_dir(root: PathLike, split: str, required: bool = True) -> Path:
    """Return ``root/<split>``, accepting ``train``/``Train``/``TRAIN`` spellings.

    If no such folder exists, raise (``required=True``) or return ``root`` itself.
    """
    root = Path(root).expanduser()
    for name in dict.fromkeys([split, split.lower(), split.capitalize(), split.upper()]):
        candidate = root / name
        if candidate.is_dir():
            return candidate
    if required:
        raise FileNotFoundError(f"split folder not found: expected {root / split.capitalize()} or {root / split.lower()}")
    if not root.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {root}")
    return root


def list_files(folder: Path, extensions: Iterable[str], recursive: bool = True) -> List[Path]:
    """Sorted files in ``folder`` whose extension (any case) is in ``extensions``."""
    extensions = {e.lower() for e in extensions}
    pattern = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(p for p in pattern if p.is_file() and p.suffix.lower() in extensions)


def item_rng(seed: int, index: int, deterministic: bool) -> np.random.Generator:
    """Random generator for one sample.

    Deterministic generators give the same sequence for a given index on every pass, which keeps validation
    numbers comparable between epochs. Otherwise the generator is seeded from torch's RNG, which PyTorch seeds
    differently in every DataLoader worker and which follows ``torch.manual_seed`` in the main process.
    """
    if deterministic:
        return np.random.default_rng([int(seed), int(index)])
    return np.random.default_rng(int(torch.randint(0, 2 ** 62, (1,)).item()))


def limit_items(items: Sequence, max_items: Optional[int]) -> list:
    items = list(items)
    return items[: int(max_items)] if max_items else items


def parse_size(size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    """``256`` -> (256, 256); ``[128, 256]`` -> (128, 256) as (height, width)."""
    if isinstance(size, (list, tuple)):
        if len(size) != 2:
            raise ValueError(f"size must be an int or [height, width], got {size}")
        return int(size[0]), int(size[1])
    return int(size), int(size)


def make_sample(spad: np.ndarray, gt: np.ndarray, name: str) -> Dict[str, object]:
    """The sample format every dataset returns.

    ``spad``: float tensor (T, H, W) of binary frames (or averages of several simulations).
    ``gt``: float tensor (C, H, W) in [0, 1], usually C = 1.
    ``name``: identifier used when saving predictions.
    """
    gt = np.asarray(gt, dtype=np.float32)
    if gt.ndim == 2:
        gt = gt[None]
    return {
        "spad": torch.from_numpy(np.ascontiguousarray(spad, dtype=np.float32)),
        "gt": torch.from_numpy(np.ascontiguousarray(gt)),
        "name": str(name),
    }
