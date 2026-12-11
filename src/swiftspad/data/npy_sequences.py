"""Pre-simulated binary SPAD sequences stored as NumPy files."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from torch.utils.data import Dataset

from ..registry import DATASETS
from .augment import random_flip_rot
from .common import find_split_dir, item_rng, limit_items, make_sample


@DATASETS.register("npy_sequences", aliases=("pregenerated", "npy"))
class NpySequenceDataset(Dataset):
    """Binary SPAD frames that were simulated beforehand (the layout of the paper's pre-generated IMNET data).

    Training split (``root/train``, searched recursively):
        ``<name>.npy``     uint8 array (T_full, H, W) of binary frames covering a whole image;
        ``<name>_gt.npy``  uint8 array (H, W), the clean image.
        Each sample takes ``num_frames`` consecutive frames from a random start and cuts a crop window that moves
        by whole pixels with a random velocity of at most ``max_velocity`` pixels per frame. The target is the
        clean image under the window of the centre frame.

    Test split (``root/test/crops`` or ``root/test``):
        ``*.npz`` files with ``spad`` (T, H, W) and ``gt`` ((T, H, W) or (H, W)) arrays; the first ``num_frames``
        frames are used and the target is the ground truth of the centre frame.

    Ground-truth values are divided by ``gt_scale`` (255 for 8-bit files).
    """

    def __init__(self, root: str, split: str = "train", num_frames: int = 24, crop_size: int = 256,
                 max_velocity: float = 0.5, augment: Optional[bool] = None, deterministic: Optional[bool] = None,
                 seed: int = 0, max_items: Optional[int] = None, gt_scale: float = 255.0):
        self.window_mode = split.lower() == "train"
        if self.window_mode:
            folder = find_split_dir(root, "train")
            files = [p for p in sorted(folder.rglob("*.npy")) if not p.name.endswith("_gt.npy")]
        else:
            folder = find_split_dir(root, split)
            if (folder / "crops").is_dir():
                folder = folder / "crops"
            files = sorted(folder.glob("*.npz"))
        self.folder = folder
        self.files = limit_items(files, max_items)
        if not self.files:
            raise FileNotFoundError(f"no {'.npy' if self.window_mode else '.npz'} files found in {folder}")
        self.num_frames = int(num_frames)
        self.crop_size = int(crop_size)
        self.max_velocity = float(max_velocity)
        self.augment = self.window_mode if augment is None else bool(augment)
        self.deterministic = (not self.window_mode) if deterministic is None else bool(deterministic)
        self.seed = int(seed)
        self.gt_scale = float(gt_scale)

    def __len__(self) -> int:
        return len(self.files)

    def _window(self, path: Path, rng: np.random.Generator):
        frames = np.load(path, mmap_mode="r")
        clean = np.load(path.with_name(f"{path.stem}_gt.npy"), mmap_mode="r")
        t_full, h, w = frames.shape
        n, size = self.num_frames, self.crop_size
        if t_full < n:
            raise ValueError(f"{path} has {t_full} frames but {n} are needed")
        start = int(rng.integers(0, t_full - n + 1))
        vx, vy = rng.uniform(-self.max_velocity, self.max_velocity, size=2)
        ox = (np.arange(n) * vx).astype(int)
        oy = (np.arange(n) * vy).astype(int)
        x_lo, x_hi = -ox.min(), w - size - ox.max()
        y_lo, y_hi = -oy.min(), h - size - oy.max()
        if x_hi < x_lo or y_hi < y_lo:
            x0, y0 = (w - size) // 2, (h - size) // 2
            ox[:] = 0
            oy[:] = 0
        else:
            x0 = int(rng.integers(x_lo, x_hi + 1))
            y0 = int(rng.integers(y_lo, y_hi + 1))
        spad = np.stack([frames[start + i, y0 + oy[i]:y0 + oy[i] + size, x0 + ox[i]:x0 + ox[i] + size]
                         for i in range(n)])
        mid = n // 2
        target = np.asarray(clean[y0 + oy[mid]:y0 + oy[mid] + size, x0 + ox[mid]:x0 + ox[mid] + size])
        return spad, target

    def __getitem__(self, index: int):
        rng = item_rng(self.seed, index, self.deterministic)
        path = self.files[index]
        if self.window_mode:
            spad, target = self._window(path, rng)
        else:
            with np.load(path) as data:
                spad = np.asarray(data["spad"][: self.num_frames])
                gt = np.asarray(data["gt"])
            if spad.shape[0] < self.num_frames:
                raise ValueError(f"{path} has {spad.shape[0]} frames but {self.num_frames} are needed")
            target = gt[: self.num_frames][self.num_frames // 2] if gt.ndim == 3 else gt
        if self.augment:
            spad, target = random_flip_rot(rng, spad, target)
        return make_sample(spad, target.astype(np.float32) / self.gt_scale, path.stem)
