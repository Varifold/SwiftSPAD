"""Moving crops of still images, simulated as binary SPAD frames (the "Simulated IMNET" setting)."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from ..registry import DATASETS
from ..simulator import SPADSimulator
from .augment import random_flip_rot
from .common import IMAGE_EXTENSIONS, find_split_dir, item_rng, limit_items, list_files, make_sample


def translate_crops(image: np.ndarray, xs: np.ndarray, ys: np.ndarray, size) -> np.ndarray:
    """Crops of ``size`` (int or (height, width)) whose top-left corners sit at real-valued positions
    (xs[t], ys[t]), sampled bilinearly. The crops must lie inside the image."""
    ch, cw = (size, size) if np.isscalar(size) else size
    padded = np.pad(image, ((0, 1), (0, 1)), mode="edge")
    out = np.empty((len(xs), ch, cw), dtype=np.float32)
    for t, (x, y) in enumerate(zip(xs, ys)):
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        if x0 < 0 or y0 < 0 or y0 + ch > image.shape[0] or x0 + cw > image.shape[1]:
            raise ValueError(f"crop at ({x:.2f}, {y:.2f}) of size {ch}x{cw} leaves the {image.shape} image")
        ax, ay = float(x - x0), float(y - y0)
        a = padded[y0:y0 + ch, x0:x0 + cw]
        b = padded[y0:y0 + ch, x0 + 1:x0 + cw + 1]
        c = padded[y0 + 1:y0 + ch + 1, x0:x0 + cw]
        d = padded[y0 + 1:y0 + ch + 1, x0 + 1:x0 + cw + 1]
        out[t] = (1 - ay) * ((1 - ax) * a + ax * b) + ay * ((1 - ax) * c + ax * d)
    return out


@DATASETS.register("moving_crops", aliases=("imnet",))
class MovingCropsDataset(Dataset):
    """A crop window moves across a still image; every frame is simulated as a binary SPAD frame.

    Folder layout: ``root/Train`` and ``root/Test`` (any capitalisation), searched recursively for images.
    Images are converted to grayscale and enlarged if smaller than the crop.

    The window follows ``p(t) = p_c + v (t - t_c)`` with ``v`` drawn uniformly from
    [-max_velocity, max_velocity] pixels per frame on each axis (as in the original loader); ``"nonlinear"``
    motion adds a random constant acceleration ``0.5 a (t - t_c)^2``, and ``"mixed"`` picks one of the two at
    random. The centre frame t_c = num_frames // 2 lies on the pixel grid, and the target is the exact crop at
    that frame. Pixel values are linearised with ``gamma`` before simulation, and the target is in the same
    linear units.

    Args:
        root: dataset folder.
        split: ``"train"`` or ``"test"`` (sub-folder name).
        num_frames: frames per sample (filled in from the model).
        crop_size: side of the square crop.
        max_velocity: maximum speed in pixels per frame.
        motion: ``"linear"``, ``"nonlinear"`` or ``"mixed"``.
        max_acceleration: maximum acceleration in pixels per frame^2 (default 2 * max_velocity / num_frames).
        augment: random flips and rotations of the source image (default: on for the training split).
        gamma: decoding gamma applied to 8-bit values (2.2 as in the original code; 1 disables it).
        q, dcr, rmax, exposure: simulator parameters, see :class:`swiftspad.SPADSimulator`.
        deterministic: same motion and noise for an index on every pass (default: on except for training).
        seed: seed for the deterministic mode.
        max_items: use only the first N images (e.g. a fixed validation subset).
    """

    def __init__(self, root: str, split: str = "train", num_frames: int = 24, crop_size: int = 256,
                 max_velocity: float = 0.5, motion: str = "linear", max_acceleration: Optional[float] = None,
                 augment: Optional[bool] = None, gamma: float = 2.2, q: float = 0.5, dcr: float = 300.0,
                 rmax: float = 18580.85, exposure: float = 0.000202027, deterministic: Optional[bool] = None,
                 seed: int = 0, max_items: Optional[int] = None, extensions: Iterable[str] = IMAGE_EXTENSIONS):
        if motion not in ("linear", "nonlinear", "mixed"):
            raise ValueError(f"motion must be 'linear', 'nonlinear' or 'mixed', got {motion!r}")
        is_train = split.lower() == "train"
        self.folder = find_split_dir(root, split)
        self.files = limit_items(list_files(self.folder, extensions), max_items)
        if not self.files:
            raise FileNotFoundError(f"no images found in {self.folder}")
        self.num_frames = int(num_frames)
        self.crop_size = int(crop_size)
        self.max_velocity = float(max_velocity)
        self.motion = motion
        self.max_acceleration = (2.0 * self.max_velocity / self.num_frames if max_acceleration is None
                                 else float(max_acceleration))
        self.augment = is_train if augment is None else bool(augment)
        self.deterministic = (not is_train) if deterministic is None else bool(deterministic)
        self.gamma = float(gamma)
        self.seed = int(seed)
        self.simulator = SPADSimulator(q=q, dcr=dcr, rmax=rmax, exposure=exposure)

    def __len__(self) -> int:
        return len(self.files)

    def _load(self, index: int):
        for attempt in range(10):
            path = self.files[(index + attempt) % len(self.files)]
            try:
                image = Image.open(path).convert("L")
            except Exception as exc:  # corrupt file: use the next one
                warnings.warn(f"could not read {path}: {exc}")
                continue
            w, h = image.size
            if w < self.crop_size or h < self.crop_size:
                scale = max(self.crop_size / w, self.crop_size / h) * 1.1
                image = image.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
            return path, np.asarray(image, dtype=np.float32)
        raise RuntimeError(f"could not read any image near index {index}")

    def trajectory(self, rng: np.random.Generator) -> np.ndarray:
        """Offsets (num_frames, 2) of the crop window, as (dx, dy) relative to the centre frame."""
        tau = (np.arange(self.num_frames) - self.num_frames // 2).astype(np.float64)
        velocity = rng.uniform(-self.max_velocity, self.max_velocity, size=2)
        offsets = tau[:, None] * velocity[None, :]
        kind = self.motion
        if kind == "mixed":
            kind = "linear" if rng.random() < 0.5 else "nonlinear"
        if kind == "nonlinear":
            acceleration = rng.uniform(-self.max_acceleration, self.max_acceleration, size=2)
            offsets = offsets + 0.5 * tau[:, None] ** 2 * acceleration[None, :]
        return offsets

    def __getitem__(self, index: int):
        rng = item_rng(self.seed, index, self.deterministic)
        path, image = self._load(index)
        if self.augment:
            (image,) = random_flip_rot(rng, image)
        linear = (image / 255.0) ** self.gamma if self.gamma != 1.0 else image / 255.0
        h, w = linear.shape
        size = self.crop_size

        offsets = self.trajectory(rng)
        dx, dy = offsets[:, 0], offsets[:, 1]
        x_lo, x_hi = int(np.ceil(-dx.min())), int(np.floor(w - size - dx.max()))
        y_lo, y_hi = int(np.ceil(-dy.min())), int(np.floor(h - size - dy.max()))
        if x_hi < x_lo or y_hi < y_lo:  # path does not fit: static centre crop, as in the original loader
            xc, yc = (w - size) // 2, (h - size) // 2
            dx, dy = np.zeros_like(dx), np.zeros_like(dy)
        else:
            xc = int(rng.integers(x_lo, x_hi + 1))
            yc = int(rng.integers(y_lo, y_hi + 1))

        clean = translate_crops(linear.astype(np.float32), xc + dx, yc + dy, size)
        target = linear[yc:yc + size, xc:xc + size]
        spad = self.simulator.sample(clean, rng)
        return make_sample(spad, target, Path(path).stem)
