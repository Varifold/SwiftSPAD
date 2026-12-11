"""Small synthetic datasets in the layouts of the built-in datasets, for smoke tests and first runs."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from ..simulator import SPADSimulator
from .moving_crops import translate_crops


def random_scene(rng: np.random.Generator, height: int, width: int, shapes: int = 12) -> np.ndarray:
    """A uint8 grayscale image with a gradient background, rectangles, ellipses and lines."""
    yy, xx = np.mgrid[0:height, 0:width]
    angle = rng.uniform(0, 2 * np.pi)
    ramp = np.cos(angle) * xx / width + np.sin(angle) * yy / height
    base = 40 + 80 * (ramp - ramp.min()) / (np.ptp(ramp) + 1e-9)
    image = Image.fromarray(base.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for _ in range(shapes):
        x0, x1 = sorted(rng.integers(0, width, size=2))
        y0, y1 = sorted(rng.integers(0, height, size=2))
        value = int(rng.integers(0, 256))
        kind = rng.integers(0, 3)
        if kind == 0:
            draw.rectangle([x0, y0, x1, y1], fill=value)
        elif kind == 1:
            draw.ellipse([x0, y0, x1, y1], fill=value)
        else:
            draw.line([x0, y0, x1, y1], fill=value, width=int(rng.integers(1, 4)))
    return np.asarray(image)


def make_image_folder(root: str, num_train: int = 32, num_test: int = 8, size: Tuple[int, int] = (96, 96),
                      seed: int = 0) -> Path:
    """``root/Train`` and ``root/Test`` with PNG images (for ``moving_crops``)."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for split, count in (("Train", num_train), ("Test", num_test)):
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            Image.fromarray(random_scene(rng, *size)).save(folder / f"image_{i:04d}.png")
    return root


def make_video_folder(root: str, num_train: int = 6, num_test: int = 2, num_frames: int = 32,
                      size: Tuple[int, int] = (80, 80), max_velocity: float = 0.4, seed: int = 0) -> Path:
    """``root/train/clip_XXXX/frame_XXXX.png`` and ``root/test/...`` with a scene panning past (for ``video_folder``)."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    h, w = size
    margin = int(np.ceil(max_velocity * num_frames)) + 2
    for split, count in (("train", num_train), ("test", num_test)):
        for c in range(count):
            folder = root / split / f"clip_{c:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            scene = random_scene(rng, h + 2 * margin, w + 2 * margin).astype(np.float32)
            vx, vy = rng.uniform(-max_velocity, max_velocity, size=2)
            t = np.arange(num_frames)
            frames = translate_crops(scene, margin + vx * t, margin + vy * t, (h, w))
            for i, frame in enumerate(frames):
                Image.fromarray(np.clip(frame + 0.5, 0, 255).astype(np.uint8)).save(folder / f"frame_{i:04d}.png")
    return root


def make_npy_sequences(root: str, num_train: int = 6, num_test: int = 2, num_frames: int = 48,
                       size: Tuple[int, int] = (96, 96), crop_size: int = 64, seed: int = 0,
                       simulator: Optional[SPADSimulator] = None) -> Path:
    """Pre-simulated binary sequences in the ``npy_sequences`` layout."""
    rng = np.random.default_rng(seed)
    simulator = simulator or SPADSimulator()
    root = Path(root)
    train = root / "train"
    crops = root / "test" / "crops"
    train.mkdir(parents=True, exist_ok=True)
    crops.mkdir(parents=True, exist_ok=True)
    for i in range(num_train):
        clean = random_scene(rng, *size)
        intensity = np.broadcast_to(clean / 255.0, (num_frames, *size))
        np.save(train / f"seq_{i:04d}.npy", simulator.sample(intensity, rng))
        np.save(train / f"seq_{i:04d}_gt.npy", clean)
    for i in range(num_test):
        clean = random_scene(rng, crop_size, crop_size)
        stack = np.broadcast_to(clean, (num_frames, crop_size, crop_size))
        np.savez(crops / f"crop_{i:04d}.npz", spad=simulator.sample(stack / 255.0, rng), gt=np.ascontiguousarray(stack))
    return root


def make_toy_data(root: str, seed: int = 0) -> Path:
    """All three toy datasets under ``root/images``, ``root/videos`` and ``root/npy``."""
    root = Path(root)
    make_image_folder(root / "images", seed=seed)
    make_video_folder(root / "videos", seed=seed + 1)
    make_npy_sequences(root / "npy", seed=seed + 2)
    return root
