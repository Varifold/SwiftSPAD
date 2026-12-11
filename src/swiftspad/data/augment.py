"""Augmentation and resizing helpers shared by the datasets."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

try:  # OpenCV is optional; it is only needed to read video files.
    import cv2
except ImportError:  # pragma: no cover - depends on the environment
    cv2 = None


def random_flip_rot(rng: np.random.Generator, *arrays: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Apply the same random horizontal flip, vertical flip and 90-degree rotation to every array.

    The last two axes are treated as (height, width), so the arrays may be (H, W) or (T, H, W).
    """
    flip_w = rng.random() > 0.5
    flip_h = rng.random() > 0.5
    k = int(rng.integers(0, 4))
    out = []
    for a in arrays:
        if flip_w:
            a = np.flip(a, axis=-1)
        if flip_h:
            a = np.flip(a, axis=-2)
        if k:
            a = np.rot90(a, k, axes=(-2, -1))
        out.append(np.ascontiguousarray(a))
    return tuple(out)


def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an 8-bit grayscale image (OpenCV's INTER_AREA when available, as in the original code)."""
    if cv2 is not None:
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return np.asarray(Image.fromarray(image).resize((width, height), Image.BILINEAR))


def augment_sequence(frames: Sequence[np.ndarray], size: Tuple[int, int], augment: bool,
                     rng: np.random.Generator) -> List[np.ndarray]:
    """Crop a list of grayscale frames to ``size`` = (height, width).

    Frames smaller than the target are first enlarged. With ``augment`` the whole sequence gets one random
    rotation (multiple of 90 degrees), one random horizontal flip and one random crop position; otherwise it is
    centre-cropped.
    """
    if not frames:
        return []
    h_out, w_out = size
    h_in, w_in = frames[0].shape
    if h_in < h_out or w_in < w_out:
        new_w, new_h = max(w_in, w_out), max(h_in, h_out)
        frames = [resize_image(f, new_w, new_h) for f in frames]
        h_in, w_in = frames[0].shape

    if augment:
        flip = rng.random() < 0.5
        k = int(rng.integers(0, 4))
        h_post, w_post = (w_in, h_in) if k % 2 == 1 else (h_in, w_in)
        top = int(rng.integers(0, max(0, h_post - h_out) + 1))
        left = int(rng.integers(0, max(0, w_post - w_out) + 1))
    else:
        flip, k = False, 0
        top, left = (h_in - h_out) // 2, (w_in - w_out) // 2

    out = []
    for frame in frames:
        if k:
            frame = np.rot90(frame, k=k)
        if flip:
            frame = np.flip(frame, axis=1)
        out.append(np.ascontiguousarray(frame[top:top + h_out, left:left + w_out]))
    return out
