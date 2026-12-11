"""Video clips simulated frame by frame as binary SPAD frames (the "Interpolated I2-2000FPS" setting)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from ..registry import DATASETS
from ..simulator import SPADSimulator
from .augment import augment_sequence, cv2
from .common import (IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, find_split_dir, item_rng, limit_items, make_sample,
                     parse_size)


def _require_cv2():
    if cv2 is None:
        raise ImportError("reading video files needs OpenCV: pip install opencv-python-headless "
                          "(or store clips as folders of frame images)")


def count_frames(clip: Path) -> int:
    if clip.is_dir():
        return sum(1 for p in clip.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    _require_cv2()
    cap = cv2.VideoCapture(str(clip))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    cap.release()
    return total


def read_frames(clip: Path, num_frames: int, start: int = 0) -> List[np.ndarray]:
    """Up to ``num_frames`` grayscale uint8 frames starting at ``start``, from a video file or a frame folder."""
    if clip.is_dir():
        paths = sorted(p for p in clip.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        return [np.asarray(Image.open(p).convert("L")) for p in paths[start:start + num_frames]]
    _require_cv2()
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(start, max(0, total - 1))))
    frames = []
    while len(frames) < num_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


@DATASETS.register("video_folder", aliases=("videos", "video"))
class VideoFolderDataset(Dataset):
    """Clips of a high-frame-rate video, each frame simulated as one binary SPAD frame.

    ``root`` (or ``root/<split>`` if that folder exists) is searched recursively for video files
    (.mp4, .avi, .mov, .mkv; needs OpenCV) and for folders of frame images (one clip per folder).

    During training the clip start, a 90-degree rotation, a horizontal flip and the crop position are random;
    otherwise the clip starts at frame 0 and is centre-cropped. Short clips are padded by repeating the last
    frame. The target is the clean centre frame (index num_frames // 2) scaled to [0, 1].

    Args:
        root: folder with clips.
        split: ``"train"`` or ``"test"``; selects augmentation defaults and an optional sub-folder.
        num_frames: frames per sample (filled in from the model).
        crop_size: int or [height, width].
        augment: random start/rotation/flip/crop (default: on for the training split).
        num_spad_average: average this many independent simulations of each frame (1 = binary frames).
        gamma: decoding gamma before simulation; 1.0 (the default, as in the original code) uses the 8-bit
            values directly.
        q, dcr, rmax, exposure: simulator parameters, see :class:`swiftspad.SPADSimulator`.
        deterministic: same noise for an index on every pass (default: on except for training).
        seed: seed for the deterministic mode.
        max_items: use only the first N clips.
    """

    def __init__(self, root: str, split: str = "train", num_frames: int = 24,
                 crop_size: Union[int, Sequence[int]] = 256, augment: Optional[bool] = None,
                 num_spad_average: int = 1, gamma: float = 1.0, q: float = 0.5, dcr: float = 300.0,
                 rmax: float = 18580.85, exposure: float = 0.000202027, deterministic: Optional[bool] = None,
                 seed: int = 0, max_items: Optional[int] = None):
        is_train = split.lower() == "train"
        self.folder = find_split_dir(root, split, required=False)
        videos, frame_dirs = [], set()
        for p in sorted(self.folder.rglob("*")):
            if not p.is_file():
                continue
            suffix = p.suffix.lower()
            if suffix in VIDEO_EXTENSIONS:
                videos.append(p)
            elif suffix in IMAGE_EXTENSIONS:
                frame_dirs.add(p.parent)
        self.clips = limit_items(videos + sorted(frame_dirs), max_items)
        if not self.clips:
            raise FileNotFoundError(f"no video files or frame folders found in {self.folder}")
        self.num_frames = int(num_frames)
        self.size = parse_size(crop_size)
        self.augment = is_train if augment is None else bool(augment)
        self.deterministic = (not is_train) if deterministic is None else bool(deterministic)
        self.num_spad_average = max(1, int(num_spad_average))
        self.gamma = float(gamma)
        self.seed = int(seed)
        self.simulator = SPADSimulator(q=q, dcr=dcr, rmax=rmax, exposure=exposure)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int):
        rng = item_rng(self.seed, index, self.deterministic)
        clip = self.clips[index]
        n = self.num_frames
        max_start = max(0, count_frames(clip) - n)
        start = int(rng.integers(0, max_start + 1)) if self.augment and max_start > 0 else 0
        frames = read_frames(clip, n, start)
        if len(frames) < n:
            last = frames[-1] if frames else np.zeros(self.size, dtype=np.uint8)
            frames.extend([last] * (n - len(frames)))
        frames = augment_sequence(frames, self.size, self.augment, rng)

        clean = np.stack(frames).astype(np.float32) / 255.0
        if self.gamma != 1.0:
            clean = clean ** self.gamma
        if self.num_spad_average == 1:
            spad = self.simulator.sample(clean, rng)
        else:
            spad = np.mean([self.simulator.sample(clean, rng) for _ in range(self.num_spad_average)], axis=0)
        name = clip.stem if clip.is_file() else clip.name
        return make_sample(spad, clean[n // 2], name)
