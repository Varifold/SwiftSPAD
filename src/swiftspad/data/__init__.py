"""Built-in datasets and the dataset builder.

Any ``torch.utils.data.Dataset`` can be used for training if each item is a dict with

* ``"spad"``: float tensor (T, H, W) of binary SPAD frames,
* ``"gt"``: float tensor (C, H, W) in [0, 1] (C = 1 for grayscale),
* ``"name"`` (optional): a string used when saving predictions,

or a tuple ``(spad, gt)``.
"""
from __future__ import annotations

from typing import Any, Optional

from torch.utils.data import Dataset

from ..registry import DATASETS, accepts_argument
from .common import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, find_split_dir, make_sample
from .moving_crops import MovingCropsDataset
from .npy_sequences import NpySequenceDataset
from .video_folder import VideoFolderDataset

__all__ = [
    "IMAGE_EXTENSIONS", "VIDEO_EXTENSIONS", "MovingCropsDataset", "NpySequenceDataset", "VideoFolderDataset",
    "build_dataset", "find_split_dir", "make_sample",
]


def build_dataset(spec: Optional[Any], num_frames: Optional[int] = None, split: Optional[str] = None):
    """Build a dataset from a config mapping such as ``{"name": "moving_crops", "root": "data/imagenet"}``.

    ``num_frames`` and ``split`` are filled in when the dataset takes them and the config does not set them.
    """
    if spec is None:
        return None
    if isinstance(spec, Dataset):
        return spec
    spec = dict(spec)
    name = spec.pop("name", None)
    if name is None:
        raise ValueError("dataset config needs a 'name' (registered name, import path or file path)")
    cls = DATASETS.get(name)
    if num_frames is not None and "num_frames" not in spec and accepts_argument(cls, "num_frames", allow_var_kwargs=False):
        spec["num_frames"] = num_frames
    if split is not None and "split" not in spec and accepts_argument(cls, "split", allow_var_kwargs=False):
        spec["split"] = split
    return cls(**spec)
