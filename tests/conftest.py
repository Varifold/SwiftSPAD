import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory):
    from swiftspad.data.toy import make_toy_data

    return make_toy_data(tmp_path_factory.mktemp("toy"), seed=0)


@pytest.fixture
def repo_root():
    return REPO


def binary_frames(b, t, h, w, p=0.3, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(b, t, h, w, generator=g) < p).to(dtype)


@pytest.fixture
def frames():
    return binary_frames


def small_config(toy_root, tmp_path, **extra):
    """A tiny CPU configuration on the toy image folder."""
    from swiftspad.config import load_config

    overrides = [
        f"output_dir={tmp_path / 'experiments'}",
        "device=cpu",
        "frontend.num_frames=8",
        "backbone.depths=[8, 16]",
        "data.batch_size=4",
        "data.num_workers=0",
        "data.train={name: moving_crops, root: '%s', crop_size: 32}" % (toy_root / "images").as_posix(),
        "data.val={name: moving_crops, root: '%s', crop_size: 32, max_items: 6}" % (toy_root / "images").as_posix(),
        "train.epochs=2",
        "train.val_every=1",
        "train.lr=1e-3",
        "train.log_every=0",
    ]
    overrides += [f"{k}={v}" for k, v in extra.items()]
    return load_config(None, overrides)


@pytest.fixture
def make_small_config():
    return small_config


sys.path.insert(0, str(REPO))  # lets tests import examples/ by file path relative to the repository
