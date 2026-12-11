"""An example dataset that plugs into SwiftSPAD: paired binary stacks and clean images on disk.

Layout::

    <root>/<split>/<name>.npy   uint8 or bool array (T_total, H, W) of binary frames, T_total >= num_frames
    <root>/<split>/<name>.png   clean grayscale image (H, W) for the centre of the window

Use it with ``name: examples/custom_dataset.py:PairedStackDataset`` in the ``data.train``/``data.val``
sections of a config. ``num_frames`` and ``split`` are filled in automatically when the constructor takes
them. Each item must be a dict with ``spad`` (T, H, W) and ``gt`` (C, H, W) float tensors, as below.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PairedStackDataset(Dataset):
    def __init__(self, root: str, split: str = "train", num_frames: int = 24):
        self.folder = Path(root) / split
        self.stacks = sorted(self.folder.glob("*.npy"))
        if not self.stacks:
            raise FileNotFoundError(f"no .npy stacks in {self.folder}")
        self.num_frames = num_frames

    def __len__(self):
        return len(self.stacks)

    def __getitem__(self, index):
        path = self.stacks[index]
        frames = np.load(path, mmap_mode="r")
        start = (frames.shape[0] - self.num_frames) // 2  # window centred on the stack
        spad = np.asarray(frames[start:start + self.num_frames], dtype=np.float32)
        gt = np.asarray(Image.open(path.with_suffix(".png")).convert("L"), dtype=np.float32) / 255.0
        return {"spad": torch.from_numpy(spad), "gt": torch.from_numpy(gt)[None], "name": path.stem}


def write_example_data(root: str, count: int = 8, frames: int = 32, size: int = 64, seed: int = 0) -> None:
    """Fill ``root/train`` and ``root/test`` with synthetic pairs in the layout above."""
    from swiftspad import SPADSimulator
    from swiftspad.data.toy import random_scene

    rng = np.random.default_rng(seed)
    simulator = SPADSimulator()
    for split in ("train", "test"):
        folder = Path(root) / split
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            clean = random_scene(rng, size, size)
            stack = simulator.sample(np.broadcast_to(clean / 255.0, (frames, size, size)), rng)
            np.save(folder / f"pair_{i:03d}.npy", stack)
            Image.fromarray(clean).save(folder / f"pair_{i:03d}.png")


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "data/toy/pairs"
    write_example_data(target)
    print(f"example pairs written to {target}")
