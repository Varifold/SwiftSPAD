# SwiftSPAD

SwiftSPAD is a small learnable frontend that turns a stack of binary SPAD frames into a few feature maps for an
ordinary image-restoration network. Each output channel combines a K×K spatial kernel with one temporal weight
per frame (a depthwise-separable spatio-temporal filter), so the frontend has C·(M + K²) parameters: 196 with
the paper's settings of C = 4 channels, M = 24 frames and K = 5.

This repository contains the frontend, the U-Net baseline, three dataset loaders with a SPAD simulator, and a
training and evaluation pipeline. Other backbones and datasets plug in through the config file.

The method is described in V. Karlsson, M. Krahn, A. Suonsivu, E. Acar and J. Kämäräinen,
*A Lightweight Frontend for Efficient SPAD Image Restoration*, ICIP 2026 Satellite Workshop on Time-Resolved
Computational Imaging ([citation](#citation)).

## Installation

```bash
git clone https://github.com/Varifold/SwiftSPAD.git
cd SwiftSPAD
pip install -e .            # add [video] to read .mp4 files and [dev] for the tests
```

Python 3.10 or newer and PyTorch 2.0 or newer are needed. If pip would pick the wrong PyTorch build for your
GPU, install PyTorch first by following the instructions on pytorch.org.

## Quick start

The toy data take a few seconds to generate and the run takes under a minute on a CPU:

```bash
python examples/make_toy_data.py data/toy
swiftspad train -c configs/toy.yaml
```

Every run writes a folder `experiments/<experiment>_<date>_<time>/` with

| file | contents |
|---|---|
| `config.yaml` | the full configuration of the run |
| `log.csv`, `log.txt` | training loss, validation PSNR/SSIM and timing per epoch |
| `best.pth`, `last.pth` | weights with the best validation PSNR, and the latest weights |
| `metrics.json` | best PSNR/SSIM, the epoch they were reached and parameter counts |
| `samples/` | rows of [average of the binary frames, prediction, target] for some validation samples |

Then:

```bash
swiftspad eval --checkpoint experiments/<run>/best.pth                  # PSNR/SSIM on the validation data
swiftspad predict --checkpoint experiments/<run>/best.pth -i rec.npy -o out/ --window-step 24
swiftspad flops -c configs/imnet_unet.yaml                              # operations and parameters
swiftspad list                                                          # built-in components
```

`predict` reads (T, H, W) stacks of binary frames from `.npy` or `.npz` files and reconstructs the first
`num_frames` frames (or those from `--start`); with `--window-step N` it writes one image for every N frames.

## How the pieces fit

```
binary frames (B, T, H, W) -> frontend -> [1x1 adapter] -> backbone -> image (B, 1, H, W)
```

A YAML config names the frontend, the backbone and the datasets, and any value can be changed on the command
line:

```bash
swiftspad train -c configs/imnet_unet.yaml frontend.channels=8 train.epochs=50 data.batch_size=8
```

A config can start from another one with `_base_: other.yaml`. A section that contains `_delete_: true`
replaces the inherited section instead of being merged into it, which is useful when switching to a component
with different arguments (see `configs/imnet_mean.yaml`).

## Using your own backbone

A backbone is any `nn.Module` that takes the frontend features (B, C, H, W) and returns the restored image
(B, 1, H, W) in [0, 1]. The number of feature channels is passed to the constructor argument `in_channels`.

```python
# my_models.py
import torch
import torch.nn as nn

class MyNet(nn.Module):
    def __init__(self, in_channels, width=64):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(in_channels, width, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, x):
        return torch.sigmoid(self.body(x))
```

```yaml
backbone:
  name: my_models.py:MyNet      # a file path, or an import path such as my_package.models:MyNet
  width: 64                     # everything else is passed to the constructor
```

Further keys in the `backbone` section:

| key | meaning |
|---|---|
| `in_channels_arg` | name of the constructor argument that receives the channel count (default `in_channels`; `null` passes nothing) |
| `adapter_channels` | first map the frontend channels to this many with a learnable 1×1 convolution, e.g. `3` for a network built for RGB input |
| `flatten_groups` | with a grouped frontend, `false` passes (B, G, C, H, W) to the backbone instead of (B, G·C, H, W) |

For an existing network with a fixed 3-channel input, use `in_channels_arg: null` and `adapter_channels: 3`.
If the backbone has an `upscale` argument and the frontend uses a stride above 1, the stride is passed to it.
Classes can also be registered by name with `@swiftspad.register_backbone("my_net")`; list the module under
`imports:` in the config so that it is imported before the model is built. `examples/custom_backbone.py` has
a plain example and one that keeps the group axis.

## Using your own dataset

Any `torch.utils.data.Dataset` works if each item is a dict with

* `spad`: float tensor (T, H, W) of binary frames,
* `gt`: float tensor (1, H, W) with values in [0, 1],
* `name` (optional): a string used as the file name of saved predictions.

```yaml
data:
  train:
    name: my_data.py:MyDataset
    root: /path/to/data
  val:
    name: my_data.py:MyDataset
    root: /path/to/data
```

The remaining keys go to the constructor. `num_frames` (frames per group × groups of the frontend) and `split`
(`"train"` for `data.train`, `"test"` for `data.val`) are filled in when the constructor takes them and the
config does not set them. See `examples/custom_dataset.py`.

## Built-in components

### Frontends

| type | what it does | parameters |
|---|---|---|
| `swiftspad` (`kernel`) | separable spatio-temporal filter; arguments `num_frames`, `channels`, `kernel_size`, `stride`, `groups`, `order` | C·(M + K²) |
| `mean` (`group_mean`) | average of the frames of each group; with `channels` set, a learnable 1×1 convolution follows | 0, or 2C |
| `raw` | the binary frames themselves as channels | 0 |
| `conv3d` | one dense M×K×K kernel per channel (the 3D-Conv reference) | C·M·K² |

`order: temporal_first` (Pathway A in the paper, the default) and `order: spatial_first` (Pathway B) give the
same output and differ only in how it is computed. With `groups: G` a frontend takes G·M frames and processes
each group of M consecutive frames with the same weights, as in the (G, K) inputs used with QUIVER in the paper.

### Datasets

| name | input | target |
|---|---|---|
| `moving_crops` (`imnet`) | still images in `root/Train` and `root/Test`; a crop window moves across each image (`motion: linear`, `nonlinear` or `mixed`, at most `max_velocity` pixels per frame) and every frame is simulated | the crop at the centre frame, in linear intensity (8-bit values decoded with gamma 2.2) |
| `npy_sequences` (`pregenerated`) | binary frames simulated beforehand: `root/train/**/<name>.npy` (T, H, W) with `<name>_gt.npy`, and `root/test/crops/*.npz` | the clean crop at the centre frame, divided by 255 |
| `video_folder` (`videos`) | video files (.mp4, .avi, .mov, .mkv; needs OpenCV) or folders of frame images; every frame is simulated | the clean centre frame, divided by 255 |

Split folders may be spelled `train`/`Train`, and the validation section can name another split, for example
`split: val`. Training samples are augmented and random. Validation samples are the same on every pass (motion
and noise are seeded per sample), so validation PSNR can be compared between epochs and runs.

### Simulator

`SPADSimulator(q=0.5, dcr=300.0, rmax=18580.85, exposure=0.000202027)` models Poisson photon arrivals at
`rmax` photons/s for intensity 1, a photon detection efficiency `q`, dark counts at `dcr` Hz and an exposure of
`exposure` seconds per binary frame. A pixel reads 1 with probability 1 − exp(−(q·rmax·T·I + dcr·T)). The
default values are those of the original code. All three datasets accept `q`, `dcr`, `rmax` and `exposure`,
and `sample_torch` simulates frames on the GPU.

## Code from other projects

The repository contains no code from QUIVER, VmambaIR, Restormer/BasicSR or EMA-VFI. Those models can be
used as backbones through the `backbone` section if you install them separately under their own licences.

## Tests

```bash
pip install -e .[dev]
pytest
```

The tests take about ten seconds on a CPU. Among other things they check that both pathways give the same
output, that the separable filter equals a rank-one 3D convolution, that converted checkpoints of the original
code reproduce its outputs, and that the simulator's closed form matches step-by-step sampling.

## Repository layout

```
src/swiftspad/
  frontends.py      SwiftSPAD, mean, raw and 3D-convolution frontends
  backbones/unet.py U-Net baseline
  model.py          frontend + adapter + backbone, built from the config
  simulator.py      SPAD photon-detection model
  data/             moving_crops, npy_sequences, video_folder, toy data
  train.py          training loop
  evaluate.py       evaluation and inference
  sweep.py          grids of runs over config values
  flops.py          operation and parameter counts
  compat.py         loading checkpoints of the original code
  config.py         YAML configs and command-line overrides
  cli.py            the swiftspad command
configs/            paper settings, toy run and the Table 4 sweep
examples/           your own backbone and dataset, toy data
tests/
```

## Citation

```bibtex
@inproceedings{karlsson2026swiftspad,
  title     = {A Lightweight Frontend for Efficient SPAD Image Restoration},
  author    = {Karlsson, Ville and Krahn, Maximilian and Suonsivu, Aleksi and Acar, Erman and K{\"a}m{\"a}r{\"a}inen, Joni},
  booktitle = {2026 IEEE International Conference on Image Processing (ICIP), Satellite Workshop on Time-Resolved Computational Imaging},
  publisher = {IEEE},
  year      = {2026}
}
```

## License

No license has been chosen yet. Add a `LICENSE` file before making the repository public.
