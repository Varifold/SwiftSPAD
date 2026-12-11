"""Checkpoints of the original code load into the library and give the same outputs."""
import torch
import torch.nn as nn

from swiftspad import UNet, build_frontend
from swiftspad.cli import main
from swiftspad.compat import convert_legacy_state_dict
from swiftspad.evaluate import load_model

from conftest import binary_frames


# The original per-channel frontend, copied from the training code, as the reference.
class DirectKernel(nn.Module):
    def __init__(self, T):
        super().__init__()
        self.h = nn.Parameter(torch.randn(T) * 0.02)

    def forward(self):
        return self.h


class SpatioTemporalUnit(nn.Module):
    def __init__(self, seq_len, ksize=3, stride=1):
        super().__init__()
        self.spatial = nn.Conv2d(1, 1, ksize, stride, padding=ksize // 2, bias=False)
        self.temporal = DirectKernel(seq_len)

    def forward(self, x):
        B, T, H, W = x.shape
        f = self.spatial(x.view(B * T, 1, H, W))
        H2, W2 = f.shape[-2:]
        f = f.view(B, T, H2, W2)
        y = torch.tensordot(f, self.temporal(), dims=([1], [0]))
        return y.unsqueeze(1)


class SpatioTemporalLayer(nn.Module):
    def __init__(self, k, seq_len, ksize=3, stride=1):
        super().__init__()
        self.units = nn.ModuleList([SpatioTemporalUnit(seq_len, ksize, stride) for _ in range(k)])

    def forward(self, x):
        return torch.cat([u(x) for u in self.units], dim=1)


def legacy_state(layer, unet=None, prefix=""):
    state = {prefix + "frontend." + k: v for k, v in layer.state_dict().items()}
    if unet is not None:
        state.update({prefix + k: v for k, v in unet.state_dict().items()})
    return state


def test_frontend_units_convert_exactly():
    torch.manual_seed(0)
    legacy = SpatioTemporalLayer(k=6, seq_len=10, ksize=5)
    new_state, info = convert_legacy_state_dict(legacy_state(legacy))
    assert info["frontend"] == {"type": "swiftspad", "num_frames": 10, "channels": 6, "kernel_size": 5}
    frontend = build_frontend(info["frontend"])
    frontend.load_state_dict({k[len("frontend."):]: v for k, v in new_state.items()})
    x = binary_frames(2, 10, 21, 17)
    with torch.no_grad():
        assert torch.allclose(legacy(x), frontend(x), atol=1e-6)


def test_legacy_unet_checkpoint_loads_and_matches(tmp_path):
    torch.manual_seed(1)
    legacy = SpatioTemporalLayer(k=6, seq_len=10, ksize=5)
    unet = UNet(in_channels=6, depths=(8, 16, 32))
    with torch.no_grad():  # non-trivial batch-norm statistics
        for m in unet.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.uniform_(-0.1, 0.1)
                m.running_var.uniform_(0.5, 1.5)
    path = tmp_path / "legacy.pth"
    torch.save(legacy_state(legacy, unet, prefix="module."), path)  # saved from DataParallel
    model = load_model(str(path))
    assert model.config["backbone"]["depths"] == [8, 16, 32]
    x = binary_frames(2, 10, 32, 32)
    unet.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), unet(legacy(x)), atol=1e-6)


def test_frontend_only_conversion_of_another_architecture(tmp_path):
    torch.manual_seed(2)
    legacy = SpatioTemporalLayer(k=4, seq_len=24, ksize=5)
    state = legacy_state(legacy)
    state["body.0.weight"] = torch.zeros(3)  # layers of a backbone that is not part of the library
    path = tmp_path / "basicsr.pth"
    torch.save({"params": state}, path)
    out = tmp_path / "converted.pth"
    main(["convert", str(path), str(out)])
    checkpoint = torch.load(out, weights_only=True)
    assert set(checkpoint["model"]) == {"frontend.spatial_weight", "frontend.temporal_weight"}
    assert checkpoint["config"]["frontend"]["channels"] == 4
