import textwrap

import pytest
import torch
import torch.nn as nn

from swiftspad import BACKBONES, SPADRestorationModel, build_model, load_config, register_backbone
from swiftspad.backbones import UNet

from conftest import binary_frames


class FixedRGBNet(nn.Module):
    """A backbone with a fixed 3-channel input and no in_channels argument."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, 3, padding=1)

    def forward(self, x):
        return torch.sigmoid(self.conv(x))


def test_default_model():
    model = build_model(load_config())
    assert isinstance(model, SPADRestorationModel) and isinstance(model.backbone, UNet)
    assert model.num_frames == 24
    assert model.backbone.encoders[0].conv1.in_channels == 4
    with torch.no_grad():
        out = model(binary_frames(2, 24, 40, 36))
    assert out.shape == (2, 1, 40, 36)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_adapter_for_backbones_with_a_fixed_input_width():
    cfg = load_config(None, [f"backbone={{name: '{__file__}:FixedRGBNet', in_channels_arg: null, adapter_channels: 3}}"])
    model = build_model(cfg)
    assert isinstance(model.adapter, nn.Conv2d) and model.adapter.out_channels == 3
    assert model(binary_frames(1, 24, 16, 16)).shape == (1, 1, 16, 16)


def test_backbone_from_a_file(repo_root):
    path = (repo_root / "examples" / "custom_backbone.py").as_posix()
    model = build_model(load_config(None, [f"backbone={{name: '{path}:TinyResNet', width: 8, blocks: 1}}"]))
    assert model(binary_frames(1, 24, 20, 20)).shape == (1, 1, 20, 20)


def test_grouped_features_for_video_backbones(repo_root):
    path = (repo_root / "examples" / "custom_backbone.py").as_posix()
    cfg = load_config(None, [
        "frontend={type: swiftspad, num_frames: 8, groups: 3, channels: 4}",
        f"backbone={{name: '{path}:GroupFusionNet', flatten_groups: false, groups: 3, width: 8}}",
    ])
    model = build_model(cfg)
    assert model.num_frames == 24
    assert model.features(binary_frames(2, 24, 16, 16)).shape == (2, 3, 4, 16, 16)
    assert model(binary_frames(2, 24, 16, 16)).shape == (2, 1, 16, 16)


def test_grouped_features_are_flattened_for_2d_backbones():
    model = build_model(load_config(None, ["frontend={type: mean, num_frames: 8, groups: 3}"]))
    assert model.backbone.encoders[0].conv1.in_channels == 3


def test_frontend_stride_sets_the_unet_upscale():
    model = build_model(load_config(None, ["frontend.stride=2", "backbone.depths=[8, 16]"]))
    assert model.backbone.upscale == 2
    assert model(binary_frames(1, 24, 32, 32)).shape == (1, 1, 32, 32)


def test_registered_backbones_and_plugin_files(tmp_path):
    @register_backbone("test_identity_net")
    class IdentityNet(nn.Module):
        def __init__(self, in_channels):
            super().__init__()
            self.proj = nn.Conv2d(in_channels, 1, 1)

        def forward(self, x):
            return self.proj(x)

    assert "test_identity_net" in BACKBONES
    assert build_model(load_config(None, ["backbone={name: test_identity_net}"])).backbone.proj.in_channels == 4

    plugin = tmp_path / "my_plugin_models.py"
    plugin.write_text(textwrap.dedent("""
        import torch.nn as nn
        from swiftspad import register_backbone

        @register_backbone("plugin_net")
        class PluginNet(nn.Module):
            def __init__(self, in_channels, width=4):
                super().__init__()
                self.conv = nn.Conv2d(in_channels, 1, 1)

            def forward(self, x):
                return self.conv(x)
    """))
    model = build_model(load_config(None, [f"imports=['{plugin.as_posix()}']", "backbone={name: plugin_net}"]))
    assert type(model.backbone).__name__ == "PluginNet"


def test_unknown_backbone_lists_the_options():
    with pytest.raises(KeyError, match="unet"):
        build_model(load_config(None, ["backbone={name: no_such_net}"]))
