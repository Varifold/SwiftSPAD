import torch
import torch.nn as nn

from swiftspad import build_model, load_config
from swiftspad.flops import count_ops, model_complexity


def test_layer_counts():
    x = torch.zeros(1, 3, 10, 10)
    assert count_ops(nn.Conv2d(3, 8, 3, padding=1), x) == 10 * 10 * 8 * 3 * 9
    assert count_ops(nn.Conv2d(3, 6, 3, padding=1, groups=3), x) == 10 * 10 * 6 * 1 * 9
    assert count_ops(nn.ConvTranspose2d(3, 4, 2, stride=2), x) == 10 * 10 * 3 * 4 * 4
    assert count_ops(nn.BatchNorm2d(3).eval(), x) == 2 * 300
    assert count_ops(nn.Linear(10, 5), torch.zeros(4, 10)) == 4 * 5 * 10


def test_unet_count_reproduces_paper_table3_backbone():
    # Table 3: "Backbone (U-Net) 26.80 GFLOPs" for the default 4-channel input at 256 x 256.
    c = model_complexity(build_model(load_config()), 256, 256)
    assert round(c["backbone_ops"] / 1e9, 2) == 26.80
    assert c["frontend_ops"] == 4 * (24 + 25) * 256 * 256
    assert c["feature_shape"] == [4, 256, 256]
