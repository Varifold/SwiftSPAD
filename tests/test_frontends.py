import pytest
import torch
import torch.nn.functional as F

from swiftspad import Conv3DFrontend, MeanFrontend, RawFrontend, SwiftSPADFrontend, build_frontend
from swiftspad.frontends import conv_output_size

from conftest import binary_frames


def test_defaults_are_the_paper_settings():
    f = SwiftSPADFrontend()
    assert (f.num_frames, f.out_channels, f.kernel_size, f.groups) == (24, 4, 5, 1)
    assert f.spatial_weight.shape == (4, 1, 5, 5)
    assert f.temporal_weight.shape == (4, 24)
    assert sum(p.numel() for p in f.parameters()) == 4 * (24 + 25)


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_temporal_first_equals_spatial_first(stride):
    torch.manual_seed(0)
    f = SwiftSPADFrontend(num_frames=12, channels=3, kernel_size=5, stride=stride).double()
    x = binary_frames(2, 12, 19, 23, dtype=torch.float64)
    a = f(x)
    f.order = "spatial_first"
    b = f(x)
    assert a.shape == (2, 3, conv_output_size(19, 5, stride), conv_output_size(23, 5, stride))
    assert torch.allclose(a, b, atol=1e-12)


def test_matches_the_defining_formula():
    torch.manual_seed(1)
    f = SwiftSPADFrontend(num_frames=6, channels=2, kernel_size=3).double()
    x = binary_frames(1, 6, 10, 10, dtype=torch.float64)
    expected = []
    for c in range(2):
        weighted = sum(f.temporal_weight[c, t] * x[:, t:t + 1] for t in range(6))  # sum_t h_c(t) X_t
        expected.append(F.conv2d(weighted, f.spatial_weight[c:c + 1], padding=1))  # W_c * (...)
    assert torch.allclose(f(x), torch.cat(expected, dim=1), atol=1e-12)


def test_groups_share_weights():
    torch.manual_seed(2)
    grouped = SwiftSPADFrontend(num_frames=8, channels=2, groups=3)
    single = SwiftSPADFrontend(num_frames=8, channels=2)
    single.load_state_dict(grouped.state_dict())
    x = binary_frames(2, 24, 16, 16)
    y = grouped(x)
    assert y.shape == (2, 3, 2, 16, 16)
    for g in range(3):
        assert torch.allclose(y[:, g], single(x[:, 8 * g:8 * (g + 1)]), atol=1e-6)


def test_wrong_number_of_frames_is_reported():
    with pytest.raises(ValueError, match="expects T"):
        SwiftSPADFrontend()(binary_frames(1, 23, 8, 8))


def test_even_kernel_is_rejected():
    with pytest.raises(ValueError):
        SwiftSPADFrontend(kernel_size=4)


def test_separable_kernel_is_a_rank_one_conv3d():
    torch.manual_seed(3)
    sep = SwiftSPADFrontend(num_frames=5, channels=3, kernel_size=3).double()
    dense = Conv3DFrontend(num_frames=5, channels=3, kernel_size=3).double()
    with torch.no_grad():  # W3d[c, 0, t] = h_c(t) * W_c
        dense.conv.weight.copy_(sep.temporal_weight[:, None, :, None, None] * sep.spatial_weight[:, :, None, :, :])
    x = binary_frames(2, 5, 12, 9, dtype=torch.float64)
    assert torch.allclose(sep(x), dense(x), atol=1e-12)


def test_mean_raw_and_conv3d_shapes():
    x = binary_frames(2, 24, 16, 12)
    assert MeanFrontend()(x).shape == (2, 1, 16, 12)
    assert torch.allclose(MeanFrontend()(x), x.mean(1, keepdim=True))
    grouped = MeanFrontend(num_frames=8, groups=3)(x)
    assert grouped.shape == (2, 3, 1, 16, 12)
    assert torch.allclose(grouped[:, :, 0], x.view(2, 3, 8, 16, 12).mean(2))
    assert MeanFrontend(channels=4)(x).shape == (2, 4, 16, 12)
    assert torch.equal(RawFrontend()(x), x)
    assert Conv3DFrontend(channels=4)(x).shape == (2, 4, 16, 12)
    assert Conv3DFrontend(channels=4, stride=2)(x).shape == (2, 4, 8, 6)


def test_operation_counts_reproduce_paper_table3_frontends():
    # Table 3 lists 0.21 (SwiftSPAD, Pathway A) and 2.52 (3D-Conv) GFLOPs; these equal the counts at
    # 256 x 256 for C * H * W = 64 * 256 * 256.
    assert SwiftSPADFrontend(channels=64).macs(256, 256) == 64 * (24 + 25) * 256 * 256 == 205_520_896
    assert Conv3DFrontend(channels=64).macs(256, 256) == 64 * 24 * 25 * 256 * 256 == 2_516_582_400
    # With the default 4 channels:
    assert SwiftSPADFrontend().macs(256, 256) == 4 * 49 * 256 * 256
    # The ratio M K^2 / (M + K^2) does not depend on C or the resolution.
    ratio = Conv3DFrontend().macs(64, 64) / SwiftSPADFrontend().macs(64, 64)
    assert ratio == pytest.approx(24 * 25 / 49)


def test_build_frontend_names_and_ignored_arguments():
    assert isinstance(build_frontend({"type": "kernel", "channels": 2}), SwiftSPADFrontend)
    with pytest.warns(UserWarning, match="ignores kernel_size"):
        f = build_frontend({"type": "mean", "num_frames": 24, "kernel_size": 5})
    assert isinstance(f, MeanFrontend)
    with pytest.raises(KeyError, match="Unknown frontend"):
        build_frontend({"type": "nope"})
