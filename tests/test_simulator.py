import math

import numpy as np
import pytest
import torch

from swiftspad import SPADSimulator


def test_defaults_are_the_original_values():
    sim = SPADSimulator()
    assert (sim.q, sim.dcr, sim.rmax, sim.exposure) == (0.5, 300.0, 18580.85, 0.000202027)
    assert sim.detection_probability(0.0) == pytest.approx(1 - math.exp(-300.0 * 0.000202027))


@pytest.mark.parametrize("intensity", [0.0, 0.05, 0.3, 1.0])
def test_closed_form_and_step_by_step_sampling_agree(intensity):
    sim = SPADSimulator()
    rng = np.random.default_rng(0)
    n = 200_000
    p = float(sim.detection_probability(intensity))
    tolerance = 5 * math.sqrt(p * (1 - p) / n) + 1e-4
    fast = sim.sample(np.full(n, intensity), rng)
    reference = sim.sample_reference(np.full(n, intensity), rng)
    assert fast.dtype == np.uint8 and set(np.unique(fast)) <= {0, 1}
    assert abs(fast.mean() - p) < tolerance
    assert abs(reference.mean() - p) < tolerance


def test_torch_sampler_uses_the_same_probability():
    sim = SPADSimulator(q=0.8, dcr=100.0)
    intensity = torch.linspace(0, 1, 11, dtype=torch.float64)
    assert np.allclose(sim.detection_probability(intensity).numpy(), sim.detection_probability(intensity.numpy()))
    frames = sim.sample_torch(intensity.expand(20000, 11), generator=torch.Generator().manual_seed(0))
    assert torch.allclose(frames.mean(0), sim.detection_probability(intensity), atol=0.02)
