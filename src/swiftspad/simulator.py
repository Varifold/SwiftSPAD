"""Frame-based simulation of binary SPAD frames from clean intensity images."""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


class SPADSimulator:
    r"""Photon-detection model of a binary SPAD sensor.

    For a pixel with linear intensity I in [0, 1] and an exposure time T per binary frame:

        photons  ~ Poisson(I * rmax * T)     shot noise
        detected ~ Binomial(photons, q)      photon detection efficiency
        dark     ~ Poisson(dcr * T)          dark counts
        pixel    = 1 if detected + dark > 0 else 0

    Thinning a Poisson variable gives another Poisson variable, so the binary pixel is a Bernoulli variable
    with P(1) = 1 - exp(-(q * rmax * T * I + dcr * T)). :meth:`sample` draws frames directly from that
    probability; :meth:`sample_reference` follows the three steps above and gives the same distribution.

    The defaults are the values of the original simulator (q = 0.5, 300 Hz dark count rate,
    rmax = 18580.85 photons/s, T = 0.000202027 s).
    """

    def __init__(self, q: float = 0.5, dcr: float = 300.0, rmax: float = 18580.85, exposure: float = 0.000202027):
        self.q = float(q)
        self.dcr = float(dcr)
        self.rmax = float(rmax)
        self.exposure = float(exposure)

    def __repr__(self) -> str:
        return f"SPADSimulator(q={self.q}, dcr={self.dcr}, rmax={self.rmax}, exposure={self.exposure})"

    @property
    def signal_scale(self) -> float:
        """Mean number of detected photons per frame at intensity 1."""
        return self.q * self.rmax * self.exposure

    @property
    def dark_rate(self) -> float:
        """Mean number of dark counts per frame."""
        return self.dcr * self.exposure

    def detection_probability(self, intensity: ArrayLike) -> ArrayLike:
        """Probability that a pixel reads 1, for linear intensity in [0, 1]."""
        if isinstance(intensity, torch.Tensor):
            lam = intensity.clamp(min=0) * self.signal_scale + self.dark_rate
            return -torch.expm1(-lam)
        lam = np.clip(np.asarray(intensity, dtype=np.float64), 0, None) * self.signal_scale + self.dark_rate
        return -np.expm1(-lam)

    def sample(self, intensity: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Binary frames (uint8, same shape as ``intensity``) for linear intensity in [0, 1]."""
        rng = rng if rng is not None else np.random.default_rng()
        p = self.detection_probability(intensity)
        return (rng.random(p.shape) < p).astype(np.uint8)

    def sample_torch(self, intensity: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Binary frames as a float tensor; works on any device, e.g. to simulate on the GPU inside a model."""
        p = self.detection_probability(intensity)
        noise = torch.rand(p.shape, generator=generator, device=p.device, dtype=p.dtype)
        return (noise < p).to(p.dtype)

    def sample_reference(self, intensity: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Same distribution as :meth:`sample`, drawn step by step like the original simulator."""
        rng = rng if rng is not None else np.random.default_rng()
        intensity = np.clip(np.asarray(intensity, dtype=np.float64), 0, None)
        photons = rng.poisson(intensity * self.rmax * self.exposure)
        detected = rng.binomial(photons, self.q)
        dark = rng.poisson(self.dark_rate, size=intensity.shape)
        return ((detected + dark) > 0).astype(np.uint8)

    @classmethod
    def from_config(cls, cfg: Optional[dict] = None) -> "SPADSimulator":
        cfg = dict(cfg or {})
        return cls(**{k: cfg[k] for k in ("q", "dcr", "rmax", "exposure") if k in cfg})
