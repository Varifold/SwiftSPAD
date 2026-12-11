"""SwiftSPAD: a learnable spatio-temporal frontend for binary SPAD frames, with pluggable backbones and datasets."""

__version__ = "0.1.0"

from .registry import (BACKBONES, DATASETS, FRONTENDS, import_object, register_backbone,  # noqa: E402
                       register_dataset, register_frontend)
from .frontends import (Conv3DFrontend, Frontend, MeanFrontend, RawFrontend, SwiftSPADFrontend,  # noqa: E402
                        build_frontend)
from .model import SPADRestorationModel, build_model  # noqa: E402
from .simulator import SPADSimulator  # noqa: E402
from . import backbones, data  # noqa: E402,F401  (registers the built-in backbones and datasets)
from .backbones import UNet  # noqa: E402
from .config import load_config  # noqa: E402
from .data import build_dataset  # noqa: E402

__all__ = [
    "BACKBONES", "DATASETS", "FRONTENDS", "Conv3DFrontend", "Frontend", "MeanFrontend", "RawFrontend",
    "SPADRestorationModel", "SPADSimulator", "SwiftSPADFrontend", "UNet", "build_dataset", "build_frontend",
    "build_model", "import_object", "load_config", "register_backbone", "register_dataset", "register_frontend",
]
