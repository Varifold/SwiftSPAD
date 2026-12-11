"""Built-in backbones. Only the U-Net baseline ships with the library; other models plug in through the config."""
from .unet import DoubleConvRes, UNet

__all__ = ["DoubleConvRes", "UNet"]
