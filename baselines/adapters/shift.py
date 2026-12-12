"""Five-frame adapters for the official Shift-Net video denoising models."""

import runpy
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from wavemux.dwt import estimate_image_sigma


_SOURCES = {
    "shift_s": "basicsr/models/archs/gshift_denoise2.py",
    "shift_plus": "basicsr/models/archs/gshift_denoise1.py",
}


def source_files(variant):
    if variant not in _SOURCES:
        raise ValueError(f"Unknown Shift-Net variant: {variant!r}")
    return [_SOURCES[variant]]


def _block_forward(block, *args, **kwargs):
    """Recompute activations of the largest blocks during backpropagation."""
    forward = type(block).forward
    if block.training and torch.is_grad_enabled():
        return checkpoint(forward, block, *args, use_reentrant=False, **kwargs)
    return forward(block, *args, **kwargs)


class _ShiftNet(nn.Module):
    uses_sigma = True

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, clip, sigma=None):
        if clip.ndim != 5 or clip.shape[1:3] != (5, 3) or not clip.shape[0]:
            raise ValueError("Shift-Net expects (B, 5, 3, H, W) RGB clips")
        h, w = clip.shape[-2:]
        if h % 8 or w % 8:
            raise ValueError("Shift-Net needs spatial dimensions divisible by 8")

        # Upstream accepts one scalar noise level per sequence in [0, 1] units.
        if sigma is None:
            sigma = estimate_image_sigma(clip[:, 2])
        elif sigma.shape != (clip.shape[0], 1, 1, 1):
            raise ValueError("Shift-Net expects sigma of shape (B, 1, 1, 1)")
        noise_map = sigma.to(clip)[:, None].expand(-1, 5, 1, h, w)
        # GShiftNet only reads the first clip in a batch.
        return torch.cat([
            self.net(x, noise) for x, noise in zip(clip.split(1), noise_map.split(1))
        ], dim=0)


def build(variant, root) -> nn.Module:
    path = Path(root) / source_files(variant)[0]
    arch = runpy.run_path(str(path))
    net = arch["GShiftNet"](future_frames=2, past_frames=2)
    for block in net.modules():
        if isinstance(block, (arch["Encoder_shift_block"], arch["TFR_UNet"])):
            block.forward = MethodType(_block_forward, block)
    return _ShiftNet(net)
