"""Five-frame blind ASwin."""
from pathlib import Path
import runpy

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def source_files(variant):
    if variant != "aswin":
        raise ValueError(f"unknown ASwin variant: {variant}")
    return ["network.py"]


class _Stage(nn.Sequential):
    """Checkpoint each attention block during training, retaining upstream state keys."""

    def forward(self, x):
        for layer in self:
            if self.training and torch.is_grad_enabled() and hasattr(layer, "trans_block"):
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x


class _CenterFrame(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        for name in ("m_down1", "m_down2", "m_down3", "m_body", "m_up3", "m_up2", "m_up1"):
            setattr(net, name, _Stage(*getattr(net, name).children()))

    def forward(self, clip):
        if clip.ndim != 5 or clip.shape[1:3] != (5, 3) or clip.shape[0] == 0:
            raise ValueError("ASwin expects (B, 5, 3, H, W) RGB input")
        h, w = clip.shape[-2:]
        # Upstream uses 3- and 6-frame windows and a 16x16 window at 1/8 scale.
        x = torch.cat((clip, clip[:, -1:]), dim=1).transpose(1, 2).contiguous()
        if h < 128 or w < 128:
            x = F.pad(x, (0, max(128 - w, 0), 0, max(128 - h, 0), 0, 0), mode="replicate")
        # Isolate clips before the model flattens batch and window axes.
        centers = [self.net(item)[:, :, 2, :h, :w] for item in x.split(1, dim=0)]
        return torch.cat(centers, dim=0)


def build(variant, root):
    path = Path(root) / source_files(variant)[0]
    net = runpy.run_path(str(path))["Net"](num_frames=6, in_nc=3, dim=64)
    return _CenterFrame(net)
