"""RGB validation PSNR."""
import torch


def _images(x, y):
    if x.shape != y.shape or x.ndim != 4 or min(x.shape) < 1:
        raise ValueError("metrics require equal nonempty (B,C,H,W) tensors")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("metric input contains nonfinite values")
    return x.float().clamp(0, 1), y.float().clamp(0, 1)


def psnr(x, y, eps=1e-12):
    x, y = _images(x, y)
    if eps <= 0:
        raise ValueError("eps must be positive")
    mse = (x - y).square().mean(dim=(1, 2, 3))
    return (-10 * torch.log10(mse.clamp_min(eps))).mean().item()
