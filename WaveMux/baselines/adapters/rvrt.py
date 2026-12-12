"""Five-frame RVRT with differentiable deformable attention."""
import ast
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from wavemux.dwt import estimate_image_sigma


def source_files(variant):
    if variant != "rvrt":
        raise ValueError(f"unknown RVRT variant: {variant}")
    return ["models/network_rvrt.py", "models/op/deform_attn.py"]


def _sample_rows(query, source, offsets, base_y, base_x):
    """One query frame, one output stripe. Source channels are [K, V] together."""
    frames, groups, taps, _, rows, width = offsets.shape
    height = source.shape[-2]
    heads, dim = query.shape[:2]
    y = base_y + offsets[:, :, :, 0]
    x = base_x + offsets[:, :, :, 1]
    grid = torch.stack(((x + 0.5) * (2 / width) - 1, (y + 0.5) * (2 / height) - 1), -1)
    samples = F.grid_sample(source, grid.reshape(frames * groups, taps * rows, width, 2),
                            mode="bilinear", padding_mode="zeros", align_corners=False)
    # Normalize attention jointly over time and kernel locations.
    samples = samples.reshape(frames, 2, heads, dim, taps, rows * width)
    k, v = samples.permute(1, 2, 5, 3, 0, 4).flatten(-2).unbind(0)
    q = query.flatten(2).transpose(1, 2).unsqueeze(2) * dim ** -0.5
    weights = (q @ k).softmax(-1)
    out = weights @ v.transpose(-2, -1)
    return out.squeeze(2).transpose(1, 2).reshape(heads * dim, rows, width)


def _torch_attention(q, kv, offset, kh, kw, stride, padding, dilation, heads, groups, frames):
    """Differentiable counterpart of RVRT's deform_attn_cuda_forward."""
    count, _, channels, height, width = q.shape
    taps = kh * kw
    offsets = offset.reshape(count, frames, groups, taps, 2, height, width)
    q = q.reshape(count, heads, channels // heads, height, width)
    yy, xx = torch.meshgrid(torch.arange(kh, device=q.device),
                            torch.arange(kw, device=q.device), indexing="ij")
    y = torch.arange(height, device=q.device, dtype=q.dtype) * stride - padding
    x = torch.arange(width, device=q.device, dtype=q.dtype) * stride - padding
    base_y = (yy.reshape(taps, 1, 1) * dilation + y[:, None])
    base_x = (xx.reshape(taps, 1, 1) * dilation + x)
    # Bound peak column storage, and recompute stripes during backward.
    rows = max(1, (8 * 1024**2) // (frames * 2 * channels * taps * width))
    outputs = []
    for i in range(count):
        # Frame n in the upstream kernel reads kv[i // frames, (n+i) % frames].
        source = kv[i // frames].roll(-(i % frames), 0)
        source = source.reshape(frames * groups, -1, height, width)
        stripes = []
        for start in range(0, height, rows):
            span = slice(start, start + rows)
            args = (q[i, :, :, span], source, offsets[i, ..., span, :], base_y[:, span], base_x)
            if torch.is_grad_enabled():
                stripe = checkpoint(_sample_rows, *args, use_reentrant=False)
            else:
                stripe = _sample_rows(*args)
            stripes.append(stripe)
        outputs.append(torch.cat(stripes, dim=-2))
    return torch.stack(outputs).unsqueeze(1)


def _network(paths):
    # Skip the eager CUDA build and bind the differentiable PyTorch operator.
    net_path, op_path = paths
    op = {"__name__": "_rvrt_op", "__file__": str(op_path), "deform_attn_ext": None}
    tree = ast.parse(op_path.read_text(encoding="utf-8"), str(op_path))
    tree.body = [s for s in tree.body if not (
        isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "deform_attn_ext"
                                           for t in s.targets))]
    exec(compile(tree, str(op_path), "exec"), op)

    def attention(q, kv, offset, *args):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=q.device.type, enabled=False):
            result = _torch_attention(*(x.to(dtype).contiguous() for x in (q, kv, offset)), *args)
        return result.to(q.dtype)

    net = {"__name__": "_rvrt_network", "__file__": str(net_path),
           "deform_attn": attention, "DeformAttnPack": op["DeformAttnPack"]}
    tree = ast.parse(net_path.read_text(encoding="utf-8"), str(net_path))
    tree.body = [s for s in tree.body if not (
        isinstance(s, ast.ImportFrom) and s.level == 1 and s.module == "op.deform_attn")]
    exec(compile(tree, str(net_path), "exec"), net)
    return net["RVRT"]


def _spynet_forward(self, ref, supp):
    # Keep the coarsest flow pyramid level nonempty.
    h, w = ref.shape[-2:]
    hh, ww = [max(64, ((s + 31) // 32) * 32) for s in (h, w)]
    ref, supp = (F.interpolate(a, (hh, ww), mode="bilinear", align_corners=False)
                 for a in (ref, supp))
    return self.process(ref, supp, w, h, ww, hh)[0]


def _check_mirror(self, inputs):
    self.is_mirror_extended = False
    type(self).check_if_mirror_extended(self, inputs)


class _RVRT(nn.Module):
    uses_sigma = True

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.net.spynet.forward = MethodType(_spynet_forward, self.net.spynet)
        self.net.check_if_mirror_extended = MethodType(_check_mirror, self.net)

    def forward(self, clip, sigma=None):
        if clip.ndim != 5 or clip.shape[1:3] != (5, 3) or not clip.shape[0]:
            raise ValueError("RVRT expects (B, 5, 3, H, W) RGB clips")
        h, w = clip.shape[-2:]
        if min(h, w) < 64 or h % 64 or w % 64:
            raise ValueError("RVRT expects positive multiples of 64 for height and width")
        if sigma is None:
            sigma = estimate_image_sigma(clip[:, 2])
        if sigma.shape != (clip.shape[0], 1, 1, 1):
            raise ValueError("Expected one noise estimate per clip with shape (B, 1, 1, 1)")
        sigma = sigma.to(clip)
        inputs = torch.cat((clip, sigma[:, None].expand(-1, 5, 1, h, w)), 2)
        # Official whole-clip temporal padding mirrors the final frame.
        inputs = torch.cat((inputs, inputs[:, -1:]), dim=1)
        return self.net(inputs)[:, 2]


def build(variant, root) -> nn.Module:
    paths = [Path(root).resolve() / p for p in source_files(variant)]
    net = _network(paths)(
        upscale=1, clip_size=2, img_size=[2, 64, 64], window_size=[2, 8, 8],
        num_blocks=[1, 2, 1], depths=[2, 2, 2], embed_dims=[192, 192, 192],
        num_heads=[6, 6, 6], inputconv_groups=[1, 3, 4, 6, 8, 4],
        deformable_groups=12, attention_heads=12, attention_window=[3, 3],
        nonblind_denoising=True, cpu_cache_length=100, spynet_path=None)
    return _RVRT(net)
