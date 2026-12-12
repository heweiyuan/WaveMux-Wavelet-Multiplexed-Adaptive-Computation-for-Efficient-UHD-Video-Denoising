"""RViDeformer-L with RGB input and output."""
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def source_files(variant):
    if variant != "rvideformer_l":
        raise ValueError(f"unknown RViDeformer variant: {variant}")
    return ["models/RViDeformer_arch.py"]


def _neighbors(x, window, scale):
    """Gather the same overlapping neighborhoods as the upstream nested slice loop."""
    h, w = x.shape[-2:]
    wh, ww = window[1:]
    # A single window along one axis must retain its full extent.
    small_h, small_w = max(wh, h // scale), max(ww, w // scale)
    small = F.interpolate(x, (small_h, small_w), mode="bilinear", align_corners=False)

    def indices(length, width, limit):
        windows = torch.arange(length // width, device=x.device)
        centers = ((2 * windows + 1) * width) // (2 * scale)
        starts = (centers - width // 2).clamp(0, limit - width)
        return (starts[:, None] + torch.arange(width, device=x.device)).flatten()

    return small.index_select(2, indices(h, wh, small_h)).index_select(3, indices(w, ww, small_w))


def _window_chunks(forward):
    """Bound the number of simultaneous attention matrices, preserving window order."""
    def apply(layer, x, x_resize, mask=None):
        def attend(q, context, labels):
            dense = None
            if labels is not None:
                different = labels[:, None, :] != labels[:, :, None]
                dense = different.float().mul_(-100.0)
            return forward(layer, q, context, mask=dense)

        results = []
        # Keep chunks within one clip when reusing window masks.
        stride = mask.shape[0] if mask is not None else len(x)
        chunk = 128
        for start in range(0, len(x), stride):
            for offset in range(0, stride, chunk):
                end = min(stride, offset + chunk)
                sl = slice(start + offset, start + end)
                labels = None if mask is None else mask[offset:end]
                results.append(_checkpoint(attend, x[sl], x_resize[sl], labels))
        return results[0] if len(results) == 1 else torch.cat(results, dim=0)
    return apply


def _checkpoint(fn, *args):
    if not torch.is_grad_enabled():
        return fn(*args)
    return checkpoint(fn, *args, use_reentrant=False)


def _checkpoint_stage(forward):
    def apply(stage, x):
        return _checkpoint(forward, stage, x)
    return apply


def _load_architecture(path):
    """Load the verified upstream source in a private namespace, leaving the file intact."""
    source = path.read_text(encoding="utf8")

    # Gather neighborhoods in one pass and expand masks only for active windows.
    start = source.index("            nb3w_x = torch.zeros_like(shifted_x_resize).cuda()")
    end = source.index("            nb3w_x = nb3w_x.permute", start)
    source = source[:start] + "            nb3w_x = _neighbors(shifted_x_resize, window_size, scale)\n" + source[end:]
    start = source.index("    attn_mask = mask_windows.unsqueeze(1)")
    end = source.index("    return attn_mask", start) + len("    return attn_mask")
    source = source[:start] + "    return mask_windows.to(torch.uint8)" + source[end:]
    source = source.replace("torch.meshgrid(coords_d, coords_h, coords_w)",
                            "torch.meshgrid(coords_d, coords_h, coords_w, indexing='ij')")
    arch = ModuleType("_rvideformer")
    arch.__file__ = str(path)
    arch._neighbors = _neighbors
    exec(compile(source, str(path), "exec"), arch.__dict__)
    arch.checkpoint = SimpleNamespace(checkpoint=_checkpoint)
    arch.WindowAttention.forward = _window_chunks(arch.WindowAttention.forward)
    arch.Stage.forward = _checkpoint_stage(arch.Stage.forward)
    arch.RTMSA.forward = _checkpoint_stage(arch.RTMSA.forward)
    return arch


class _CenterFrame(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, clip):
        if clip.ndim != 5 or clip.shape[1:3] != (5, 3) or clip.shape[0] == 0:
            raise ValueError("RViDeformer-L expects (B, 5, 3, H, W) RGB input")
        if any(size < 64 or size % 64 for size in clip.shape[-2:]):
            raise ValueError("RViDeformer-L requires spatial multiples of 64")
        return self.net(clip)[:, 2].contiguous()


def build(variant, root):
    arch = _load_architecture(Path(root) / source_files(variant)[0])
    net = arch.RViDeformer(
        upscale=1, in_chans=3, out_chans=3, img_size=[8, 64, 64], window_size=[6, 8, 8],
        depths=[4] * 7 + [2] * 4, indep_reconsts=[11, 12], embed_dims=[84] * 7 + [108] * 4,
        num_heads=[6] * 11, spynet_path=None, pa_frames=2, deformable_groups=12,
        use_checkpoint_attn=True, use_checkpoint_ffn=True,
    )
    return _CenterFrame(net)
