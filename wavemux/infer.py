"""Aligned tiled inference with cosine blending."""
import math
import torch

from .dwt import estimate_image_sigma, pad_right_bottom


def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, stride))
    if values[-1] + tile < length:
        values.append(length - tile)
    return values


def _axis_window(length, overlap, before, after, device, dtype):
    """Taper overlapping edges while preserving unit weight at image borders."""
    weight = torch.ones(length, device=device, dtype=dtype)
    width = min(overlap, length)
    if width:
        phase = torch.arange(1, width + 1, device=device, dtype=dtype) / (width + 1)
        ramp = 0.5 * (1 - torch.cos(math.pi * phase))
        if before:
            weight[:width] *= ramp
        if after:
            weight[-width:] *= ramp.flip(0)
    return weight


def _read_tile(clip, y, x, height, width):
    """Read a boundary tile with enough source pixels for reflection padding."""
    h, w = clip.shape[-2:]
    dh, dw = max(0, y + height - h), max(0, x + width - w)
    if not (dh or dw):
        return clip[..., y:y + height, x:x + width]
    y0 = max(0, min(y, h - dh - 1))
    x0 = max(0, min(x, w - dw - 1))
    source = clip[..., y0:y + height, x0:x + width]
    padded = pad_right_bottom(source, dh, dw)
    return padded[..., y - y0:, x - x0:]


@torch.no_grad()
def tiled_forward(model, clip, lam=0.0, tile=512, overlap=64, *, logits_only=False):
    """Blend overlapping tiles or return their router logits for validation."""
    if clip.ndim != 5 or clip.shape[0] != 1 or clip.shape[2] != 3 or min(clip.shape[-2:]) < 1:
        raise ValueError("tiled_forward expects one nonempty clip shaped (1,T,3,H,W)")
    if not clip.is_floating_point():
        raise ValueError("clip must be floating point")
    if model.training:
        raise ValueError("tiled inference requires model.eval()")
    alignment = int(getattr(model, "alignment", 64))
    if not isinstance(tile, int) or tile < alignment or tile % alignment:
        raise ValueError(f"tile must be a positive multiple of routing alignment {alignment}")
    if not isinstance(overlap, int) or overlap < 0 or overlap >= tile or overlap % alignment:
        raise ValueError(f"overlap must be in [0,tile) and a multiple of routing alignment {alignment}")
    if not math.isfinite(float(lam)):
        raise ValueError("lambda must be finite")
    B, T, C, H, W = clip.shape
    need_sigma = getattr(model, "uses_sigma", True)
    sigma = estimate_image_sigma(clip[:, T // 2]) if need_sigma else None
    Hp, Wp = H + (-H) % alignment, W + (-W) % alignment
    frame = model.prepare_frame(sigma) if hasattr(model, "prepare_frame") else None
    stride = tile - overlap
    ys, xs = _starts(Hp, tile, stride), _starts(Wp, tile, stride)
    accumulation_dtype = torch.float32 if clip.dtype in (torch.float16, torch.bfloat16) else clip.dtype
    if not logits_only:
        out = torch.zeros(B, C, Hp, Wp, device=clip.device, dtype=accumulation_dtype)
        acc = torch.zeros(B, 1, Hp, Wp, device=clip.device, dtype=accumulation_dtype)
    logits = []
    windows = {}
    for y in ys:
        for x in xs:
            h, w = min(tile, Hp - y), min(tile, Wp - x)
            part = _read_tile(clip, y, x, h, w)
            kwargs = {"lam": lam, "sparse": True, "sigma": sigma}
            if frame is not None:
                kwargs["frame"] = frame
            if logits_only:
                kwargs["logits_only"] = True
            prediction = model(part, **kwargs)
            del part
            if logits_only:
                logits.extend(x.movedim(2, -1).reshape(-1, 3) for x in prediction["logits"].values())
                del prediction
                continue
            key = (h, w, y > 0, y + h < Hp, x > 0, x + w < Wp)
            if key not in windows:
                wy = _axis_window(h, overlap, key[2], key[3], clip.device, accumulation_dtype)
                wx = _axis_window(w, overlap, key[4], key[5], clip.device, accumulation_dtype)
                windows[key] = (wy[:, None] * wx[None, :])[None, None]
            weight = windows[key]
            out[..., y:y + h, x:x + w] += prediction["out"].to(accumulation_dtype) * weight
            acc[..., y:y + h, x:x + w] += weight
            del prediction
    if logits_only:
        return torch.cat(logits).float().cpu()
    if bool((acc <= 0).any()):
        raise RuntimeError("uncovered pixels in tiled inference")
    return out.div_(acc).clamp_(0, 1)[..., :H, :W].to(clip.dtype)
