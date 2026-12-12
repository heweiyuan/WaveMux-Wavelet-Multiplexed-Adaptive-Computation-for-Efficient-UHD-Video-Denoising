"""Two-level orthonormal Haar analysis and synthesis."""
from functools import lru_cache

import torch
import torch.nn.functional as F

BANDS = ("LL", "LH", "HL", "HH")
DETAIL = {2: ("LH2", "HL2", "HH2"), 1: ("LH1", "HL1", "HH1")}


def haar_kernels(dtype=torch.float32, device="cpu"):
    """Return Haar filters in LL, LH, HL, HH order."""
    ll = torch.tensor([[1., 1.], [1., 1.]]) / 2
    lh = torch.tensor([[1., 1.], [-1., -1.]]) / 2      # vertical difference   -> horizontal edges
    hl = torch.tensor([[1., -1.], [1., -1.]]) / 2      # horizontal difference -> vertical edges
    hh = torch.tensor([[1., -1.], [-1., 1.]]) / 2
    return torch.stack([ll, lh, hl, hh]).to(device=device, dtype=dtype)


@lru_cache(maxsize=16)
def _grouped_kernels(channels, dtype, device):
    """Cache grouped filters outside inference mode so autograd can reuse them."""
    with torch.inference_mode(False):
        return haar_kernels(dtype).unsqueeze(1).repeat(channels, 1, 1, 1).to(device)


def dwt1(x):
    """Interleave four half-resolution bands per input channel."""
    if x.ndim != 4 or min(x.shape[-2:]) < 2 or any(n % 2 for n in x.shape[-2:]):
        raise ValueError("dwt1 expects (B,C,H,W) with positive even H,W >= 2")
    B, C, H, W = x.shape
    k = _grouped_kernels(C, x.dtype, x.device)
    return F.conv2d(x, k, stride=2, groups=C)


def idwt1(y):
    if y.ndim != 4 or y.shape[1] % 4:
        raise ValueError("idwt1 expects (B,4*C,H,W)")
    C = y.shape[1] // 4
    k = _grouped_kernels(C, y.dtype, y.device)
    return F.conv_transpose2d(y, k, stride=2, groups=C)


def _split(y):
    """Split interleaved channels into four bands."""
    return {n: y[:, i::4].contiguous() for i, n in enumerate(BANDS)}


def _merge(d):
    ref = d["LL"]
    out = ref.new_empty(ref.shape[0], 4 * ref.shape[1], *ref.shape[2:])
    for i, n in enumerate(BANDS):
        out[:, i::4] = d[n]
    return out


def dwt2(x):
    """Decompose an image whose height and width are divisible by four."""
    if x.ndim != 4 or min(x.shape[-2:]) < 4 or any(n % 4 for n in x.shape[-2:]):
        raise ValueError("dwt2 expects (B,C,H,W) with H,W divisible by 4")
    b1 = _split(dwt1(x))
    b2 = _split(dwt1(b1["LL"]))
    return {"LL2": b2["LL"], "LH2": b2["LH"], "HL2": b2["HL"], "HH2": b2["HH"],
            "LH1": b1["LH"], "HL1": b1["HL"], "HH1": b1["HH"]}


def idwt2(b):
    ll1 = idwt1(_merge({"LL": b["LL2"], "LH": b["LH2"], "HL": b["HL2"], "HH": b["HH2"]}))
    return idwt1(_merge({"LL": ll1, "LH": b["LH1"], "HL": b["HL1"], "HH": b["HH1"]}))


def dwt2_clip(x):
    """Transform each frame into LL2 and six detail bands."""
    B, T = x.shape[:2]
    b = dwt2(x.flatten(0, 1))
    return {k: v.view(B, T, *v.shape[1:]) for k, v in b.items()}


def _median_without_indices(rows):
    """Compute each sample's lower median without requesting CUDA indices."""
    return torch.stack([row.median() for row in rows.unbind(0)])


def estimate_sigma(hh1_center, subsample=1):
    """Estimate one noise scale per frame from the median absolute HH1 coefficient."""
    if subsample < 1:
        raise ValueError("MAD subsample must be positive")
    work = hh1_center.float() if hh1_center.dtype in (torch.float16, torch.bfloat16) else hh1_center
    z = work[..., ::subsample, ::subsample].flatten(1).abs()
    if z.shape[1] == 0:
        raise ValueError("MAD requires at least one coefficient")
    # CUDA rejects indexed median in deterministic mode.
    if z.is_cuda and torch.are_deterministic_algorithms_enabled():
        medians = _median_without_indices(z)
    else:
        medians = z.median(dim=1).values
    return (medians / 0.6745).view(-1, 1, 1, 1).clamp_min(1e-6)


def pad_right_bottom(x, pad_h, pad_w):
    """Reflect the right and bottom edges, replicating when an axis is too short."""
    if pad_h < 0 or pad_w < 0 or min(x.shape[-2:]) < 1:
        raise ValueError("invalid spatial padding")
    if not (pad_h or pad_w):
        return x
    shape = x.shape
    flat = x.reshape(-1, 1, *shape[-2:])
    if pad_w:
        mode = "reflect" if pad_w < shape[-1] else "replicate"
        flat = F.pad(flat, (0, pad_w, 0, 0), mode=mode)
    if pad_h:
        mode = "reflect" if pad_h < shape[-2] else "replicate"
        flat = F.pad(flat, (0, 0, 0, pad_h), mode=mode)
    return flat.reshape(*shape[:-2], shape[-2] + pad_h, shape[-1] + pad_w)


def estimate_image_sigma(image):
    """Estimate noise before tiling, replicating odd edges to complete Haar cells."""
    if image.ndim != 4 or min(image.shape[-2:]) < 1:
        raise ValueError("noise estimation expects a non-empty (B,C,H,W) image")
    h, w = image.shape[-2:]
    flat = F.pad(image, (0, w % 2, 0, h % 2), mode="replicate") if h % 2 or w % 2 else image
    # Keep the noise estimate in full precision to avoid variance underflow.
    with torch.autocast(device_type=image.device.type, enabled=False):
        work = flat.float() if flat.dtype in (torch.float16, torch.bfloat16) else flat
        return estimate_sigma(dwt1(work)[:, 3::4])
