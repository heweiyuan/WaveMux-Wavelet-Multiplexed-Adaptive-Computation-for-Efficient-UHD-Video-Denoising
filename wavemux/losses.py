"""Image, wavelet and routing losses."""
import torch
from .dwt import dwt2, pad_right_bottom
from .router import batch_price

WAVE_W = {"LL2": 2.0, "LH2": 1.0, "HL2": 1.0, "HH2": 1.0, "LH1": 1.0, "HL1": 1.0, "HH1": 1.0}


def _at_least_float(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def charbonnier(x, y, eps=1e-3):
    return torch.sqrt((_at_least_float(x) - _at_least_float(y)) ** 2 + eps ** 2).mean()


def wavelet_l1(bands_hat, target_img):
    """Average per-band L1 losses with double weight on LL2."""
    if bands_hat.keys() != WAVE_W.keys():
        raise ValueError("expected all seven restored bands of the two-level Haar transform")
    h, w = bands_hat["LH1"].shape[-2:]
    ph, pw = 2 * h - target_img.shape[-2], 2 * w - target_img.shape[-1]
    with torch.autocast(device_type=target_img.device.type, enabled=False):
        padded = pad_right_bottom(_at_least_float(target_img), ph, pw)
        gt = dwt2(padded)
        if any(bands_hat[k].shape != gt[k].shape for k in WAVE_W):
            raise ValueError("restored wavelet shapes must match the padded target")
        return sum(w * (_at_least_float(bands_hat[k]) - gt[k]).abs().mean()
                   for k, w in WAVE_W.items()) / sum(WAVE_W.values())


def load_balance(gates):
    """Measure path imbalance per level, from zero for uniform use to two for a single path."""
    tot = 0.0
    for g in gates.values():
        p = _at_least_float(g).mean(dim=(0, 1, 3, 4))
        tot = tot + (g.shape[2] * (p ** 2).sum() - 1.0)
    return tot / len(gates)


def total_loss(out, target, lam, lam_w=0.10, balance_w=0.0, eps=1e-3):
    """Apply each sample's compute price before averaging the batch loss."""
    l_char = charbonnier(out["out"], target, eps=eps)
    l_wave = wavelet_l1(out["bands"], target)
    if "cbar_per_sample" in out:
        per_sample = out["cbar_per_sample"]
    elif torch.as_tensor(lam).numel() == 1:
        per_sample = out["cbar"].reshape(1)
    else:
        raise ValueError("per-example prices require out['cbar_per_sample']")
    prices = batch_price(lam, per_sample.shape[0], per_sample)
    l_cost = (prices * per_sample).mean()
    loss = l_char + lam_w * l_wave + l_cost
    logs = dict(char=float(l_char.detach()), wave=float(l_wave.detach()),
                cbar=float(out["cbar"].detach()), priced_cost=float(l_cost.detach()))
    if balance_w > 0:
        l_bal = load_balance(out["gates"])
        loss = loss + balance_w * l_bal
        logs["bal"] = float(l_bal.detach())
    return loss, logs
