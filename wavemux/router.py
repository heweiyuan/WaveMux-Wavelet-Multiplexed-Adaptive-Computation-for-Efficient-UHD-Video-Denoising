"""Patch statistics, routing logits and price-adjusted gates."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PATHS = ("Skip", "Light", "Full")


def patch_mean(x, p):
    """Average each nonoverlapping patch."""
    return F.avg_pool2d(x, p)


def routing_features(D_c, D_prev, sigma, p):
    """Normalize patch energy and temporal variation by the estimated noise scale."""
    if D_c.dtype in (torch.float16, torch.bfloat16):
        D_c, D_prev = D_c.float(), D_prev.float()
    sigma = sigma.to(device=D_c.device, dtype=D_c.dtype)
    E = patch_mean(D_c.pow(2).sum(1, keepdim=True), p)
    M = patch_mean((D_c - D_prev).abs().mean(1, keepdim=True), p)
    return torch.cat([torch.log1p(E / sigma.pow(2)), M / sigma], dim=1)


class Router(nn.Module):
    """Predict three path logits per subband on the patch grid."""

    def __init__(self, Cr=16, Ch=192):
        super().__init__()
        self.n_sub, self.n_path = 3, len(PATHS)
        cin = 2 * self.n_sub + Cr
        self.net = nn.Sequential(
            nn.Conv2d(cin, Ch, 3, padding=1, padding_mode="replicate"), nn.BatchNorm2d(Ch), nn.ReLU(True),
            nn.Conv2d(Ch, Ch, 3, padding=1, padding_mode="replicate"), nn.BatchNorm2d(Ch), nn.ReLU(True),
            nn.Conv2d(Ch, self.n_sub * self.n_path, 1))
        nn.init.zeros_(self.net[-1].bias)
        self.deployed = False

    def forward(self, z_all, ctx):
        """Combine patch statistics and context into (B, subband, path, rows, columns) logits."""
        # Small noise estimates can push normalized motion beyond the FP16 range.
        with torch.autocast(device_type=z_all.device.type, enabled=False):
            dtype = self.net[0].weight.dtype
            if dtype in (torch.float16, torch.bfloat16):
                if self.training:
                    raise ValueError("train the router with FP32 weights and autocast, not model.half()")
                state = {name: value.float() if value.is_floating_point() else value
                         for name, value in self.net.state_dict(keep_vars=True).items()}
                o = torch.func.functional_call(self.net, state, (torch.cat([z_all.float(), ctx.float()], 1),))
            else:
                o = self.net(torch.cat([z_all.to(dtype), ctx.to(dtype)], 1))
        B, _, gh, gw = o.shape
        return o.view(B, self.n_sub, self.n_path, gh, gw)

    @torch.no_grad()
    def fold(self):
        """Fuse both convolution and batch normalization pairs."""
        if self.training:
            raise ValueError("call eval() before folding a router")
        if not self.deployed:
            for ci, bi in ((0, 1), (3, 4)):
                self.net[ci] = torch.nn.utils.fusion.fuse_conv_bn_eval(self.net[ci], self.net[bi])
                self.net[bi] = nn.Identity()
            self.deployed = True
        return self


def batch_price(lam, batch_size, reference):
    """Expand a scalar or per-example prices to a vector of length B."""
    p = torch.as_tensor(lam, device=reference.device, dtype=reference.dtype)
    if p.numel() == 1:
        return p.reshape(1).expand(batch_size)
    if p.numel() != batch_size:
        raise ValueError(f"lambda must be scalar or have {batch_size} values")
    return p.reshape(batch_size)


def gate(logits, lam, costs, tau=1.0, hard=True, stochastic=False):
    """Adjust logits by path cost and return soft or straight-through gates."""
    if logits.ndim != 5 or logits.shape[2] != len(PATHS) or costs.shape != (len(PATHS),):
        raise ValueError("logits must be (B,subband,path,gh,gw) with one cost per path")
    if tau <= 0:
        raise ValueError("gate temperature must be positive")
    # Keep pricing, sampling and softmax in float32 under AMP.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    if isinstance(lam, (int, float)):
        if not math.isfinite(lam):
            raise ValueError("lambda must be finite")
        price = float(lam)
    else:
        price = batch_price(lam, logits.shape[0], logits).view(-1, 1, 1, 1, 1)
    c = costs.to(device=logits.device, dtype=logits.dtype).view(1, 1, -1, 1, 1)
    s = logits - price * c
    if stochastic:
        eps = torch.finfo(s.dtype).eps
        u = torch.rand_like(s).clamp_(eps, 1 - eps)
        s = s - torch.log(-torch.log(u))
    if hard and not torch.is_grad_enabled():
        return torch.zeros_like(s).scatter_(2, s.argmax(2, keepdim=True), 1.)
    y = F.softmax(s / tau, dim=2)
    if not hard:
        return y
    # Take argmax before softmax to avoid rounding ties.
    idx = s.argmax(2, keepdim=True)
    yh = torch.zeros_like(y).scatter_(2, idx, 1.0)
    return yh + (y - y.detach())            # Preserve exact one-hot values in float32.


def mean_routing_cost(gates, costs, reduction="mean"):
    """Average path costs across patches and subbands while retaining gate gradients."""
    if not gates:
        raise ValueError("gates must contain at least one routing tensor")

    per_level = []
    for g in gates.values():
        if g.ndim != 5:
            raise ValueError(f"expected a 5D gate tensor, got shape {tuple(g.shape)}")
        if g.shape[2] != len(PATHS) or costs.shape != (len(PATHS),):
            raise ValueError(
                f"gate has {g.shape[2]} paths but costs contains {costs.numel()} entries"
            )
        c = costs.to(device=g.device, dtype=g.dtype).view(1, 1, -1, 1, 1)
        per_level.append((g * c).sum(dim=2).flatten(1))

    per_sample = torch.cat(per_level, dim=1).mean(dim=1)
    if reduction == "none":
        return per_sample
    if reduction != "mean":
        raise ValueError("reduction must be 'mean' or 'none'")
    return per_sample.mean()
