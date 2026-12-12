"""Wavelet-aligned convolutions with noise-conditioned kernel banks."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MASKS = {
    "LH": [[[0, 0, 0], [0, 1, 0], [0, -1, 0]],           # d/dy
           [[0, 1, 0], [0, -2, 0], [0, 1, 0]]],          # d2/dy2
    "HL": [[[0, 0, 0], [0, 1, -1], [0, 0, 0]],           # d/dx
           [[0, 0, 0], [1, -2, 1], [0, 0, 0]]],          # d2/dx2
    "HH": [[[.5, 0, -.5], [0, 0, 0], [-.5, 0, .5]],      # d2/dxdy
           [[0, 1, 0], [1, -4, 1], [0, 1, 0]]],          # Laplacian
}
SUBBANDS = ("LH", "HL", "HH")


def _reflect_one_by_slicing(x):
    """Reflect one pixel on all sides using deterministic CUDA gradients."""
    # Reflect the extended rows to mirror both axes at corners.
    rows = torch.cat((x[..., 1:2], x, x[..., -2:-1]), dim=-1)
    return torch.cat((rows[..., 1:2, :], rows, rows[..., -2:-1, :]), dim=-2)


def conv3x3_reflect(x, w, b=None):
    """Convolve each patch independently with one pixel of edge padding."""
    mode = "reflect" if min(x.shape[-2:]) > 1 else "replicate"
    if (x.is_cuda and mode == "reflect" and x.requires_grad and torch.is_grad_enabled()
            and torch.are_deterministic_algorithms_enabled()):
        padded = _reflect_one_by_slicing(x)
    else:
        padded = F.pad(x, (1, 1, 1, 1), mode=mode)
    return F.conv2d(padded, w, b)


def validate_sigma(sigma):
    """Validate noise scales with one scalar read."""
    if not bool((torch.isfinite(sigma) & (sigma > 0)).all()):
        raise ValueError("sigma must be finite and positive")


def sigma_alpha(sigma, K, lo, hi):
    """Interpolate in log noise and clamp to the outermost bins."""
    validate_sigma(sigma)
    return interpolation_weights(sigma, K, lo, hi)


def interpolation_weights(sigma, K, lo, hi):
    """Compute bin weights for validated noise scales."""
    if not isinstance(K, int) or K < 2 or not 0 < lo < hi:
        raise ValueError("kernel bank needs integer K>=2 and 0 < sigma_lo < sigma_hi")
    s = sigma.reshape(-1).clamp_min(1e-8)
    u = (torch.log(s) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (K - 1)
    u = u.clamp(0, K - 1)
    j = u.floor().clamp(max=K - 2).long().unsqueeze(1)
    w = u.unsqueeze(1) - j
    a = torch.zeros(s.shape[0], K, device=s.device, dtype=s.dtype)
    a.scatter_(1, j, 1 - w)
    a.scatter_add_(1, j + 1, w)
    return a


class WARC(nn.Module):
    """Apply a subband-specific kernel to each sample's patch group."""

    def __init__(self, C, n_bins=3):
        super().__init__()
        self.C, self.subbands, self.K = C, SUBBANDS, n_bins
        S, K = len(self.subbands), n_bins
        masks = torch.tensor([MASKS[k] for k in self.subbands], dtype=torch.float32)
        self.M = masks.shape[1]
        std = math.sqrt(2.0 / (9 * C)) * 0.25
        self.w3 = nn.Parameter(torch.randn(K, S, C, C, 3, 3) * std)
        self.w1 = nn.Parameter(torch.zeros(K, S, C, C))
        self.bias = nn.Parameter(torch.zeros(K, S, C))
        self.A = nn.Parameter(torch.randn(K, S, self.M, C, C) * (C ** -0.5))
        self.g = nn.Parameter(torch.randn(K, S, self.M, C) * 0.05)      # Keep gradients flowing to A.
        self.register_buffer("masks", masks)     # (S,M,3,3)
        self.act = nn.PReLU(C)
        self.deployed = False

    def _bank(self, si):
        """Build kernels and biases for all noise bins of one subband."""
        C = self.C
        W = self.w3[:, si] + F.pad(self.w1[:, si][..., None, None], [1, 1, 1, 1])
        eye = torch.zeros(C, C, 3, 3, device=W.device, dtype=W.dtype)
        eye[range(C), range(C), 1, 1] = 1.0
        W = W + eye
        for m in range(self.M):
            # PyTorch applies cross-correlation, so the masks keep their orientation.
            W = W + torch.einsum("kc,uv,kci->kciuv", self.g[:, si, m],
                                 self.masks[si, m].to(W.dtype), self.A[:, si, m])
        return W, self.bias[:, si]

    def eq_kernel(self, si, alpha):
        if self.deployed:
            Wb = getattr(self, f"Wb_{self.subbands[si]}")
            bb = getattr(self, f"bb_{self.subbands[si]}")
        else:
            Wb, bb = self._bank(si)
        a = alpha.to(Wb.dtype)
        return (a.view(-1, 1, 1, 1, 1) * Wb).sum(0), (a.view(-1, 1) * bb).sum(0)

    @torch.no_grad()
    def fold(self):
        """Fold the linear branches into per-subband kernel banks."""
        if self.deployed:
            return self
        for si, k in enumerate(self.subbands):
            W, b = self._bank(si)
            self.register_buffer(f"Wb_{k}", W.contiguous())
            self.register_buffer(f"bb_{k}", b.contiguous())
        for name in ("w3", "w1", "bias", "A", "g", "masks"):
            delattr(self, name)
        self.deployed = True
        return self

    def forward(self, x, k, alpha, groups=None):
        si = self.subbands.index(k)
        if alpha.dim() == 1:
            alpha = alpha.unsqueeze(0)
        if alpha.ndim != 2 or alpha.shape[1] != self.K:
            raise ValueError("alpha must have shape (number_of_examples, number_of_bins)")
        if alpha.shape[0] == 1:
            W, b = self.eq_kernel(si, alpha[0])
            return self.act(conv3x3_reflect(x, W, b))
        if groups is None:
            if alpha.shape[0] != x.shape[0]:
                raise ValueError("groups are required for multiple examples containing multiple patches")
            groups = [1] * x.shape[0]
        if len(groups) != alpha.shape[0] or sum(groups) != x.shape[0] or any(n < 0 for n in groups):
            raise ValueError("groups do not match the input patches and alpha rows")
        if x.shape[0] == 0:
            return x
        out, off = [], 0
        for gi, n in enumerate(groups):
            if n == 0:
                continue
            W, b = self.eq_kernel(si, alpha[gi])
            out.append(self.act(conv3x3_reflect(x[off:off + n], W, b)))
            off += n
        return torch.cat(out, 0)


class PartialWARC(nn.Module):
    """Apply WARC to a channel subset and fuse all channels with a pointwise convolution."""

    def __init__(self, C, rho=0.5, n_bins=3):
        super().__init__()
        if not 0 < rho <= 1 or C < 1:
            raise ValueError("partial WARC requires C>=1 and 0<rho<=1")
        self.p = min(C, max(4, int(round(rho * C))))
        self.warc = WARC(self.p, n_bins=n_bins)
        self.fuse = nn.Conv2d(C, C, 1)

    def forward(self, x, k, alpha, groups=None):
        return self.fuse(torch.cat([self.warc(x[:, :self.p], k, alpha, groups), x[:, self.p:]], 1))


class RepBlock(nn.Module):
    """Fold the spatial, pointwise and identity branches into a single convolution."""

    def __init__(self, C):
        super().__init__()
        self.C = C
        self.w3 = nn.Parameter(torch.empty(C, C, 3, 3)); nn.init.kaiming_normal_(self.w3, nonlinearity="relu")
        self.w1 = nn.Parameter(torch.empty(C, C, 1, 1)); nn.init.kaiming_normal_(self.w1, nonlinearity="relu")
        self.bn3, self.bn1, self.bni = nn.BatchNorm2d(C), nn.BatchNorm2d(C), nn.BatchNorm2d(C)
        self.act = nn.PReLU(C)
        self.deployed = False

    def forward(self, x):
        if self.deployed:
            return self.act(conv3x3_reflect(x, self._W, self._b))
        return self.act(self.bn3(conv3x3_reflect(x, self.w3)) + self.bn1(F.conv2d(x, self.w1)) + self.bni(x))

    @staticmethod
    def _bn_fold(w, b, bn):
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return w * s.view(-1, 1, 1, 1), (b - bn.running_mean) * s + bn.bias

    @torch.no_grad()
    def fold(self):
        if self.deployed:
            return self
        assert not self.training, "call .eval() before fold()"
        C, dt, dev = self.C, self.w3.dtype, self.w3.device
        z = torch.zeros(C, dtype=dt, device=dev)
        W, b = self._bn_fold(self.w3, z, self.bn3)
        W1, b1 = self._bn_fold(self.w1, z, self.bn1)
        W, b = W + F.pad(W1, [1, 1, 1, 1]), b + b1
        eye = torch.zeros(C, C, 3, 3, dtype=dt, device=dev); eye[range(C), range(C), 1, 1] = 1
        Wi, bi = self._bn_fold(eye, z, self.bni)
        self.register_buffer("_W", (W + Wi).contiguous())
        self.register_buffer("_b", (b + bi).contiguous())
        for name in ("w3", "w1", "bn3", "bn1", "bni"):
            delattr(self, name)
        self.deployed = True
        return self
