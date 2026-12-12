"""Temporal estimation, learned detail paths and image refinement."""
import torch
import torch.nn as nn
from .warc import WARC, PartialWARC, conv3x3_reflect


def skip_path(D, sigma, alpha=0.1):
    """Average temporal coefficients with noise-scaled RGB similarity weights."""
    c = D.shape[1] // 2
    work = D.float() if D.dtype in (torch.float16, torch.bfloat16) else D
    d = (work - work[:, c:c + 1]).pow(2).sum(2, keepdim=True)             # (B,T,1,h,w)
    scale = sigma.to(work).unsqueeze(1).pow(2)
    w = torch.softmax(-alpha * d / (2 * scale), dim=1)
    return (w * work).sum(1).to(D.dtype)


class LightPath(nn.Module):
    """Predict a residual from center coefficients and two adjacent-frame differences."""

    def __init__(self, C=24, rho=0.5, n_blocks=2, n_bins=3):
        super().__init__()
        self.stem = nn.Conv2d(9, C, 1)
        self.blocks = nn.ModuleList([PartialWARC(C, rho, n_bins) for _ in range(n_blocks)])
        self.head = nn.Conv2d(C, 3, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, x, k, alpha, groups=None):
        h = self.stem(x)
        for b in self.blocks:
            h = b(h, k, alpha, groups)
        return x[:, :3] + self.head(h)


class TriBandMix(nn.Module):
    """Mix LH, HL and HH coefficients independently for each color channel."""

    def __init__(self, ch=3):
        super().__init__()
        self.w = nn.Parameter(torch.eye(3).unsqueeze(-1).repeat(1, 1, ch))   # (out_sb,in_sb,ch)

    def forward(self, bands):
        x = torch.stack(bands, 1)                                            # (B,3,ch,h,w)
        y = torch.einsum("oic,bichw->bochw", self.w, x)
        return [y[:, i] for i in range(3)]


class FullPath(nn.Module):
    """Combine temporal differences, mixed details, Skip, variance and structure context."""

    def __init__(self, C=36, n_blocks=4, Cr=16, n_bins=3):
        super().__init__()
        self.cin = 3 + 3 + 6 + 3 + 1 + Cr
        self.stem = nn.Conv2d(self.cin, C, 1)
        self.blocks = nn.ModuleList([WARC(C, n_bins=n_bins) for _ in range(n_blocks)])
        self.head_w = nn.Parameter(torch.zeros(3, C, 3, 3)); self.head_b = nn.Parameter(torch.zeros(3))

    def forward(self, x, k, alpha, groups=None):
        h = self.stem(x)
        for b in self.blocks:
            h = b(h, k, alpha, groups)
        return x[:, :3] + conv3x3_reflect(h, self.head_w, self.head_b)


class PixelRefine(nn.Module):
    """Refine the reconstructed image at full resolution."""

    def __init__(self, C=16, expand=2):
        super().__init__()
        self.pc = min(C, max(4, C // 4))
        self.w_in = nn.Parameter(torch.empty(C, 3, 3, 3)); nn.init.kaiming_normal_(self.w_in, nonlinearity="relu")
        self.b_in = nn.Parameter(torch.zeros(C)); self.act_in = nn.PReLU(C)
        self.w_pc = nn.Parameter(torch.empty(self.pc, self.pc, 3, 3)); nn.init.kaiming_normal_(self.w_pc, nonlinearity="relu")
        self.b_pc = nn.Parameter(torch.zeros(self.pc))
        self.fc1 = nn.Conv2d(C, expand * C, 1); self.act = nn.PReLU(expand * C)
        self.fc2 = nn.Conv2d(expand * C, C, 1)
        self.w_out = nn.Parameter(torch.zeros(3, C, 3, 3)); self.b_out = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        h = self.act_in(conv3x3_reflect(x, self.w_in, self.b_in))
        y = torch.cat([conv3x3_reflect(h[:, :self.pc], self.w_pc, self.b_pc), h[:, self.pc:]], 1)
        h = h + self.fc2(self.act(self.fc1(y)))
        return x + conv3x3_reflect(h, self.w_out, self.b_out)
