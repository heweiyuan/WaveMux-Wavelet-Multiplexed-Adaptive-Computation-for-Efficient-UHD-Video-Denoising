"""Restore LL2 and extract context using temporal channel shifts."""
import torch
import torch.nn as nn
from .warc import RepBlock, conv3x3_reflect


def temporal_shift(x, r=0.25, *, valid_only=False):
    """Shift channel groups between neighboring frames and optionally trim the edges."""
    B, n, C, H, W = x.shape
    if not 0 <= r <= 1:
        raise ValueError("shift ratio must lie in [0,1]")
    g = int(C * r / 2)
    if valid_only and n > 2:
        # Compute only the interior frames consumed by the next block.
        if g == 0:
            return x[:, 1:-1]
        return torch.cat([x[:, :-2, :g], x[:, 2:, g:2 * g], x[:, 1:-1, 2 * g:]], dim=2)
    if g == 0:
        return x
    y = x.clone()
    y[:, 1:, :g] = x[:, :-1, :g]; y[:, 0, :g] = 0
    y[:, :-1, g:2 * g] = x[:, 1:, g:2 * g]; y[:, -1, g:2 * g] = 0
    return y


class StructureBranch(nn.Module):
    def __init__(self, C=32, Ns=6, Cr=16, shift_blocks=2, shift_ratio=0.25):
        super().__init__()
        if not 0 < shift_blocks <= Ns or not 0 < shift_ratio <= 1:
            raise ValueError("invalid shift block count or ratio")
        self.C, self.Cr, self.S, self.r = C, Cr, shift_blocks, shift_ratio
        self.stem_w = nn.Parameter(torch.empty(C, 3, 3, 3)); nn.init.kaiming_normal_(self.stem_w, nonlinearity="relu")
        self.stem_b = nn.Parameter(torch.zeros(C))
        self.stem_act = nn.PReLU(C)
        self.blocks = nn.ModuleList([RepBlock(C) for _ in range(Ns)])
        self.den_w = nn.Parameter(torch.zeros(3, C, 3, 3)); self.den_b = nn.Parameter(torch.zeros(3))
        self.rt_w = nn.Parameter(torch.empty(Cr, C, 3, 3)); nn.init.kaiming_normal_(self.rt_w, nonlinearity="relu")
        self.rt_b = nn.Parameter(torch.zeros(Cr)); self.rt_act = nn.PReLU(Cr)

    def forward(self, ll2):
        """Return the restored center LL2 band and spatial context."""
        B, T, _, h, w = ll2.shape
        c = T // 2
        f = self.stem_act(conv3x3_reflect(ll2.flatten(0, 1), self.stem_w, self.stem_b))
        cur = f.view(B, T, self.C, h, w)
        for i, blk in enumerate(self.blocks):
            if i < self.S:                              # Trim one frame at each end.
                cur = temporal_shift(cur, self.r, valid_only=True)
            elif cur.shape[1] > 1:
                cur = cur[:, cur.shape[1] // 2:cur.shape[1] // 2 + 1]
            n = cur.shape[1]
            cur = blk(cur.flatten(0, 1)).view(B, n, self.C, h, w)
        fc = cur[:, cur.shape[1] // 2]
        s_hat = ll2[:, c] - conv3x3_reflect(fc, self.den_w, self.den_b)
        ctx = self.rt_act(conv3x3_reflect(fc, self.rt_w, self.rt_b))
        return s_hat, ctx
