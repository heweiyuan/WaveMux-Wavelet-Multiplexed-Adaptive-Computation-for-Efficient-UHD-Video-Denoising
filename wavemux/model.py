"""Two-level WaveMux denoiser with sparse detail restoration."""
import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CFG
from .dwt import dwt2_clip, idwt2, estimate_image_sigma, pad_right_bottom
from .structure import StructureBranch
from .router import Router, routing_features, gate, mean_routing_cost, PATHS
from .paths import skip_path, LightPath, FullPath, TriBandMix, PixelRefine
from .engine import patchify, unpatchify, gates_to_patches, run_paths, sparse_dispatch
from .warc import WARC, RepBlock, validate_sigma, interpolation_weights

SUB = ("LH", "HL", "HH")


@dataclass(frozen=True, eq=False)
class _FrameCalibration:
    """Noise scale and interpolation weights for one window."""
    source: torch.Tensor
    sigma: torch.Tensor
    alpha: torch.Tensor
    bank: tuple


class WaveMux(nn.Module):
    levels = (2, 1)
    path_names = PATHS

    def __init__(self, cfg=CFG):
        super().__init__()
        self.cfg = cfg = copy.deepcopy(cfg)
        self.T = cfg["T"]
        self.patch = cfg["patch"]
        if self.T < 3 or self.T % 2 != 1:
            raise ValueError("WaveMux requires an odd temporal window T >= 3")
        if cfg["structure"]["shift_blocks"] > self.T // 2:
            raise ValueError("shift_blocks must not exceed T//2")
        unknown = set(cfg) - set(CFG)
        if unknown:
            raise ValueError(f"unknown model settings: {sorted(unknown)}")
        if any(not isinstance(self.patch[l], int) or self.patch[l] < 2 for l in self.levels):
            raise ValueError("detail patch sizes must be integers >= 2")
        self.alignment = self.patch[1] * 2
        if self.patch[2] * 4 != self.alignment:
            raise ValueError("both wavelet levels must use the same image-space patch footprint")
        costs = torch.tensor(cfg["costs"], dtype=torch.float32)
        if costs.shape != (3,) or not torch.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("costs must contain three finite nonnegative path costs")
        if not (costs[0] <= costs[1] <= costs[2]):
            raise ValueError("costs must be ordered Skip <= Light <= Full")
        self.register_buffer("costs", costs)
        Cr = cfg["structure"]["Cr"]
        K = cfg["bank"]["n_bins"]
        if type(K) is not int or K < 2:
            raise ValueError("the noise-conditioned kernel bank needs at least two bins")
        self.structure = StructureBranch(**cfg["structure"])
        self.routers = nn.ModuleDict({str(l): Router(Cr=Cr, Ch=cfg["router"]["Ch"]) for l in self.levels})
        self.light = nn.ModuleDict({str(l): LightPath(C=cfg["light"][l]["C"], rho=cfg["light"]["rho"],
                                                      n_bins=K) for l in self.levels})
        self.full = nn.ModuleDict({str(l): FullPath(C=cfg["full"][l]["C"], n_blocks=cfg["full"][l]["n_blocks"],
                                                    Cr=Cr, n_bins=K) for l in self.levels})
        self.tri = nn.ModuleDict({str(l): TriBandMix() for l in self.levels})
        self.refine = PixelRefine(**cfg["refine"])

    def pad_input(self, clip):
        h, w = clip.shape[-2:]
        return pad_right_bottom(clip, (-h) % self.alignment, (-w) % self.alignment)

    def _bank_settings(self):
        bank = self.cfg["bank"]
        return bank["n_bins"], bank["sigma_lo"], bank["sigma_hi"]

    @torch.no_grad()
    def prepare_frame(self, sigma):
        """Compute the noise scale and bank weights shared by all tiles in a window."""
        if self.training:
            raise ValueError("use eval() for frame preparation")
        if not torch.is_tensor(sigma) or not sigma.is_floating_point() or sigma.numel() != 1:
            raise ValueError("frame preparation expects one floating global noise estimate")
        work = sigma.float() if sigma.dtype in (torch.float16, torch.bfloat16) else sigma
        validate_sigma(work)
        value = work.reshape(1, 1, 1, 1).clamp_min(1e-6)
        bank = self._bank_settings()
        return _FrameCalibration(sigma, value, interpolation_weights(value, *bank), bank)

    def _level(self, l, bands, sigma, ctx_grid, g_l, alpha, sparse, dispatch=None):
        p = self.patch[l]
        c = self.T // 2
        Ds = [bands[f"{k}{l}"] for k in SUB]                     # each (B,T,3,h,w)
        B, T, _, h, w = Ds[0].shape
        gh, gw = h // p, w // p
        groups = [gh * gw] * B                                   # Contiguous patches per sample.
        centers = [D[:, c] for D in Ds]
        mixed = self.tri[str(l)](centers)
        skips = [skip_path(D, sigma, self.cfg["skip"]["alpha"]) for D in Ds]
        ctx_up = None
        out = {}
        for si, k in enumerate(SUB):
            D, Dc = Ds[si], centers[si]
            selection = dispatch[si] if dispatch is not None else None
            need_light = selection is None or selection[0][0].numel() > 0
            need_full = selection is None or selection[1][0].numel() > 0
            if not (need_light or need_full):
                out[f"{k}{l}"] = skips[si]
                continue
            diff_p, diff_n = Dc - D[:, c - 1], Dc - D[:, c + 1]
            light_in = full_in = None
            if need_light:
                light_in = patchify(torch.cat([Dc, diff_p, diff_n], 1), p)
            if need_full:
                if ctx_up is None:
                    ctx_up = F.interpolate(ctx_grid, size=(h, w), mode="nearest")
                stats = D.float() if D.dtype in (torch.float16, torch.bfloat16) else D
                var = torch.log1p(stats.var(dim=1, unbiased=False).mean(1, keepdim=True) /
                                  sigma.to(stats.dtype).pow(2)).to(D.dtype)
                full_in = patchify(torch.cat([Dc, mixed[si], diff_p, diff_n, skips[si], var, ctx_up], 1), p)
            y = run_paths(self.light[str(l)], self.full[str(l)],
                          light_in, full_in, patchify(skips[si], p),
                          gates_to_patches(g_l[:, si]), k, alpha, groups, sparse, selection=selection)
            out[f"{k}{l}"] = unpatchify(y, B, gh, gw, p)
        return out

    def forward(self, clip, lam=0.0, sparse=False, tau=1.0, stochastic=False,
                uniform_gate=False, hard=True, sigma=None, *, logits_only=False, frame=None):
        """Denoise the center frame or return only router logits for price calibration."""
        if clip.ndim != 5 or clip.shape[1:3] != (self.T, 3) or min(clip.shape[0], *clip.shape[-2:]) < 1:
            raise ValueError(f"clip must have shape (B,{self.T},3,H,W) with positive B,H,W")
        if not clip.is_floating_point():
            raise ValueError("clip must be floating point, normalized to [0,1]")
        if sparse and self.training:
            raise ValueError("sparse execution is for evaluation; use dense path outputs to train the router")
        if logits_only and self.training:
            raise ValueError("use eval() for price calibration")
        if sparse and (not hard or uniform_gate):
            raise ValueError("sparse execution requires one-hot hard gates; soft/uniform gates require dense mode")
        H0, W0 = clip.shape[-2:]
        x = self.pad_input(clip)
        bands = dwt2_clip(x)
        c = self.T // 2
        sigma_dtype = torch.float32 if clip.dtype in (torch.float16, torch.bfloat16) else clip.dtype
        if frame is not None:
            if (self.training or clip.shape[0] != 1 or not isinstance(frame, _FrameCalibration)
                    or frame.bank != self._bank_settings() or frame.sigma.device != clip.device
                    or frame.sigma.dtype != sigma_dtype or (sigma is not None and sigma is not frame.source)):
                raise ValueError("frame calibration does not match this inference window")
            sigma, alpha = frame.sigma, frame.alpha
        else:
            if sigma is None:
                sigma = estimate_image_sigma(clip[:, c])
            else:
                sigma = torch.as_tensor(sigma, device=clip.device, dtype=sigma_dtype)
                if sigma.numel() not in (1, clip.shape[0]):
                    raise ValueError("sigma must be scalar or have one value per example")
                sigma = sigma.reshape(-1, 1, 1, 1).expand(clip.shape[0], 1, 1, 1)
            validate_sigma(sigma)
            sigma = sigma.clamp_min(1e-6)
            if not logits_only:
                alpha = interpolation_weights(sigma, *self._bank_settings())
        s_hat, ctx = self.structure(bands["LL2"])
        ctx_grid = F.avg_pool2d(ctx, self.patch[2])
        out_bands, logits_all, gates_all = {"LL2": s_hat}, {}, {}
        info = dict(logits=logits_all, sigma=sigma, padded_shape=tuple(x.shape[-2:]),
                    original_shape=(H0, W0), alignment=self.alignment)
        for l in self.levels:
            p = self.patch[l]
            z = torch.cat([routing_features(bands[f"{k}{l}"][:, c], bands[f"{k}{l}"][:, c - 1], sigma, p)
                           for k in SUB], dim=1)
            if self.training and z.shape[0] * z.shape[-2] * z.shape[-1] == 1:
                raise ValueError("router BatchNorm training needs B*grid_height*grid_width > 1")
            logits = self.routers[str(l)](z, ctx_grid)
            logits_all[l] = logits
            if logits_only:
                continue
            if uniform_gate:
                gates_all[l] = torch.full_like(logits, 1.0 / len(self.path_names))
            else:
                gates_all[l] = gate(logits, lam, self.costs, tau=tau, hard=hard, stochastic=stochastic)
        if logits_only:
            return info
        route_maps = {l: g.argmax(2) for l, g in gates_all.items()}  # (B,3sub,gh,gw)
        dispatch = sparse_dispatch(route_maps) if sparse else {}
        for l in self.levels:
            out_bands.update(self._level(l, bands, sigma, ctx_grid, gates_all[l], alpha, sparse,
                                         dispatch=dispatch.get(l)))
        rec = idwt2(out_bands)
        out = self.refine(rec)[..., :H0, :W0].clamp(0, 1)
        cbar_per_sample = mean_routing_cost(gates_all, self.costs, reduction="none")
        cbar = cbar_per_sample.mean()
        return dict(out=out, bands=out_bands, **info, gates=gates_all,
                    routes=route_maps, cbar=cbar, cbar_per_sample=cbar_per_sample)

    @torch.no_grad()
    def deploy(self):
        """Fold the training branches and switch to evaluation mode."""
        self.eval()
        for m in self.modules():
            if isinstance(m, (WARC, RepBlock, Router)) and not m.deployed:
                m.fold()
        return self

    def train(self, mode=True):
        if mode and any(getattr(m, "deployed", False) for m in self.modules() if m is not self):
            raise ValueError("a folded model is inference-only; reload its unfused training checkpoint")
        return super().train(mode)
