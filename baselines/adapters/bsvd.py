"""Run BSVD's blind training networks on independent five-frame windows."""

import builtins
from types import ModuleType, SimpleNamespace

import torch
from torch import nn
import yaml

from ..sources import catalog

_SOURCES = (
    "BasicSR/basicsr/utils/registry.py",
    "Experimental_root/models/global_queue_buffer.py",
    "Experimental_root/archs/archs_2d/wnet_models.py",
    "Experimental_root/archs/temporal_shift_ops/temporal_shift.py",
    "Experimental_root/archs/tsm_arch.py",
)


def source_files(variant):
    if variant not in ("bsvd32", "bsvd64"):
        raise ValueError(f"Unknown BSVD variant: {variant!r}")
    config, = [name for name in catalog()[variant]["files"] if name.endswith(".yml")]
    return [*_SOURCES, config]


def _load(path, imports=None):
    """Resolve upstream imports locally, avoiding global BasicSR registrations."""
    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        key = "." * level + name
        if imports and key in imports:
            return imports[key]
        return builtins.__import__(name, globals, locals, fromlist, level)

    module = ModuleType(f"_bsvd.{path.stem}")
    module.__file__ = str(path)
    module.__builtins__ = dict(vars(builtins), __import__=local_import)
    module.print = lambda *args, **kwargs: None  # Per-layer constructor logging.
    exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    return module


class _BSVD(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, clip):
        if clip.ndim != 5 or clip.shape[1:3] != (5, 3) or not clip.shape[0]:
            raise ValueError("BSVD expects (B, 5, 3, H, W) RGB clips")
        h, w = clip.shape[-2:]
        if h % 4 or w % 4:
            raise ValueError("BSVD needs spatial dimensions divisible by 4")
        # Upstream batch_shift treats the flattened B*T axis as one video in eval.
        if not self.training and clip.shape[0] > 1:
            return torch.cat([self.net(x)[:, 2] for x in clip.split(1)], dim=0)
        return self.net(clip)[:, 2].contiguous()


def build(variant, root) -> nn.Module:
    registry, queues, wnet, shift, tsn, config = (root / p for p in source_files(variant))
    options = yaml.safe_load(config.read_text(encoding="utf-8"))["network_g"]
    if options.pop("type") != "TSN" or not options["net2d_opt"].get("blind"):
        raise ValueError(f"Expected a blind TSN configuration in {config}")
    options.update(num_segments=5, enable_past_buffer=False)
    temporal = _load(shift, {
        "Experimental_root.models": SimpleNamespace(global_queue_buffer=_load(queues)),
    })
    module = _load(tsn, {
        "basicsr.utils.registry": _load(registry),
        ".archs_2d.wnet_models": _load(wnet),
        ".temporal_shift_ops.temporal_shift": temporal,
    })
    return _BSVD(module.TSN(**options))
