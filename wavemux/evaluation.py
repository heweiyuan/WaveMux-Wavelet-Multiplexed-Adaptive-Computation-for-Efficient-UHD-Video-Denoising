"""Reproducible validation input and compute-budget calibration."""
import hashlib
import json
import math
from pathlib import Path

import torch

from .data import stable_seed
from .infer import tiled_forward
from .metrics import psnr
from .noise import degrade_scene_window


def jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def file_sha256(path):
    if path is None:
        return None
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False) + "\n", encoding="utf8")


def iter_evaluation_inputs(ds, device="cpu", eta=None):
    if ds.train or not len(ds):
        raise ValueError("expected a nonempty validation split")
    for sample in ds:
        clean = sample["clean"][None].to(device).float().div_(255)
        seed = stable_seed(ds.seed, "scene-v1", ds.split, sample["scene_id"])
        strength = float(sample["eta"]) if eta is None else float(eta)
        noisy = degrade_scene_window(clean[0], seed, sample["window_start"], eta=strength)[None]
        yield {key: sample[key] for key in ("scene_id", "sample_id")}, clean, noisy
        del clean, noisy


def select_price(chunks, costs, target, tolerance=1e-3):
    """Search cached logits once per validation pass without rerunning the model."""
    if not chunks or not min(costs) <= target <= max(costs):
        raise ValueError("invalid validation data or compute budget")
    candidates = {}
    def evaluate(price):
        counts = torch.zeros(len(costs), dtype=torch.long)
        for logits in chunks:
            routes = (logits - price * costs).argmax(-1)
            counts += torch.bincount(routes, minlength=len(costs))
        n = counts.sum().item()
        candidates[price] = sum(count / n * cost for count, cost in zip(counts.tolist(), costs.tolist()))
        return candidates[price]

    lo, hi = -20., 20.
    high_cost, low_cost = evaluate(lo), evaluate(hi)
    if low_cost - tolerance <= target <= high_cost + tolerance:
        for _ in range(25):
            mid = (lo + hi) / 2
            cost = evaluate(mid)
            if abs(cost - target) <= tolerance:
                break
            if cost > target:
                lo = mid
            else:
                hi = mid
    return min(candidates.items(), key=lambda item: (abs(item[1] - target), item[1], abs(item[0])))


@torch.no_grad()
def validate(model, ds, settings, device):
    model.eval()
    tile = settings["val_tile"]
    overlap = settings["val_overlap"]
    target = settings["val_target"]
    chunks = []
    for _, clean, noisy in iter_evaluation_inputs(ds, device):
        logits = tiled_forward(model, noisy, tile=tile, overlap=overlap, logits_only=True)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite validation logits")
        chunks.append(logits)
        del clean, noisy, logits
    tolerance = 1e-3
    price, cost = select_price(chunks, model.costs.detach().cpu(), target, tolerance)
    del chunks
    scores = []
    for _, clean, noisy in iter_evaluation_inputs(ds, device):
        restored = tiled_forward(model, noisy, price, tile, overlap)
        scores.append(psnr(restored, clean[:, model.T // 2]))
        del clean, noisy, restored
    error = abs(cost - target)
    return {"psnr": math.fsum(scores) / len(scores), "lambda": price, "cbar": cost,
            "checkpoint_selection": {"target_cbar": target, "within_tolerance": error <= tolerance,
                                     "rank_error": 0.0 if error <= tolerance else error}}
