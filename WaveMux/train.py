"""Train WaveMux on clean RGB sequences."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from wavemux.config import CFG
from wavemux.model import WaveMux
from wavemux.losses import total_loss
from wavemux.data import VideoFolder, stable_seed
from wavemux.noise import degrade_batch, NOISE_CONFIG
from wavemux.evaluation import file_sha256, validate, write_json
from wavemux.io import load_paths, load_config, merge_config as _merge, canonical_config, read_checkpoint

ROOT = Path(__file__).resolve().parent
TRAIN = dict(
    iters=250_000, batch=2, crop=384, warmup=0,
    stage_a=30_000, stage_b=100_000, tau=(5.0, 1.0, 0.5),
    lam_max=0.5, lam_w=0.10, charbonnier_eps=1e-3, balance_w=0.01,
    lr=2e-4, lr_min=1e-6, betas=(0.9, 0.99), wd=1e-4, clip=1.0,
    ema=0.999, eta_range=(0.8, 3.2),
    val_every=5_000, val_windows="all", val_crop=None, val_tile=512,
    val_overlap=64, val_target=1 / 3, val_eta=2.0,
    save_every=5_000, log_every=100,
)


def stage_of(it, s):
    if it < s["stage_a"]:
        return "A"
    return "B" if it < s["stage_b"] else "C"


def _ramp(it, start, end, t0, t1):
    """Interpolate geometrically between inclusive steps."""
    if it <= start:
        return t0
    if it >= end:
        return t1
    return t0 * (t1 / t0) ** ((it - start) / (end - start))


def tau_of(it, s):
    t0, t1, t2 = s["tau"]
    start = s["stage_a"]
    if it < s["stage_b"]:
        return _ramp(it, start, s["stage_b"], t0, t1)
    return _ramp(it, s["stage_b"], s["iters"] - 1, t1, t2)


def lr_of(it, s):
    if it < s["warmup"]:
        return s["lr"] * (it + 1) / max(1, s["warmup"])
    r = min(1.0, (it - s["warmup"]) / max(1, s["iters"] - 1 - s["warmup"]))
    return s["lr_min"] + 0.5 * (s["lr"] - s["lr_min"]) * (1 + math.cos(math.pi * r))


def sample_prices(batch_size, lam_max, stage, device="cpu"):
    """Sample a price for each example."""
    if stage == "A":
        return torch.zeros(batch_size, device=device)
    u = torch.rand(batch_size, device=device) * 2 - 1
    return lam_max * u * u.abs()


def training_controls(it, s, batch_size, device="cpu"):
    """Set routing controls for one update."""
    stage = stage_of(it, s)
    prices = sample_prices(batch_size, s["lam_max"], stage, device)
    return dict(stage=stage, tau=tau_of(it, s), lam=prices,
                balance_w=s["balance_w"] if stage == "B" else 0.)


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(bool(deterministic))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = False


def rng_state(device="cpu"):
    """Save CPU and active-device RNG states."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    device = torch.device(device)
    cuda_state, source_index = None, None
    if device.type == "cuda":
        source_index = device.index if device.index is not None else torch.cuda.current_device()
        cuda_state = torch.cuda.get_rng_state(torch.device("cuda", source_index))
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(), cuda=cuda_state, cuda_device_index=source_index)


def restore_rng_state(state, device="cpu", saved_device=None):
    """Restore the original training RNG on the current device."""
    device = torch.device(device)
    if device.type == "cuda":
        saved = state.get("cuda")
        if isinstance(saved, (tuple, list)):
            source_index = state.get("cuda_device_index")
            if source_index is None:
                # Legacy cuda runs defaulted to GPU 0.
                source_index = torch.device(saved_device or "cuda").index or 0
            if not 0 <= source_index < len(saved):
                raise ValueError(f"legacy checkpoint lacks RNG state for source cuda:{source_index}")
            saved = saved[source_index]
        if not torch.is_tensor(saved) or saved.dtype != torch.uint8 or saved.ndim != 1 or not saved.numel():
            raise ValueError("missing or invalid CUDA training RNG state")
        torch.cuda.set_rng_state(saved.cpu(), device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())


class IterationBatchSampler(Sampler):
    """Derive sample order and augmentation seeds from the completed step."""
    def __init__(self, size, batch_size, total_steps, start_step=0, seed=0):
        if batch_size < 1 or size < batch_size:
            raise ValueError("dataset must have at least one complete batch")
        if not 0 <= start_step <= total_steps:
            raise ValueError("invalid sampler step interval")
        self.size, self.batch_size = int(size), int(batch_size)
        self.total_steps, self.start_step, self.seed = int(total_steps), int(start_step), int(seed)
        self.steps_per_epoch = self.size // self.batch_size

    def __len__(self):
        return self.total_steps - self.start_step

    def __iter__(self):
        cached_epoch, order = None, None
        for step in range(self.start_step, self.total_steps):
            epoch, local = divmod(step, self.steps_per_epoch)
            if epoch != cached_epoch:
                g = torch.Generator().manual_seed(stable_seed(self.seed, "epoch", epoch))
                order = torch.randperm(self.size, generator=g).tolist()
                cached_epoch = epoch
            ids = order[local * self.batch_size:(local + 1) * self.batch_size]
            yield [(index, stable_seed(self.seed, "augmentation", step, j)) for j, index in enumerate(ids)]


def array_collate(samples):
    """Collate NumPy arrays when shared tensor storage is unavailable."""
    result = {}
    for key, first in samples[0].items():
        if torch.is_tensor(first):
            result[key] = np.stack([sample[key].numpy() for sample in samples])
        elif isinstance(first, (int, float)):
            result[key] = np.asarray([sample[key] for sample in samples])
        else:
            result[key] = [sample[key] for sample in samples]
    return result


def tensor_batch(batch):
    return {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
            for key, value in batch.items()}


@torch.no_grad()
def update_ema(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def _atomic_save(state, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def dataset_manifest(ds, frame_index=None):
    """Hash ordered frame contents independently of the root path."""
    description = ds.describe()
    for info, (_, paths) in zip(description["scenes"], ds.scenes, strict=True):
        h = hashlib.sha256()
        for path in paths:
            digest = file_sha256(path)
            h.update(bytes.fromhex(digest))
            if frame_index is not None:
                frame_index.setdefault(digest, f"{info['scene_id']}/{Path(path).name}")
        info["ordered_frame_digests_sha256"] = h.hexdigest()
    return description


def training_manifests(tr, va, strict=False):
    """Detect identical clips under different names."""
    tr_files, va_files = {}, {}
    manifests = dict(train=dataset_manifest(tr, tr_files), val=dataset_manifest(va, va_files))
    train_scenes = {row["ordered_frame_digests_sha256"]: row["scene_id"]
                    for row in manifests["train"].get("scenes", [])}
    for row in manifests["val"].get("scenes", []):
        match = train_scenes.get(row["ordered_frame_digests_sha256"])
        if match is not None:
            raise ValueError(f"identical train/val scene contents: {match} and {row['scene_id']}")
    matches = sorted(tr_files.keys() & va_files.keys())
    evidence = dict(strict=strict, matching_file_digests=len(matches),
                    examples=[dict(sha256=d, train=tr_files[d], val=va_files[d]) for d in matches[:10]])
    if matches:
        msg = (f"{len(matches)} distinct byte-identical frame files across train and val. "
               "Check the scene splits.")
        if strict:
            raise ValueError(msg)
        print("WARNING:", msg, flush=True)
    return manifests, evidence


def optimizer_update(model, opt, scaler, noisy, target, controls, s, max_retries=16):
    """Restore BatchNorm and RNG state before retrying an AMP overflow."""
    amp = scaler.is_enabled()
    stage = controls["stage"]
    if amp:
        # BatchNorm buffers change during the forward pass.
        initial_bn = [(v, v.clone()) for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)
                      for v in m.buffers(recurse=False)]
        initial_rng = torch.cuda.get_rng_state(noisy.device) if noisy.is_cuda else torch.get_rng_state()
    for retry in range(max_retries + 1):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=noisy.device.type, enabled=amp):
            output = model(noisy, lam=controls["lam"], sparse=False, tau=controls["tau"],
                           uniform_gate=(stage == "A"), stochastic=(stage != "A"), hard=(stage == "C"))
        loss, logs = total_loss(output, target, lam=controls["lam"], lam_w=s["lam_w"],
                                eps=s["charbonnier_eps"], balance_w=controls["balance_w"])
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite forward loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), s["clip"], error_if_nonfinite=not amp)
        if torch.isfinite(norm):
            scaler.step(opt)
            scaler.update()
            logs["amp_retries"] = retry
            return output, loss.detach(), logs, norm
        # The norm reduction can overflow even with finite gradients.
        if not amp or retry == max_retries:
            raise FloatingPointError(f"nonfinite gradient norm after {retry} AMP retries")
        scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
        for value, original in initial_bn:
            value.copy_(original)
        if noisy.is_cuda:
            torch.cuda.set_rng_state(initial_rng, noisy.device)
        else:
            torch.set_rng_state(initial_rng)
        del output, loss


def settings_for(cfg, options):
    unknown = options.keys() - TRAIN.keys()
    if unknown:
        raise ValueError(f"unknown training keys {sorted(unknown)}")
    s = {**TRAIN, **options}
    if s["val_windows"] == "all":
        s["val_windows"] = None
    for key in ("iters", "batch", "crop", "log_every", "val_every", "save_every", "val_tile"):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    alignment = 2 * cfg["patch"][1]
    tile, overlap = s["val_tile"], s["val_overlap"]
    if alignment < 1 or any(x % alignment for x in (s["crop"], tile, overlap)) or not 0 <= overlap < tile:
        raise ValueError("invalid crop size, tile size or overlap")
    if s["batch"] * (s["crop"] // alignment) ** 2 < 2:
        raise ValueError("router BatchNorm needs at least two examples or patches")
    if not 0 <= s["stage_a"] <= s["stage_b"] or not 0 <= s["ema"] < 1 or not 0 <= s["val_target"] <= 1:
        raise ValueError("invalid training stages, EMA or target")
    if s["warmup"] < 0 or len(s["tau"]) != 3 or not all(math.isfinite(v) and v > 0 for v in s["tau"]):
        raise ValueError("invalid warmup or gate temperatures")
    if not all(math.isfinite(s[k]) and s[k] > 0 for k in ("lr", "charbonnier_eps", "clip")):
        raise ValueError("learning rate, epsilon and gradient clipping must be positive")
    if s["lr_min"] > s["lr"] or not all(math.isfinite(s[k]) and s[k] >= 0 for k in
                                        ("lam_max", "lam_w", "balance_w", "wd", "lr_min")):
        raise ValueError("invalid loss weights, weight decay or minimum learning rate")
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", type=Path, help="path to last.pth")
    parser.add_argument("--stop-after", type=int, help="pause at this step without changing the schedule")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--noise-seed", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = parser.parse_args()
    device = torch.device(a.device)
    amp = device.type == "cuda"
    if amp:
        torch.cuda.set_device(device if device.index is not None else 0)
    elif device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    if a.workers < 0:
        parser.error("workers must be nonnegative")
    ck = read_checkpoint(a.resume) if a.resume else {}
    if a.resume and (ck.get("deployed") or not {"cfg", "train", "it", "opt", "ema", "rng", "scaler"} <= ck.keys()):
        parser.error("resume requires a training checkpoint")
    config = a.config or (None if ck else ROOT / "configs/wavemux.yaml")
    options = load_config(config)
    paths = load_paths(config, data_root=a.data, run_dir=a.out)
    root = paths.get("data_root") or ck.get("data_root")
    if not root:
        parser.error("specify --data or paths.data_root")
    out = Path(a.out or (a.resume.parent if ck else paths.get("run_dir", ROOT / "runs/wavemux")))
    if ck and out.resolve() != a.resume.resolve().parent:
        parser.error("resume in the original checkpoint folder")
    if not ck and out.exists() and any(out.iterdir()):
        parser.error("choose a new output folder or use --resume")
    cfg = _merge(ck.get("cfg", CFG), options.get("model", {}))
    s = settings_for(cfg, {**ck.get("train", {}), **options.get("train", {})})
    seed = a.seed if a.seed is not None else ck.get("seed", 0)
    noise_seed = a.noise_seed if a.noise_seed is not None else ck.get("noise_seed", 1234)
    start = ck.get("it", 0)
    stop = s["iters"] if a.stop_after is None else a.stop_after
    if not start < stop <= s["iters"]:
        parser.error("stop step must follow the checkpoint and fit the schedule")
    if ck:
        if (canonical_config(cfg) != canonical_config(ck["cfg"]) or
                canonical_config(s) != canonical_config(ck["train"]) or
                seed != ck["seed"] or noise_seed != ck["noise_seed"] or
                amp != ck["runtime"]["amp"] or ck.get("noise_config") != NOISE_CONFIG):
            parser.error("checkpoint settings differ from this run")
    deterministic = ck.get("deterministic", False)
    seed_everything(seed, deterministic)
    tr = VideoFolder(root, "train", T=cfg["T"], crop=s["crop"], train=True, eta=s["eta_range"], seed=noise_seed)
    va = VideoFolder(root, "val", T=cfg["T"], crop=s["val_crop"], train=False, eta_val=s["val_eta"],
                     max_windows=s["val_windows"], seed=noise_seed)
    if {x for x, _ in tr.scenes} & {x for x, _ in va.scenes}:
        parser.error("train and val scene names overlap")
    manifest, audit = training_manifests(tr, va)
    if ck and manifest != ck.get("data_manifest"):
        parser.error("training or validation data changed")
    sampler = IterationBatchSampler(len(tr), s["batch"], stop, start, seed)
    loader = DataLoader(tr, batch_sampler=sampler, num_workers=a.workers, pin_memory=amp,
                        persistent_workers=a.workers > 0, multiprocessing_context="spawn" if a.workers else None,
                        generator=torch.Generator().manual_seed(stable_seed(seed, "loader")))
    model = WaveMux(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], betas=s["betas"], weight_decay=s["wd"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    score, rank, best_step = -math.inf, math.inf, None
    best = out / "best.pth"
    digest = None
    log = out / "training.jsonl"
    if ck:
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        score, rank, best_step = ck["best_score"], ck["best_rank_error"], ck["best_step"]
        digest = ck.get("best_sha256")
        if best_step is not None:
            if not best.is_file() or file_sha256(best) != (digest or file_sha256(a.resume)):
                parser.error("best.pth is missing or mismatched")
            digest = file_sha256(best)
        if log.exists():
            entries = [line for line in log.read_text().splitlines() if json.loads(line)["step"] <= start]
            log.write_text("".join(line + "\n" for line in entries))
        restore_rng_state(ck["rng"], device, ck["runtime"]["device"])
        del ck
    runtime = dict(torch=str(torch.__version__), device=a.device, amp=amp, workers=a.workers)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", dict(model=cfg, train=s, seed=seed, noise_seed=noise_seed, runtime=runtime))

    def checkpoint():
        return dict(format_version=3, cfg=cfg, train=s, it=step, model=model.state_dict(), ema=ema.state_dict(),
                    opt=opt.state_dict(), scaler=scaler.state_dict(), rng=rng_state(device), seed=seed,
                    noise_seed=noise_seed, noise_config=NOISE_CONFIG, data_root=str(root), data_manifest=manifest,
                    split_audit=audit, runtime=runtime, best_score=score, best_step=best_step, best_rank_error=rank,
                    best_sha256=digest, validation=validation, deterministic=deterministic, deployed=False, smoke=False)

    for i, batch in enumerate(loader, start):
        step = i + 1
        clean = batch["clean"].to(device, non_blocking=True).float().div_(255)
        noisy = degrade_batch(clean, batch["eta"], seed=batch["seed"])
        controls = training_controls(i, s, len(clean), device)
        lr = lr_of(i, s)
        for group in opt.param_groups:
            group["lr"] = lr
        output, loss, logs, norm = optimizer_update(model, opt, scaler, noisy, clean[:, model.T // 2], controls, s)
        update_ema(ema, model, s["ema"])
        del clean, noisy, output, batch
        record = dict(step=step, lr=lr, loss=float(loss), grad_norm=float(norm), stage=controls["stage"])
        validation = None
        if step % s["val_every"] == 0 or step == s["iters"]:
            validation = validate(ema, va, s, device)
            record["val_psnr"] = validation["psnr"]
            error = validation["checkpoint_selection"]["rank_error"]
            if (error, -validation["psnr"]) < (rank, -score):
                rank, score, best_step = error, validation["psnr"], step
                digest = None
                _atomic_save(checkpoint(), best)
                digest = file_sha256(best)
        if step == 1 or step == stop or validation or step % s["log_every"] == 0:
            with log.open("a", encoding="utf8") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            print(f"{step}/{s['iters']}  loss={record['loss']:.6f}  best={best_step}", flush=True)
        if validation or step == stop or step % s["save_every"] == 0:
            _atomic_save(checkpoint(), out / "last.pth")


if __name__ == "__main__":
    main()
