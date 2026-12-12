"""Train a five-frame RGB denoiser from scratch."""
import argparse
import copy
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

import train as shared
from wavemux.data import VideoFolder, stable_seed
from wavemux.evaluation import file_sha256, iter_evaluation_inputs, write_json
from wavemux.infer import tiled_forward
from wavemux.io import load_config, load_paths, read_checkpoint
from wavemux.losses import charbonnier
from wavemux.metrics import psnr
from wavemux.noise import NOISE_CONFIG, degrade_batch
from baselines.sources import MODELS, build

ROOT = Path(__file__).resolve().parent


class _Tiles(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.uses_sigma = getattr(net, "uses_sigma", False)

    def forward(self, clip, *, sigma, **kwargs):
        out = self.net(clip, sigma=sigma) if self.uses_sigma else self.net(clip)
        return {"out": out.float().clamp(0, 1)}


@torch.no_grad()
def validate(net, ds, settings, device):
    model = _Tiles(net).eval()
    scores = []
    for _, clean, noisy in iter_evaluation_inputs(ds, device=device, eta=settings["val_eta"]):
        out = tiled_forward(model, noisy, tile=settings["val_tile"], overlap=settings["val_overlap"])
        scores.append(psnr(out, clean[:, 2]))
        del out, clean, noisy
    return math.fsum(scores) / len(scores)


def update(model, optimizer, scaler, noisy, target, settings, microbatch):
    """Accumulate gradients for exactly one scheduled batch, retrying AMP overflow."""
    weights = list(model.parameters())
    amp = scaler.is_enabled()
    if amp:
        rng = shared.rng_state(noisy.device)
        buffers = [(v, v.clone()) for m in model.modules()
                   if isinstance(m, nn.modules.batchnorm._BatchNorm) for v in m.buffers()]
    for retry in range(17):
        if retry:
            shared.restore_rng_state(rng, noisy.device)
            for dst, saved in buffers:
                dst.copy_(saved)
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for chunk, gt in zip(noisy.split(microbatch), target.split(microbatch), strict=True):
            with torch.autocast(device_type=noisy.device.type, enabled=amp):
                y = model(chunk)
            if y.shape != gt.shape:
                raise ValueError("expected one RGB center frame per clip")
            loss = charbonnier(y.float(), gt, settings["charbonnier_eps"]) * (len(gt) / len(target))
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss, try --fp32-train with a fresh run")
            total += loss.detach().item()
            scaler.scale(loss).backward()
            del loss, y
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(weights, settings["clip"], error_if_nonfinite=not amp)
        if torch.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            return total, norm.item(), retry
        if not amp:
            break
        scaler.update(new_scale=scaler.get_scale() / 2.)
    raise FloatingPointError("gradient overflow after retries")


def train_one(args, variant, settings, root, run):
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.fp32_train
    mc = settings["batch"] if args.microbatch is None else args.microbatch
    if not 1 <= mc <= settings["batch"]:
        raise ValueError("microbatch must be between 1 and batch size")
    shared.seed_everything(args.seed)
    saved = run / "last.pth"
    selected = run / "best.pth"
    if args.resume:
        if not saved.is_file():
            raise FileNotFoundError(f"no last checkpoint at {saved}")
    elif run.exists() and any(run.iterdir()):
        raise FileExistsError(f"choose a new training directory or --resume: {run}")
    steps = settings["iters"]
    stop = steps if args.stop_after is None else args.stop_after
    if not 1 <= stop <= steps:
        raise ValueError("stop-after must be within the configured schedule")
    if any((root / split).resolve() == (root / "test").resolve() for split in ("train", "val")):
        raise ValueError("test data cannot be used to train or select a checkpoint")
    tr = VideoFolder(root, "train", T=5, crop=settings["crop"], train=True,
                     eta=settings["eta_range"], seed=args.noise_seed)
    va = VideoFolder(root, "val", T=5, crop=settings["val_crop"], train=False, eta_val=settings["val_eta"],
                     max_windows=settings["val_windows"], seed=args.noise_seed)
    if {p[0] for p in tr.scenes} & {p[0] for p in va.scenes}:
        raise ValueError("training and validation scenes overlap")
    manifest, _ = shared.training_manifests(tr, va)
    net, source = build(variant, args.sources, args.download)
    config = dict(model=variant, source=source, seed=args.seed,
                  noise_seed=args.noise_seed, data=manifest, noise=NOISE_CONFIG, train=settings,
                  loss="charbonnier", microbatch=mc, amp=amp, smoke=False,
                  torch=str(torch.__version__), device_type=device.type)
    net = net.to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=settings["lr"], betas=settings["betas"], weight_decay=settings["wd"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best, best_step = 0, -math.inf, None
    if args.resume:
        state = read_checkpoint(saved)
        if state["config"] != config:
            raise ValueError("settings, upstream code or data changed since last checkpoint")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        shared.restore_rng_state(state["rng"], device)
        start, best, best_step = state["step"], state["best_psnr"], state["best_step"]
        if not start < stop:
            raise ValueError("the checkpoint has already reached the requested step")
        if state["best_digest"] != (file_sha256(selected) if selected.exists() else None):
            raise ValueError("best checkpoint does not match this run")
        del state
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "settings.json", config)
    sampler = shared.IterationBatchSampler(len(tr), settings["batch"], stop, start, args.seed)
    loader = DataLoader(tr, batch_sampler=sampler, num_workers=args.workers,
                        collate_fn=shared.array_collate, persistent_workers=args.workers > 0,
                        multiprocessing_context="spawn" if args.workers else None,
                        generator=torch.Generator().manual_seed(stable_seed(args.seed, "loader")))
    log = run / "training.jsonl"
    if args.resume and log.exists():
        entries = [r for r in log.read_text().splitlines() if json.loads(r)["step"] <= start]
        log.write_text("".join(r + "\n" for r in entries))
    net.train()
    for i, batch in enumerate(loader, start):
        batch = shared.tensor_batch(batch)
        clean = batch["clean"].to(device).float().div_(255)
        noisy = degrade_batch(clean, batch["eta"], seed=batch["seed"])
        lr = shared.lr_of(i, settings)
        for group in opt.param_groups:
            group["lr"] = lr
        loss, norm, retries = update(net, opt, scaler, noisy, clean[:, 2], settings, mc)
        shared.update_ema(ema, net, settings["ema"])
        step = i + 1
        validate_now = step == steps or step % settings["val_every"] == 0
        record = None
        if step == 1 or step % settings["log_every"] == 0 or step == stop or validate_now:
            record = dict(step=step, lr=lr, loss=loss, grad_norm=norm, amp_retries=retries)
        del clean, noisy, batch
        if validate_now:
            score = validate(ema, va, settings, device)
            record["val_psnr"] = score
            if score > best:
                best, best_step = score, step
                shared._atomic_save(dict(ema=ema.state_dict(), config=config, step=step, val_psnr=best),
                                    selected)
        if record:
            with log.open("a", encoding="utf8") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            print(f"{variant}  {step}/{steps}  loss={loss:.6f}  best={best_step}", flush=True)
        if validate_now or step == stop or step % settings["save_every"] == 0:
            shared._atomic_save(dict(step=step, best_step=best_step, best_psnr=best, config=config,
                                     best_digest=file_sha256(selected) if best_step else None,
                                     model=net.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                                     scaler=scaler.state_dict(), rng=shared.rng_state(device)), saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/wavemux.yaml")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--work", type=Path, default=ROOT / "runs/baselines")
    parser.add_argument("--sources", type=Path, default=ROOT / "third_party")
    parser.add_argument("--download", action="store_true", help="fetch missing source files")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-seed", type=int, default=1234)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--fp32-train", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else 0)
    elif device.type == "cpu":
        torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "2")))
    cfg = load_config(args.config)
    settings = {**shared.TRAIN, **cfg.get("train", {})}
    if settings.keys() - shared.TRAIN.keys() or cfg.get("model", {}).get("T", 5) != 5:
        parser.error("use a five-frame configuration with valid training keys")
    if settings["val_windows"] == "all":
        settings["val_windows"] = None
    counts = ("batch", "crop", "iters", "val_every", "save_every", "log_every")
    if args.workers < 0 or any(type(settings[k]) is not int or settings[k] < 1 for k in counts):
        parser.error("invalid worker count or training schedule")
    tile, overlap = settings["val_tile"], settings["val_overlap"]
    if settings["crop"] % 64 or tile % 64 or overlap % 64 or not 0 <= overlap < tile:
        parser.error("crop, tile and overlap must be multiples of 64 with 0 <= overlap < tile")
    paths = load_paths(args.config, data_root=args.data)
    if "data_root" not in paths:
        parser.error("specify --data or set paths.data_root")
    train_one(args, args.model, settings, Path(paths["data_root"]), args.work / args.model / "train")


if __name__ == "__main__":
    main()
