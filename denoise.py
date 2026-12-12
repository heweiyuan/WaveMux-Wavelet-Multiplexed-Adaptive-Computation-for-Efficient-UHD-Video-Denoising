"""Denoise a video or RGB sequence and save PNGs by center-frame index."""
import argparse
from collections import deque
from contextlib import closing
import math
from pathlib import Path

from PIL import Image
import torch

from wavemux.data import IMG_EXT, _load, _natural_key
from wavemux.infer import tiled_forward
from wavemux.io import load_model


def frames(path):
    """Yield frame IDs and native-resolution CHW uint8 images in order."""
    if path.is_dir():
        files = sorted((p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT),
                       key=lambda p: (_natural_key(p.name), p.name))
        for file in files:
            yield file.name, _load(file)
        return
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install opencv-python-headless for video decoding, or supply RGB frames.") from exc
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot decode {path}")
        n = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yield str(n), torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
            n += 1
    finally:
        cap.release()


def windows(stream, length, edges):
    """Stream temporal windows with optional edge replication."""
    if edges not in ("valid", "replicate") or length < 1 or length % 2 == 0:
        raise ValueError("invalid boundary policy or temporal window")
    queue = deque(maxlen=length)
    radius = length // 2
    shape = None
    for i, (name, x) in enumerate(stream):
        if shape is None:
            shape = x.shape
            if edges == "replicate":
                queue.extend([(i, name, x)] * radius)
        if x.shape != shape:
            raise ValueError(f"{name}: mixed resolutions in a single input sequence")
        queue.append((i, name, x))
        if len(queue) == length:
            yield queue[radius][:2], torch.stack([r[2] for r in queue])
    if not queue:
        raise ValueError("no input frames were decoded")
    if edges == "valid" and len(queue) < length:
        raise ValueError(f"valid mode needs at least {length} frames")
    if edges == "replicate":
        for _ in range(radius):
            queue.append(queue[-1])
            if len(queue) == length:
                yield queue[radius][:2], torch.stack([r[2] for r in queue])


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--weights", choices=("ema", "model"), default="ema")
    p.add_argument("--lam", type=float, help="override the routing price stored with the EMA")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--edges", choices=("valid", "replicate"), default="valid")
    p.add_argument("--fp16", action="store_true", help="use CUDA autocast for inference")
    a = p.parse_args(argv)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error("choose an empty or new output folder")
    if a.fp16 and torch.device(a.device).type != "cuda":
        p.error("--fp16 needs a CUDA device")
    if a.threads < 1:
        p.error("--threads must be positive")
    torch.set_num_threads(a.threads)
    model, _ = load_model(a.ckpt, ema=(a.weights == "ema"), device=a.device)
    model.deploy()
    lam = model.default_price if a.lam is None else a.lam
    if lam is None:
        p.error("these weights have no validation price, use --lam to set one")
    if not math.isfinite(lam):
        p.error("price must be finite")
    a.out.mkdir(parents=True, exist_ok=True)
    count = 0
    with closing(frames(a.input)) as src:
        for (index, name), stack in windows(src, model.T, a.edges):
            clip = stack[None].to(a.device, dtype=torch.float32).div_(255)
            with torch.autocast("cuda", dtype=torch.float16, enabled=a.fp16):
                out = tiled_forward(model, clip, lam, a.tile, a.overlap)
            if not torch.isfinite(out).all():
                raise FloatingPointError(f"nonfinite output for center {index}")
            pixels = out[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            filename = f"{index:06d}.png"
            Image.fromarray(pixels).save(a.out / filename)
            count += 1
            del clip, out, pixels, stack
    print(f"Saved {count} frames to {a.out}")


if __name__ == "__main__":
    main()
