"""Load naturally sorted RGB windows from split/scene/frame directories."""
import hashlib
import math
import os
import random
import re

import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy")


def stable_seed(seed, *identity):
    """Derive a stable 63-bit seed across processes."""
    text = "\x00".join(str(v) for v in (seed,) + identity)
    return int.from_bytes(hashlib.sha256(text.encode("utf8")).digest()[:8], "little") % (2 ** 63 - 1)


def _natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _list_scenes(root):
    scenes = []
    for scene in sorted(os.listdir(root)):
        directory = os.path.join(root, scene)
        if not os.path.isdir(directory):
            continue
        frames = sorted((f for f in os.listdir(directory) if f.lower().endswith(IMG_EXT)), key=lambda f: (_natural_key(f), f))
        if frames:
            scenes.append((scene, [os.path.join(directory, f) for f in frames]))
    return scenes


def _check_image_depth(image, path):
    """Check source bit depth before Pillow converts RGB samples."""
    high = image.mode.startswith(("I", "F"))
    if image.format == "PNG":
        stream = image.fp
        position = stream.tell()
        try:
            stream.seek(24)
            high |= int.from_bytes(stream.read(1), "big") > 8
        finally:
            stream.seek(position)
    elif image.format == "TIFF":
        depth = image.tag_v2.get(258, (8,))
        high |= any(b > 8 for b in (depth if isinstance(depth, (tuple, list)) else (depth,)))
    if high:
        raise ValueError(f"{path}: high-bit-depth input requires explicit preprocessing to RGB uint8")


def _read_region(path, crop=None, rng=None, reference=None):
    """Read a crop using (source height, source width, top, left)."""
    def bounds(h, w):
        if min(h, w) < 1:
            raise ValueError(f"{path}: empty frame")
        if reference is not None:
            if (h, w) != reference[:2]:
                raise ValueError(f"{path}: frames have different dimensions, expected {reference[:2]}, got {(h, w)}")
            y, x = reference[2:]
        elif crop is None:
            y, x = 0, 0
        else:
            if crop > min(h, w):
                raise ValueError(f"requested crop {crop} exceeds {h}x{w} in {path}")
            y = rng.randint(0, h - crop) if rng is not None else (h - crop) // 2
            x = rng.randint(0, w - crop) if rng is not None else (w - crop) // 2
        return (h, w, y, x), (x, y, x + (crop or w), y + (crop or h))

    if str(path).lower().endswith(".npy"):
        source = np.load(path, allow_pickle=False, mmap_mode="r" if crop else None)
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3:
            raise ValueError(f"{path}: expected uint8 HWC RGB, got dtype={source.dtype}, shape={source.shape}")
        region, (x, y, right, bottom) = bounds(*source.shape[:2])
        # Detach the crop from the read-only mapping.
        a = np.asarray(source[y:bottom, x:right])
        if crop or not a.flags.c_contiguous or not a.flags.writeable:
            a = a.copy(order="C")
    else:
        from PIL import Image
        with Image.open(path) as image:
            _check_image_depth(image, path)
            region, box = bounds(image.height, image.width)
            # Crop before stacking to keep only one full frame in memory.
            selected = image.crop(box) if crop else image
            if selected.mode != "RGB":
                selected = selected.convert("RGB")
            a = np.array(selected, dtype=np.uint8, copy=True)
    return torch.from_numpy(a).permute(2, 0, 1), region


def _load(path):
    """Return a uint8 RGB frame in CHW order."""
    return _read_region(path)[0]


class VideoFolder(Dataset):
    def __init__(self, root, split="train", T=5, crop=384, train=None, stride=1,
                 eta=(0.8, 3.2), eta_val=2.0, max_windows=None, seed=1234):
        self.dir = os.path.join(str(root), split)
        if not os.path.isdir(self.dir):
            raise FileNotFoundError(f"missing split directory {self.dir}")
        if not isinstance(T, int) or T < 1 or T % 2 != 1:
            raise ValueError("T must be a positive odd integer")
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        if crop is not None and (not isinstance(crop, int) or crop < 1):
            raise ValueError("crop must be a positive integer or None")
        if max_windows is not None and max_windows < 1:
            raise ValueError("max_windows must be positive")
        if (len(eta) != 2 or not all(math.isfinite(x) for x in (*eta, eta_val))
                or not (0 <= eta[0] <= eta[1]) or eta_val < 0):
            raise ValueError("noise strengths must be nonnegative and eta range ordered")
        self.T, self.crop, self.eta, self.eta_val, self.seed = T, crop, eta, eta_val, int(seed)
        self.split, self.stride = split, stride
        self.max_windows = max_windows
        self.selection_strategy = "all_complete_windows"
        self.train = (split == "train") if train is None else bool(train)
        self.scenes = _list_scenes(self.dir)
        if not self.scenes:
            raise ValueError(f"no scene subfolders under {self.dir}")
        self.windows = [(si, t) for si, (_, fs) in enumerate(self.scenes)
                        for t in range(0, len(fs) - T + 1, stride)]
        if not self.windows:
            raise ValueError(f"no complete {T}-frame window in {self.dir}")
        if max_windows is not None and len(self.windows) > max_windows:
            ids = np.linspace(0, len(self.windows) - 1, max_windows, dtype=int)
            self.windows = [self.windows[int(i)] for i in ids]
            self.selection_strategy = "evenly_spaced_complete_windows"

    def __len__(self):
        return len(self.windows)

    def describe(self):
        return dict(kind="video_folder", split=self.split, T=self.T, crop=self.crop,
                    stride=self.stride, noise_seed=self.seed, window_count=len(self),
                    scenes=[dict(scene_id=s, frames=len(fs),
                                 frame_names_sha256=hashlib.sha256("\n".join(os.path.basename(f) for f in fs).encode()).hexdigest())
                            for s, fs in self.scenes],
                    selected_windows=[dict(scene_id=self.scenes[si][0], start=t) for si, t in self.windows])

    def __getitem__(self, index):
        # Per-step seeds keep augmentation independent of worker prefetch.
        if isinstance(index, tuple):
            i, augmentation_seed = index
            rng = random.Random(int(augmentation_seed))
        else:
            i, augmentation_seed, rng = int(index), -1, random
        si, t0 = self.windows[int(i)]
        scene, all_files = self.scenes[si]
        files = all_files[t0:t0 + self.T]
        first, region = _read_region(files[0], self.crop, rng if self.train else None)
        clip = first.new_empty((self.T, *first.shape))
        clip[0].copy_(first)
        del first
        for j, path in enumerate(files[1:], 1):
            frame, _ = _read_region(path, self.crop, reference=region)
            clip[j].copy_(frame)
            del frame
        if self.train:
            if rng.random() < .5:
                clip = clip.flip(-1)
            if rng.random() < .5:
                clip = clip.flip(-2)
            if rng.random() < .5:
                clip = clip.transpose(-1, -2)
            if rng.random() < .5:
                clip = clip.flip(0)
            eta = rng.uniform(*self.eta)
            noise_seed = stable_seed(self.seed, "training_noise", rng.randrange(0, 2 ** 63 - 1))
        else:
            eta = self.eta_val
            noise_seed = stable_seed(self.seed, self.split, scene, t0, self.T)
        return dict(clean=clip.contiguous(), eta=torch.tensor(eta, dtype=torch.float32),
                    seed=torch.tensor(noise_seed, dtype=torch.long),
                    augmentation_seed=torch.tensor(augmentation_seed, dtype=torch.long),
                    scene_id=scene, window_start=t0, center_index=t0 + self.T // 2,
                    center_file=os.path.basename(files[self.T // 2]),
                    sample_id=f"{self.split}/{scene}/{t0:06d}", split=self.split)
