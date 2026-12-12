"""Verify the upstream files before loading an architecture."""
import hashlib
import importlib
import json
from pathlib import Path
from urllib.request import urlopen


MODELS = {
    "fastdvdnet": ("fastdvdnet-master", "fastdvdnet"),
    "bsvd32": ("BSVD-main", "bsvd"),
    "bsvd64": ("BSVD-main", "bsvd"),
    "shift_s": ("Shift-Net-main", "shift"),
    "shift_plus": ("Shift-Net-main", "shift"),
    "aswin": ("ASwin-Video-Denoising-main", "aswin"),
    "rvrt": ("RVRT-main", "rvrt"),
    "rvideformer_l": ("RViDeformer-main", "rvideformer"),
}


def catalog():
    return json.loads(Path(__file__).with_name("sources.lock.json").read_text(encoding="utf8"))


def build(variant, folder, download=False):
    subdir, adapter = MODELS[variant]
    row = catalog()[variant]
    root = Path(folder).resolve() / subdir
    for name, digest in row["files"].items():
        path = root / name
        if not path.resolve().is_relative_to(root.parent):
            raise ValueError(f"invalid source path: {path}")
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"missing {path}, add --download to fetch the source")
            url = f"https://raw.githubusercontent.com/{row['repo']}/{row['commit']}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read(8 * 1024**2)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"source digest mismatch for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source digest mismatch for {path}")
    module = importlib.import_module(f"baselines.adapters.{adapter}")
    if not set(module.source_files(variant)).issubset(row["files"]):
        raise RuntimeError("source inventory and adapter disagree")
    return module.build(variant, root), row
