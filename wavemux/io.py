"""Load model weights, training checkpoints and configuration files."""
import copy
import pickle
import json
from pathlib import Path
import torch

from .config import CFG
from .model import WaveMux


def read_checkpoint(path):
    """Read only tensors and basic types from a local checkpoint."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError("Expected a WaveMux checkpoint containing tensors and basic types.") from exc


def load_model(path, ema=True, device="cpu"):
    state = read_checkpoint(path)
    model = WaveMux(state["cfg"]).eval()
    if state.get("deployed"):
        model.deploy()
    key = "ema" if ema else "model"
    if key not in state:
        raise ValueError(f"missing {key} weights")
    model.load_state_dict(state[key])
    validation = state.get("validation") or {}
    model.default_price = validation.get("lambda") if ema else None
    return model.to(device), model.cfg


def normalize_config_keys(value):
    if isinstance(value, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() else k): normalize_config_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_config_keys(v) for v in value]
    return value


def merge_config(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path):
    """Read YAML or JSON and normalize wavelet levels to integer keys."""
    if path is None:
        return {}
    with open(path, encoding="utf8") as f:
        if str(path).lower().endswith(".json"):
            result = json.load(f)
        else:
            import yaml
            result = yaml.safe_load(f)
    if not isinstance(result, dict) or not set(result).issubset({"model", "train", "description", "paths"}):
        raise ValueError("allowed config sections: model, train, paths and description")
    if any(k in result and not isinstance(result[k], dict) for k in ("model", "train", "paths")):
        raise ValueError("model/train/paths config sections must be mappings")
    result = normalize_config_keys(result)

    def validate_keys(options, schema, parent):
        for key, value in options.items():
            key_path = f"{parent}.{key}"
            if key not in schema:
                raise ValueError(f"unknown configuration key {key_path}")
            if isinstance(schema[key], dict):
                if not isinstance(value, dict):
                    raise ValueError(f"expected a mapping at {key_path}")
                validate_keys(value, schema[key], key_path)

    validate_keys(result.get("model", {}), CFG, "model")
    return result


def canonical_config(value):
    """Normalize configuration values for comparisons across YAML and JSON."""
    if isinstance(value, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() else k): canonical_config(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [canonical_config(v) for v in value]
    return value


def load_paths(path, *, data_root=None, run_dir=None):
    options = load_config(path).get("paths", {})
    base = Path(path).resolve().parent if path else Path.cwd()
    paths = {}
    for key, override in (("data_root", data_root), ("run_dir", run_dir)):
        value = options.get(key) if override is None else override
        if value is not None:
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"invalid path for {key}")
            folder = base if override is None else Path.cwd()
            paths[key] = str((folder / Path(value).expanduser()).resolve())
    return paths
