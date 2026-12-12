"""Simulate shot and read noise, sensor artifacts and quantization for sRGB clips."""
import math
import torch

NOISE_CONFIG = dict(
    version="isp_v2",
    iso_range=(100.0, 6400.0),
    shot_std_range=(1.5e-3, 12.0e-3),
    read_std_range=(0.4e-3, 4.0e-3),
    shot_interpretation="std coefficient times sqrt(linear signal)",
    spatial_gaussian_std_range=(0.0, 1.0e-3),
    white_balance_r=(1.5, 2.4), white_balance_b=(1.3, 1.9),
    read_shared_variance_fraction=0.15,
    fpn_gain_std=0.003, fpn_offset_std=0.004, flicker_std=0.01,
    bits=10, p_dead=2e-6, p_hot=2e-6,
)


def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(0) ** (1 / 2.4) - 0.055)


def sample_params(eta=2.0, iso=None, device="cpu", gen=None):
    eta = float(eta)
    if not math.isfinite(eta) or eta < 0:
        raise ValueError("eta must be finite and nonnegative")
    def uniform(bounds):
        return float(torch.empty((), device=device).uniform_(*bounds, generator=gen))
    iso = uniform(NOISE_CONFIG["iso_range"]) if iso is None else float(iso)
    if not math.isfinite(iso) or not 100 <= iso <= 6400:
        raise ValueError("ISO must be between 100 and 6400")
    sigma_s = uniform(NOISE_CONFIG["shot_std_range"])
    sigma_r = uniform(NOISE_CONFIG["read_std_range"])
    sigma_g = uniform(NOISE_CONFIG["spatial_gaussian_std_range"])
    return dict(iso=iso, eta=eta, scale=eta * math.sqrt(iso / 100),
                sigma_s=sigma_s, sigma_r=sigma_r, sigma_g=sigma_g,
                wb_r=uniform(NOISE_CONFIG["white_balance_r"]),
                wb_b=uniform(NOISE_CONFIG["white_balance_b"]),
                beta=NOISE_CONFIG["read_shared_variance_fraction"])


def _validate_clean(clip, ndim):
    if clip.ndim != ndim or clip.shape[-3] != 3 or min(clip.shape) < 1:
        raise ValueError(f"expected nonempty {'B,T,3,H,W' if ndim == 5 else 'T,3,H,W'} RGB clip")
    if not clip.is_floating_point():
        raise ValueError("clean clips must be finite floating tensors in [0,1]")
    low, high = torch.aminmax(clip)
    if not bool((low >= 0) & (high <= 1)):
        raise ValueError("clean clips must be finite and scaled to [0,1]")


def degrade(clip, eta=2.0, iso=None, gen=None, bits=10, p_dead=2e-6,
            p_hot=2e-6, return_params=False):
    """Degrade a (T, 3, H, W) clip and optionally return the sampled parameters."""
    _validate_clean(clip, 4)
    if not isinstance(bits, int) or not 1 <= bits <= 16:
        raise ValueError("bits must be an integer in [1,16]")
    if not 0 <= p_dead <= 1 or not 0 <= p_hot <= 1 or p_dead + p_hot > 1:
        raise ValueError("invalid defect probabilities")
    T, C, H, W = clip.shape
    dev, dtype = clip.device, clip.dtype
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    p = sample_params(eta, iso, dev, gen)
    x = srgb_to_linear(clip.to(work_dtype))
    wb = torch.tensor([p["wb_r"], 1.0, p["wb_b"]], device=dev, dtype=work_dtype).view(1, 3, 1, 1)
    x = x / wb
    def normal(shape):
        return torch.randn(shape, device=dev, dtype=work_dtype, generator=gen)
    # Reuse UHD buffers without changing the random draw order.
    shot = normal(clip.shape).mul_(p["sigma_s"]).mul_(x.clamp_min(0).sqrt())
    n_shared = normal((1, C, H, W)).mul_(p["sigma_r"])
    n_ind = normal(clip.shape).mul_(p["sigma_r"])
    read = math.sqrt(p["beta"]) * n_shared + n_ind.mul_(math.sqrt(1 - p["beta"]))
    del n_shared, n_ind
    residual = shot.add_(read)
    del shot, read
    residual.add_(normal(clip.shape).mul_(p["sigma_g"]))
    y = residual.mul_(p["scale"]).add_(x)
    del residual, x
    y.mul_(1 + normal((1, C, H, W)) * NOISE_CONFIG["fpn_gain_std"] * p["eta"])
    y.add_(normal((1, C, H, W)) * NOISE_CONFIG["fpn_offset_std"] * p["eta"])
    y.mul_(1 + normal((T, 1, 1, 1)) * NOISE_CONFIG["flicker_std"] * p["eta"])
    # Defects remain fixed across frames.
    defect_map = torch.rand((1, 1, H, W), device=dev, generator=gen, dtype=work_dtype)
    y.masked_fill_(defect_map < p_dead, 0.)
    y.masked_fill_(defect_map > 1 - p_hot, 1.)
    del defect_map
    y = linear_to_srgb(y.mul_(wb))
    q = 2 ** bits - 1
    result = y.mul_(q).round_().clamp_(0, q).div_(q).to(dtype)
    if return_params:
        p.update(bits=bits, p_dead=p_dead, p_hot=p_hot)
        return result, p
    return result


def _per_sample(value, count, name):
    v = torch.as_tensor(value).detach().cpu().reshape(-1)
    if v.numel() == 1:
        return [v.item()] * count
    if v.numel() != count:
        raise ValueError(f"{name} must be scalar or have one value per sample ({count})")
    return v.tolist()


def degrade_batch(clean, eta, seed=None, return_params=False):
    """Sample independent clip corruptions. A scalar seed increments with the batch index."""
    _validate_clean(clean, 5)
    n = clean.shape[0]
    etas = _per_sample(eta, n, "eta")
    seeds = None
    if seed is not None:
        seed_tensor = torch.as_tensor(seed).detach().cpu().reshape(-1)
        seeds = ([int(seed_tensor[0]) + b for b in range(n)] if seed_tensor.numel() == 1
                 else [int(s) for s in _per_sample(seed, n, "seed")])
    outs, parameters = [], []
    for b in range(n):
        g = None if seeds is None else torch.Generator(device=clean.device).manual_seed(seeds[b])
        result = degrade(clean[b], eta=etas[b], gen=g, return_params=return_params)
        if return_params:
            output, params = result
            params["seed"] = None if seeds is None else seeds[b]
            outs.append(output)
            parameters.append(params)
        else:
            outs.append(result)
    batch = outs[0].unsqueeze(0) if n == 1 else torch.stack(outs)
    return (batch, parameters) if return_params else batch


def degrade_scene_window(clean, scene_seed, start, *, eta=2., noise_model="isp", sigma=None):
    """Reuse scene parameters and frame seeds so overlapping windows share identical noise."""
    from .data import stable_seed
    _validate_clean(clean, 4)
    if start < 0 or noise_model != "isp" or sigma is not None:
        raise ValueError("requires a nonnegative window start and ISP noise")
    dev = clean.device
    dtype = torch.float64 if clean.dtype == torch.float64 else torch.float32
    def generator(*key):
        return torch.Generator(device=dev).manual_seed(stable_seed(scene_seed, *key))
    def draw(gen, shape=clean.shape[1:]):
        return torch.randn(shape, generator=gen, device=dev, dtype=dtype)

    cfg = NOISE_CONFIG
    out = torch.empty_like(clean)
    g = generator("fixed")
    p = sample_params(eta, device=dev, gen=g)
    wb = clean.new_tensor([p["wb_r"], 1., p["wb_b"]], dtype=dtype)[:, None, None]
    shared = draw(g) * p["sigma_r"] * math.sqrt(p["beta"])
    gain = 1 + draw(g) * cfg["fpn_gain_std"] * eta
    offset = draw(g) * cfg["fpn_offset_std"] * eta
    defect = torch.rand((1, *clean.shape[-2:]), device=dev, dtype=dtype, generator=g)
    q = 2 ** cfg["bits"] - 1
    for i, frame in enumerate(clean):
        g = generator("frame", start + i)
        x = srgb_to_linear(frame.to(dtype)) / wb
        shot = draw(g) * p["sigma_s"] * x.clamp_min(0).sqrt()
        read = shared + draw(g) * p["sigma_r"] * math.sqrt(1 - p["beta"])
        y = x + p["scale"] * (shot + read + draw(g) * p["sigma_g"])
        y = (y * gain + offset) * (1 + draw(g, ()) * cfg["flicker_std"] * eta)
        y = torch.where(defect < cfg["p_dead"], 0., y)
        y = torch.where(defect > 1 - cfg["p_hot"], 1., y)
        out[i] = (linear_to_srgb(y * wb) * q).round().clamp(0, q) / q
    return out
