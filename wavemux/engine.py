"""Batch patches for dense training and sparse inference."""
import torch


def patchify(x, p):
    """Flatten patches in batch, row, column order."""
    if x.ndim != 4 or p < 1 or any(n % p for n in x.shape[-2:]):
        raise ValueError("patchify requires a 4D tensor with spatial dimensions divisible by p")
    B, C, H, W = x.shape
    return x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).reshape(-1, C, p, p)


def unpatchify(y, B, gh, gw, p):
    C = y.shape[1]
    return y.view(B, gh, gw, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, gh * p, gw * p)


def gates_to_patches(g_sub):
    """Flatten spatial gates in the same order as the patches."""
    return g_sub.permute(0, 2, 3, 1).reshape(-1, g_sub.shape[1])


def sparse_dispatch(routes):
    """Group indices by path while preserving sample order within each subband."""
    levels = list(routes)
    batch, orientations, h, w = routes[levels[0]].shape
    flat = torch.stack(list(routes.values())).transpose(1, 2).reshape(-1, batch, h * w)
    order = flat.flatten(1).argsort(dim=1, stable=True)
    # Transfer counts together to avoid synchronizing once per path.
    counts = torch.stack([(flat == i).sum(-1) for i in range(3)], dim=1).tolist()
    by_level = {level: [] for level in levels}
    for row, (skip, light, full) in enumerate(counts):
        first = sum(skip)
        split = first + sum(light)
        end = split + sum(full)
        by_level[levels[row // orientations]].append(((order[row, first:split], light),
                                                     (order[row, split:end], full)))
    return by_level


def run_paths(light, full, light_in, full_in, skip_p, g_p, k, alpha, groups, sparse,
              *, selection=None):
    """Run each path with the noise-conditioned kernels for its input samples."""
    if sum(groups) != skip_p.shape[0] or len(groups) != alpha.shape[0]:
        raise ValueError("patch groups must match both patch count and number of noise estimates")
    if g_p.shape != (skip_p.shape[0], 3):
        raise ValueError("expected one S/L/F gate per patch")
    if not sparse:
        o_l = light(light_in, k, alpha, groups)
        o_f = full(full_in, k, alpha, groups)
        return (g_p[:, 0, None, None, None] * skip_p +
                g_p[:, 1, None, None, None] * o_l +
                g_p[:, 2, None, None, None] * o_f)
    out = skip_p.clone()
    if selection is None:
        # Standalone calls may have unequal patch counts per sample.
        route = g_p.argmax(1)
        selection = [((route == pid).nonzero(as_tuple=True)[0],
                      [int((r == pid).sum()) for r in route.split(groups)]) for pid in (1, 2)]
    for (idx, selected_groups), net, src in zip(selection, (light, full), (light_in, full_in)):
        if idx.numel():
            out[idx] = net(src[idx], k, alpha, selected_groups)
    return out
