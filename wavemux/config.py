"""Shared model dimensions and path costs."""
CFG = dict(
    T=5,
    patch={2: 16, 1: 32},  # Both grids use a 64 x 64 image footprint.
    structure=dict(C=32, Ns=6, Cr=16, shift_blocks=2, shift_ratio=0.25),
    full={2: dict(C=36, n_blocks=4), 1: dict(C=24, n_blocks=2)},
    light={2: dict(C=52), 1: dict(C=24), "rho": 0.5},
    skip=dict(alpha=0.1),
    refine=dict(C=16, expand=2),
    router=dict(Ch=192),
    bank=dict(n_bins=3, sigma_lo=0.006, sigma_hi=0.15),
    costs=(0.0, 0.35, 1.0),  # Skip, Light, Full
)
