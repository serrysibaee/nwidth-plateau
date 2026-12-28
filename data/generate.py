"""Seeded generators for the two tasks whose Kolmogorov n-width decay is known in closed form.

heat1d      u_t = kappa u_xx on the periodic interval [0, 1), solved exactly in Fourier
            space. Smooth random initial data, random diffusivity. Fast (exponential
            or faster) n-width decay.
step_adv1d  u_t + c u_x = 0 on [0, 1), periodic, exact solution: a top-hat (a step up
            and a step down) of fixed width moved by c * T. Random start position and
            speed. Linear n-width decays like n^(-1/2).

Both return a (n, 2, n_x) inputs (the initial field and a constant channel holding the
scalar parameter, scaled to [0, 1]), u (n, 1, n_x) outputs at time T, and mu (n, p) the
scalar parameters. Values on the grid are cell averages over [i/n_x, (i+1)/n_x), so the
step solution depends continuously on its position.
"""
from __future__ import annotations

import inspect

import numpy as np


def heat1d(n, rng, n_x=256, kappa=(0.005, 0.05), T=0.1, n_modes=32, decay=1.5):
    if not 1 <= n_modes < n_x // 2:
        raise ValueError(f"n_modes must be in [1, n_x/2), got {n_modes} with n_x = {n_x}")
    lo, hi = kappa
    k = np.arange(1, n_modes + 1)
    amp = k ** (-float(decay))
    ca = rng.standard_normal((n, n_modes)) * amp
    cb = rng.standard_normal((n, n_modes)) * amp
    kap = rng.uniform(lo, hi, size=n)
    damp = np.exp(-kap[:, None] * (2 * np.pi * k[None, :]) ** 2 * T)

    # Cell averages of cos(2 pi k x) and sin(2 pi k x) over [x_i, x_i + h].
    h = 1.0 / n_x
    x = np.arange(n_x) * h
    w = 2 * np.pi * k[:, None]
    cos_avg = (np.sin(w * (x + h)) - np.sin(w * x)) / (w * h)
    sin_avg = (np.cos(w * x) - np.cos(w * (x + h))) / (w * h)

    u0 = ca @ cos_avg + cb @ sin_avg
    uT = (ca * damp) @ cos_avg + (cb * damp) @ sin_avg
    kap01 = np.broadcast_to(((kap - lo) / (hi - lo))[:, None], (n, n_x))
    a = np.stack([u0, kap01], axis=1)
    return a, uT[:, None], kap[:, None]


def tophat_cells(s, width, n_x):
    """Cell averages of the periodic indicator of [s, s + width) on n_x cells of [0, 1)."""
    s = np.asarray(s, dtype=np.float64)[:, None]
    left = np.arange(n_x)[None, :] / n_x
    right = left + 1.0 / n_x
    total = np.zeros((s.shape[0], n_x))
    for m in (-1.0, 0.0):  # the part that wraps past 1 lands back at the start of [0, 1)
        lo = np.maximum(left, s + m)
        hi = np.minimum(right, s + width + m)
        total += np.clip(hi - lo, 0.0, None)
    return total * n_x


def step_adv1d(n, rng, n_x=256, speed=(0.5, 1.5), T=1.0, step_width=0.5):
    if not 0 < step_width < 1:
        raise ValueError("step_width must be in (0, 1)")
    lo, hi = speed
    x0 = rng.uniform(0.0, 1.0, size=n)
    c = rng.uniform(lo, hi, size=n)
    s = np.mod(x0 + c * T, 1.0)
    u0 = tophat_cells(x0, step_width, n_x)
    uT = tophat_cells(s, step_width, n_x)
    c01 = np.broadcast_to(((c - lo) / (hi - lo))[:, None], (n, n_x))
    a = np.stack([u0, c01], axis=1)
    return a, uT[:, None], np.stack([x0, c], axis=1)


GENERATORS = {"heat1d": heat1d, "step_adv1d": step_adv1d}


def make_splits(task: dict) -> dict:
    """Train pool, validation and test sets, each drawn with its own seed from task['data_seed']."""
    gen = GENERATORS[task["generator"]]
    names = [p for p in inspect.signature(gen).parameters if p not in ("n", "rng")]
    kwargs = {k: task[k] for k in names if k in task}
    out = {}
    sizes = [("train", task["pool"]), ("val", task["n_val"]), ("test", task["n_test"])]
    for i, (split, n) in enumerate(sizes):
        rng = np.random.default_rng([int(task["data_seed"]), i])
        a, u, mu = gen(int(n), rng, **kwargs)
        out[f"{split}_a"] = a.astype(np.float32)
        out[f"{split}_u"] = u.astype(np.float32)
        out[f"{split}_mu"] = mu.astype(np.float32)
    return out
