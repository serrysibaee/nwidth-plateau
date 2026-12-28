"""Diagnostics and analysis: effective rank, plateau width, autoencoder latent sweep."""
from __future__ import annotations

import numpy as np
import torch

from .models.common import MLP
from .svd import flat


def effective_rank(M) -> float:
    """Roy and Vetterli (2007): exp of the entropy of the L1-normalised singular values."""
    s = np.linalg.svd(flat(M), compute_uv=False)
    s = s[s > s.max() * 1e-12] if s.size and s.max() > 0 else s[:0]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def feature_matrix(feats, max_rows=20000, seed=0) -> np.ndarray:
    """Pool last-layer features (N, P, F) into rows (N * P, F), subsampled to at most max_rows."""
    f = np.asarray(feats, dtype=np.float64)
    f = f.reshape(-1, f.shape[-1])
    if len(f) > max_rows:
        f = f[np.random.default_rng(seed).choice(len(f), max_rows, replace=False)]
    return f


def hinge_plateau(widths, errors) -> float:
    """Fit log E = c + s * min(log w - b, 0), a falling line that turns flat at b. Returns w* = exp(b)."""
    x = np.log(np.asarray(widths, dtype=float))
    y = np.log(np.asarray(errors, dtype=float))
    best_sse, best_b = np.inf, x.min()
    for b in np.linspace(x.min(), x.max(), 201):
        z = np.minimum(x - b, 0.0)
        X = np.stack([np.ones_like(z), z], axis=1)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ coef - y) ** 2).sum())
        if sse < best_sse - 1e-12:
            best_sse, best_b = sse, b
    return float(np.exp(best_b))


def hinge_plateau_ci(widths, errors_by_seed, n_boot=1000, level=0.9, seed=0):
    """w* from the seed means, with a bootstrap interval that resamples seeds at each width."""
    E = np.asarray(errors_by_seed, dtype=float)  # (n_widths, n_seeds)
    est = hinge_plateau(widths, E.mean(1))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, E.shape[1], size=E.shape)
        boots.append(hinge_plateau(widths, np.take_along_axis(E, idx, 1).mean(1)))
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return est, float(lo), float(hi)


def plateau_by_noise(widths, errors_by_seed) -> float:
    """Smallest width whose mean error is within one seed standard deviation of the best width's."""
    E = np.asarray(errors_by_seed, dtype=float)
    mean = E.mean(1)
    best = int(np.argmin(mean))
    noise = E[best].std(ddof=1) if E.shape[1] > 1 else 0.0
    return float(np.asarray(widths)[np.argmax(mean <= mean[best] + noise)])


def autoencoder_sweep(u_train, u_val, latents=(1, 2, 4, 8, 16), hidden=256, n_hidden=2,
                      steps=2000, lr=1e-3, batch=64, device="cpu", seed=0) -> dict[int, float]:
    """Validation reconstruction error of an MLP autoencoder for each latent size.

    An empirical stand-in for the nonlinear width (as in Lee and Carlberg, who use a
    convolutional autoencoder).
    """
    X = torch.tensor(flat(u_train), dtype=torch.float32, device=device)
    V = torch.tensor(flat(u_val), dtype=torch.float32, device=device)
    scale = X.std().clamp_min(1e-8)
    X, V = X / scale, V / scale
    out = {}
    for n in latents:
        torch.manual_seed(seed)
        enc = MLP(X.shape[1], hidden, n, n_hidden).to(device)
        dec = MLP(n, hidden, X.shape[1], n_hidden).to(device)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            xb = X[torch.randint(len(X), (min(batch, len(X)),), generator=g).to(device)]
            loss = ((dec(enc(xb)) - xb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[int(n)] = float(((dec(enc(V)) - V) ** 2).sum() / (V ** 2).sum())
    return out
