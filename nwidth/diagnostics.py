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


def _hinge_breaks(x, Y, n_grid=201):
    """For each row y of Y: the break b of the least-squares fit y = c + s * min(x - b, 0), searched
    over n_grid points from x.min() to x.max() (the first best one)."""
    bs = np.linspace(x.min(), x.max(), n_grid)
    Z = np.minimum(x[None, :] - bs[:, None], 0.0)
    Zc = Z - Z.mean(1, keepdims=True)
    szz = (Zc ** 2).sum(1)
    Yc = Y - Y.mean(1, keepdims=True)
    szy = Yc @ Zc.T
    gain = np.where(szz > 1e-12, szy ** 2 / np.where(szz > 1e-12, szz, 1.0), 0.0)
    sse = (Yc ** 2).sum(1, keepdims=True) - gain
    # Breaks inside the first interval fit equally well (one point on the falling line): take the first.
    low = sse.min(1, keepdims=True)
    return bs[np.argmax(sse <= low + 1e-12 + 1e-9 * np.abs(low), axis=1)]


def hinge_plateau(widths, errors) -> float:
    """Fit log E = c + s * min(log w - b, 0), a falling line that turns flat at b. Returns w* = exp(b)."""
    x = np.log(np.asarray(widths, dtype=float))
    y = np.log(np.asarray(errors, dtype=float))
    return float(np.exp(_hinge_breaks(x, y[None, :])[0]))


def hinge_plateau_boot(widths, errors_by_seed, n_boot=1000, rng=None) -> np.ndarray:
    """w* of n_boot bootstrap draws: at each width, the seeds are resampled with replacement."""
    E = np.asarray(errors_by_seed, dtype=float)  # (n_widths, n_seeds)
    rng = np.random.default_rng(0) if rng is None else rng
    idx = rng.integers(0, E.shape[1], size=(n_boot, *E.shape))
    means = np.take_along_axis(np.broadcast_to(E, idx.shape), idx, 2).mean(2)
    x = np.log(np.asarray(widths, dtype=float))
    return np.exp(_hinge_breaks(x, np.log(means)))


def hinge_plateau_ci(widths, errors_by_seed, n_boot=1000, level=0.9, seed=0):
    """w* from the seed means, with a bootstrap interval that resamples seeds at each width."""
    E = np.asarray(errors_by_seed, dtype=float)  # (n_widths, n_seeds)
    est = hinge_plateau(widths, E.mean(1))
    boots = hinge_plateau_boot(widths, E, n_boot, np.random.default_rng(seed))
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
