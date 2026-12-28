"""Snapshot SVD, the error of rank-r surrogates, and the data-limited rank r*(D).

Definitions (agreed 23 December 2026). The fit set is the D training cases a run sees, and
the evaluation set is the task's validation set, the same set the networks are scored on.

e_proj(r)  relative error of projecting the evaluation cases onto the rank-r POD basis of
           the fit set (the proposal's e_CV(r, D)). The rank-r bases are nested, so this
           curve can only fall as r grows: its argmin is the full rank of the data and it
           cannot define r*(D). It is still the floor for any rank-r linear decoder.
e_reg(r)   relative error, on the evaluation set, of a full rank-r surrogate: the POD basis
           of the fit set, each coefficient predicted from the inputs by a regressor fit on
           the same cases, then reconstructed.
r*(D)      the smallest r >= 1 whose e_reg is within TOL = 2% of its minimum. This
           tolerance is frozen for the predictions; 1% and 5% are reported only as a
           sensitivity check. The exact argmin is not used: a regressor that shrinks
           coefficients it cannot predict towards zero makes the curve flatten instead of
           turning back up, so the argmin moves with noise.

The regressor is picked once for each task and D, never separately for each rank, so
e_reg(r) is the truncation of a single surrogate. Each candidate (k-nearest neighbours,
ridge, ridge with products, an MLP) is run on an 80/20 split of the fit set; the one whose
e_reg curve has the lowest minimum on the 20% wins and is refit on all D cases. Each
candidate tunes its own settings on the cases it is given: k, the ridge penalty and the
power of the products for each coefficient by leave-one-out error, the MLP's number of
steps by early stopping on an internal split.

Ridge with products (added 28 December 2026, after the laptop rerun showed FNO beating the
three-candidate baseline by 12-13x on heat): ridge on the input features and on their
products with each input that is constant in space (a scalar parameter broadcast over the
grid: the diffusivity on heat1d, the speed on step_adv1d), with powers 1 .. P of that
parameter, P in PROD_POWERS. On heat each output mode is its input mode times
exp(-kappa k^2 T), which these products approximate to order P in kappa. The model is
still linear in the input field, so this stays a linear-decoder baseline. Tasks without
such an input (the PDEBench files hold one parameter value each) do not offer it.

Inputs: each channel is standardised, flattened, centred and projected onto every
principal direction of the fit inputs, up to the numerical rank. The projections share a
single scale (each channel then has unit total variance). Directions are not whitened one
by one, because that would blow up the nearly empty ones.

Errors are sum ||u - u_hat||^2 / sum ||u||^2 over the evaluation cases, as in the networks'
val_err. Snapshots are not centred, matching C = E[u (x) u] in the proposal.
"""
from __future__ import annotations

import numpy as np

TOL = 0.02
SENSITIVITY = (0.01, 0.05)
REGRESSORS = ("knn", "ridge", "ridge_prod", "mlp")
KNN_K = (1, 2, 5, 10, 20)
PROD_POWERS = (1, 2, 3)
RIDGE_GRID = np.logspace(-10, 2, 25)  # penalties, relative to the largest squared singular value


def flat(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.reshape(len(x), -1)


def spectrum(u):
    """Singular values of the snapshot matrix, and the relative POD tail sigma_n^2 / sigma_0^2 for n = 0, 1, ..."""
    s = np.linalg.svd(flat(u), compute_uv=False)
    e = s ** 2
    tail = np.concatenate([[1.0], 1.0 - np.cumsum(e) / e.sum()])
    return s, np.clip(tail, 0.0, 1.0)


def input_features(a_fit, a_ev):
    """Every principal direction of the fit inputs, with one shared scale (see the module notes)."""
    a_fit = np.asarray(a_fit, dtype=np.float64)
    a_ev = np.asarray(a_ev, dtype=np.float64)
    axes = (0,) + tuple(range(2, a_fit.ndim))
    m = a_fit.mean(axis=axes, keepdims=True)
    s = a_fit.std(axis=axes, keepdims=True)
    s = np.where(s > 1e-12, s, 1.0)
    F, E = flat((a_fit - m) / s), flat((a_ev - m) / s)
    c = F.mean(0)
    F, E = F - c, E - c
    _, sv, Vt = np.linalg.svd(F, full_matrices=False)
    keep = sv > sv[0] * 1e-8 if sv.size and sv[0] > 0 else np.zeros(len(sv), dtype=bool)
    P = Vt[keep].T
    scale = np.sqrt(F.shape[1] / a_fit.shape[1])  # sqrt(points per channel)
    return F @ P / scale, E @ P / scale


def scalar_channels(a) -> list[int]:
    """Input channels that are constant in space in every case but vary between cases (scalar parameters)."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim < 3 or len(a) < 2:
        return []
    space = tuple(range(2, a.ndim))
    spread = a.std(axis=space).max(axis=0)                 # largest spatial spread of each channel
    size = np.abs(a).max(axis=(0,) + space)
    varies = a.mean(axis=space).std(axis=0) > 1e-12 * np.maximum(size, 1e-300)
    return [c for c in range(a.shape[1]) if spread[c] <= 1e-9 * max(size[c], 1e-300) and varies[c]]


def scalar_inputs(a_fit, a_ev):
    """The scalar-parameter channels as (n, p) arrays, standardised on the fit set."""
    ch = scalar_channels(a_fit)
    space = tuple(range(2, np.ndim(a_fit)))
    S = np.asarray(a_fit, dtype=np.float64)[:, ch].mean(axis=space) if ch else np.zeros((len(a_fit), 0))
    Se = np.asarray(a_ev, dtype=np.float64)[:, ch].mean(axis=space) if ch else np.zeros((len(a_ev), 0))
    m, sd = S.mean(0), S.std(0)
    return (S - m) / sd, (Se - m) / sd


# --- regressors: fit(Z, S, C, seed, **kw) returns predict(Z_new, S_new) -> predicted coefficients.
# Z are the input features, S the standardised scalar inputs (only ridge_prod uses them).

def _ridge_loo(Z, C):
    """Ridge with an intercept. Each coefficient gets its own penalty, chosen by exact
    leave-one-out error. Returns that error for each coefficient and the predictor."""
    n = len(Z)
    mz, mc = Z.mean(0), C.mean(0)
    if Z.shape[1] == 0 or n < 3:
        return (((C - mc) ** 2).sum(0) * (n / max(n - 1, 1)) ** 2,
                lambda Ze: np.broadcast_to(mc, (len(Ze), C.shape[1])).copy())
    Zc, Cc = Z - mz, C - mc
    U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
    U2 = U ** 2
    UtC = U.T @ Cc
    best_err = np.full(C.shape[1], np.inf)
    best_lam = np.full(C.shape[1], RIDGE_GRID[-1] * s[0] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        for lam in RIDGE_GRID * s[0] ** 2:
            f = s ** 2 / (s ** 2 + lam)
            resid = Cc - U @ (f[:, None] * UtC)
            h = U2 @ f + 1.0 / n
            loo = ((resid / (1.0 - h)[:, None]) ** 2).sum(0)
            loo = np.where(np.isfinite(loo), loo, np.inf)
            better = loo < best_err
            best_err[better], best_lam[better] = loo[better], lam
    W = Vt.T @ ((s[:, None] / (s[:, None] ** 2 + best_lam[None, :])) * UtC)
    return best_err, lambda Ze: (Ze - mz) @ W + mc


def _fit_ridge(Z, S, C, seed=0, **_):
    """Ridge on the input features (see _ridge_loo)."""
    predict = _ridge_loo(Z, C)[1]
    return lambda Ze, Se=None: predict(Ze)


def _product_blocks(Z, S, P):
    """Z times each scalar input to the powers 1 .. P."""
    return [Z * S[:, j:j + 1] ** p for j in range(S.shape[1]) for p in range(1, P + 1)]


def _fit_ridge_prod(Z, S, C, seed=0, powers=PROD_POWERS, **_):
    """Ridge on the input features and their products with the scalar inputs (see the module
    notes). Each product block is scaled to the mean squared size of Z. For each coefficient,
    the power P and the penalty are chosen by leave-one-out error."""
    z2 = float((Z ** 2).sum(1).mean()) or 1.0
    fits = []
    for P in powers:
        B = _product_blocks(Z, S, P)
        g = [np.sqrt(z2 / max(float((b ** 2).sum(1).mean()), 1e-300)) for b in B]
        err, pred = _ridge_loo(np.hstack([Z] + [b * gi for b, gi in zip(B, g)]), C)
        fits.append((P, g, err, pred))
    pick = np.argmin(np.stack([f[2] for f in fits]), axis=0)

    def predict(Ze, Se):
        out = np.empty((len(Ze), C.shape[1]))
        for i, (P, g, _, pred) in enumerate(fits):
            cols = pick == i
            if cols.any():
                Fe = np.hstack([Ze] + [b * gi for b, gi in zip(_product_blocks(Ze, Se, P), g)])
                out[:, cols] = pred(Fe)[:, cols]
        return out

    predict.powers = np.asarray(powers)[pick]
    return predict


def _neighbours(F, E, k, exclude_self=False, chunk=2048):
    """Indices of the k nearest rows of F for each row of E, nearest first."""
    k = min(k, len(F) - (1 if exclude_self else 0))
    f2 = (F ** 2).sum(1)
    out = np.empty((len(E), k), dtype=np.int64)
    for i in range(0, len(E), chunk):
        e = E[i:i + chunk]
        d = (e ** 2).sum(1)[:, None] - 2.0 * e @ F.T + f2[None, :]
        if exclude_self:
            d[np.arange(len(e)), np.arange(i, i + len(e))] = np.inf
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(d, part, 1).argsort(1)
        out[i:i + chunk] = np.take_along_axis(part, order, 1)
    return out


def _fit_knn(Z, S, C, seed=0, **_):
    """k-nearest-neighbour mean. Each coefficient gets its own k, chosen by leave-one-out error."""
    ks = [k for k in KNN_K if k <= len(Z) - 1] or [1]
    nb = _neighbours(Z, Z, max(ks), exclude_self=len(Z) > 1)
    acc = np.zeros_like(C)
    errs = []
    for j in range(max(ks)):
        acc += C[nb[:, j]]
        if j + 1 in ks:
            errs.append(((acc / (j + 1) - C) ** 2).sum(0))
    k_of = np.asarray(ks)[np.argmin(np.stack(errs), axis=0)]

    def predict(Ze, Se=None):
        nbe = _neighbours(Z, Ze, max(ks))
        out, acc = np.zeros((len(Ze), C.shape[1])), np.zeros((len(Ze), C.shape[1]))
        for j in range(nbe.shape[1]):
            acc += C[nbe[:, j]]
            cols = k_of == j + 1
            out[:, cols] = acc[:, cols] / (j + 1)
        return out

    return predict


def _fit_mlp(Z, S, C, seed=0, mlp_steps=5000, hidden=256, depth=3, batch=64, lr=1e-3, weight_decay=1e-4,
             every=50, patience=1000, **_):
    """A PCA-Net-style MLP from the input features to all coefficients at once. The loss is the
    reconstruction error (coefficients share one scale). The number of steps is picked by early
    stopping on 20% of the cases, then the MLP is retrained on all of them for that many steps."""
    import torch

    n = len(Z)
    scale = float(np.sqrt((C ** 2).sum(1).mean())) or 1.0
    X = torch.tensor(Z, dtype=torch.float32)
    Y = torch.tensor(C / scale, dtype=torch.float32)

    def build():
        torch.manual_seed(seed)
        layers, d = [], Z.shape[1]
        for _ in range(depth):
            layers += [torch.nn.Linear(d, hidden), torch.nn.GELU()]
            d = hidden
        return torch.nn.Sequential(*layers, torch.nn.Linear(d, C.shape[1]))

    def train(tr, va, steps):
        net = build()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        rng = np.random.default_rng([seed, 3])
        best, best_step = np.inf, steps
        for it in range(1, steps + 1):
            idx = torch.from_numpy(tr[rng.integers(0, len(tr), size=min(batch, len(tr)))])
            loss = ((net(X[idx]) - Y[idx]) ** 2).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if va is not None and it % every == 0:
                with torch.no_grad():
                    v = float(((net(X[va]) - Y[va]) ** 2).sum())
                if v < best:
                    best, best_step = v, it
                elif it - best_step >= patience:
                    break
        return net, best_step

    perm = np.random.default_rng([seed, 2]).permutation(n)
    cut = max(1, int(round(0.8 * n)))
    if n >= 5:
        _, steps = train(perm[:cut], perm[cut:], mlp_steps)
    else:
        steps = mlp_steps
    net, _ = train(np.arange(n), None, steps)

    def predict(Ze, Se=None):
        with torch.no_grad():
            return net(torch.tensor(Ze, dtype=torch.float32)).double().numpy() * scale

    return predict


FITTERS = {"knn": _fit_knn, "ridge": _fit_ridge, "ridge_prod": _fit_ridge_prod, "mlp": _fit_mlp}


def _curves(a_fit, u_fit, a_ev, u_ev, rmax, names, seed, **kw):
    """e_proj(r) and one e_reg(r) per regressor, for r = 0 .. rmax (r = 0 predicts zero)."""
    U, Ue = flat(u_fit), flat(u_ev)
    _, _, Vt = np.linalg.svd(U, full_matrices=False)
    r = min(rmax, Vt.shape[0])
    Phi = Vt[:r].T  # (n, r), orthonormal columns
    C, Ce = U @ Phi, Ue @ Phi
    norm = float((Ue ** 2).sum())
    captured = np.concatenate([[0.0], np.cumsum((Ce ** 2).sum(0))])
    e_proj = (norm - captured) / norm
    Z, Ze = input_features(a_fit, a_ev)
    S, Se = scalar_inputs(a_fit, a_ev)
    e_reg = {}
    for name in names:
        chat = FITTERS[name](Z, S, C, seed=seed, **kw)(Ze, Se)
        # ||u - Phi c_hat||^2 = ||u - Phi c||^2 + ||c - c_hat||^2, as u - Phi c is orthogonal to Phi.
        miss = np.concatenate([[0.0], np.cumsum(((Ce - chat) ** 2).sum(0))])
        e_reg[name] = (norm - captured + miss) / norm
    return e_proj, e_reg


def rank_curves(a_fit, u_fit, a_ev, u_ev, rmax=256, seed=0, candidates=REGRESSORS, inner_frac=0.2,
                all_candidates=True, **kw) -> dict:
    """The curves for one task and D. Fit on (a_fit, u_fit), the D training cases; score on (a_ev, u_ev).

    The regressor is chosen on an inner split of the fit set (see the module notes). With
    all_candidates, the evaluation curves of the other candidates are returned too, under
    e_reg_all, for reporting only: they play no part in the choice or in r*(D). ridge_prod
    is dropped from the candidates when the inputs have no scalar-parameter channel.
    """
    a_fit, u_fit = np.asarray(a_fit), np.asarray(u_fit)
    D = len(u_fit)
    if D < 4:
        raise ValueError("need at least 4 training cases")
    if not scalar_channels(a_fit):
        candidates = tuple(c for c in candidates if c != "ridge_prod")
    perm = np.random.default_rng([seed, 1]).permutation(D)
    n_va = max(1, int(round(inner_frac * D)))
    va, tr = perm[:n_va], perm[n_va:]
    _, inner = _curves(a_fit[tr], u_fit[tr], a_fit[va], u_fit[va], rmax, candidates, seed, **kw)
    inner_min = {k: float(v[1:].min()) for k, v in inner.items()}
    chosen = min(inner_min, key=inner_min.get)
    names = candidates if all_candidates else (chosen,)
    e_proj, e_reg = _curves(a_fit, u_fit, a_ev, u_ev, rmax, names, seed, **kw)
    return {"r": np.arange(len(e_proj)), "e_proj": e_proj, "e_reg": e_reg[chosen], "regressor": chosen,
            "inner_min": inner_min, "e_reg_all": e_reg}


def r_star(curves: dict, tol: float = TOL) -> int:
    """Data-limited rank: the smallest r >= 1 whose e_reg is within tol (relative) of its minimum."""
    e = np.asarray(curves["e_reg"])[1:]
    return int(np.argmax(e <= e.min() * (1.0 + tol) + 1e-12) + 1)


def r_star_sensitivity(curves: dict) -> dict:
    """r*(D) at the frozen tolerance and at the sensitivity-check ones, keyed by tolerance."""
    return {f"{t:g}": r_star(curves, t) for t in sorted({TOL, *SENSITIVITY})}


def r_star_proj_argmin(curves: dict) -> int:
    """The proposal's literal definition, argmin_r e_CV(r, D). Kept to show that it always returns the largest rank."""
    return int(np.argmin(np.asarray(curves["e_proj"])[1:]) + 1)


def loglog_slope(x, y) -> float:
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else float("nan")
