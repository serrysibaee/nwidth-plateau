import numpy as np

from nwidth.config import component
from nwidth.datasets import load_task, subsample
from nwidth.diagnostics import effective_rank, hinge_plateau, plateau_by_noise
from nwidth.svd import (TOL, input_features, rank_curves, r_star, r_star_proj_argmin, r_star_sensitivity,
                        scalar_channels, spectrum)

FAST = {"mlp_steps": 300}
STEP = {"name": "step_adv1d", "n_x": 128, "pool": 1024, "n_val": 64, "n_test": 32}


def test_exact_low_rank_linear_map():
    """A linear rank-3 map: ridge must recover it, so r* = 3 with almost no error."""
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.standard_normal((50, 3)))[0].T
    a = rng.standard_normal((120, 1, 40))
    M = rng.standard_normal((40, 3))
    u = ((a[:, 0] @ M) @ basis)[:, None]
    s, tail = spectrum(u)
    assert tail[0] == 1.0 and tail[3] < 1e-12
    cur = rank_curves(a[:80], u[:80], a[80:], u[80:], rmax=10, **FAST)
    assert cur["e_proj"][0] == 1.0 and cur["e_proj"][3] < 1e-12
    assert cur["e_reg_all"]["ridge"][3] < 1e-6
    assert r_star(cur) == 3


def test_ridge_with_products_recovers_a_product_map():
    """u = (linear map of the field) x kappa: plain ridge cannot fit it, ridge with products can.
    It is offered only when an input channel is a scalar parameter (constant in space)."""
    rng = np.random.default_rng(2)
    n, nx = 200, 32
    f = rng.standard_normal((n, nx))
    k = rng.uniform(0.0, 1.0, n)
    a = np.stack([f, np.broadcast_to(k[:, None], (n, nx))], axis=1)
    basis = np.linalg.qr(rng.standard_normal((nx, 2)))[0].T
    u = (((f @ rng.standard_normal((nx, 2))) * k[:, None]) @ basis)[:, None]
    assert scalar_channels(a) == [1] and scalar_channels(a[:, :1]) == []
    cur = rank_curves(a[:150], u[:150], a[150:], u[150:], rmax=6, **FAST)
    assert cur["e_reg_all"]["ridge_prod"][2] < 1e-6 < 1e-2 < cur["e_reg_all"]["ridge"][2]
    assert cur["regressor"] == "ridge_prod" and r_star(cur) == 2
    cur = rank_curves(a[:150, :1], u[:150], a[150:, :1], u[150:], rmax=6, **FAST)
    assert "ridge_prod" not in cur["e_reg_all"] and "ridge_prod" not in cur["inner_min"]


def test_projection_is_monotone_so_its_argmin_is_degenerate():
    d = load_task(component("tasks", STEP))
    idx = subsample(1024, 256, 0)
    cur = rank_curves(d["train_a"][idx], d["train_u"][idx], d["val_a"], d["val_u"], **FAST)
    assert np.all(np.diff(cur["e_proj"]) <= 1e-12)
    assert np.all(cur["e_reg"] >= cur["e_proj"] - 1e-12)
    # The proposal's literal rule lands where projection is exact (the full rank of the
    # data, 65 here, as a width-0.5 top-hat has no even Fourier modes): it uses every mode.
    ra = r_star_proj_argmin(cur)
    assert cur["e_proj"][ra] < 1e-10 and ra >= 65
    assert 1 <= r_star(cur) < 20


def test_one_regressor_for_every_rank():
    """e_reg(r) is the truncation of a single surrogate: its excess over e_proj never falls as r grows."""
    d = load_task(component("tasks", STEP))
    idx = subsample(1024, 128, 0)
    cur = rank_curves(d["train_a"][idx], d["train_u"][idx], d["val_a"], d["val_u"], **FAST)
    assert cur["regressor"] in cur["inner_min"]
    assert np.array_equal(cur["e_reg"], cur["e_reg_all"][cur["regressor"]])
    for e in cur["e_reg_all"].values():
        assert np.all(np.diff(e - cur["e_proj"]) >= -1e-12)


def test_tolerances():
    e = np.array([1.0, 0.5, 0.104, 0.1015, 0.1005, 0.1])
    cur = {"e_reg": e}
    assert TOL == 0.02
    assert r_star_sensitivity(cur) == {"0.01": 4, "0.02": 3, "0.05": 2}
    assert r_star(cur) == 3


def test_every_input_direction_and_one_scale():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((30, 2, 16)) * np.array([1.0, 1e-3])[None, :, None]
    Z, Ze = input_features(a[:20], a[20:])
    assert Z.shape == (20, 19)  # every direction up to the rank of 20 centred cases
    # Directions are not whitened one by one: their sizes still fall with the singular values.
    norms = np.linalg.norm(Z, axis=0)
    assert np.all(np.diff(norms) <= 1e-9) and norms[0] / norms[-1] > 1.5
    # Channels are standardised: the tiny second channel counts as much as the first.
    Z1, _ = input_features(a[:20, :1], a[20:, :1])
    assert (Z ** 2).sum() > 1.5 * (Z1 ** 2).sum()


def test_r_star_grows_with_D_on_step_advection():
    d = load_task(component("tasks", {**STEP, "n_x": 64}))
    r = []
    for D in (64, 1024):
        idx = subsample(1024, D, 0)
        r.append(r_star(rank_curves(d["train_a"][idx], d["train_u"][idx], d["val_a"], d["val_u"],
                                    mlp_steps=1000)))
    assert r[1] > r[0]


def test_effective_rank():
    assert abs(effective_rank(np.eye(5)) - 5) < 1e-9
    m = np.diag([1.0, 1.0, 0.0, 0.0])
    assert abs(effective_rank(m) - 2) < 1e-9


def test_plateau_fits():
    w = np.array([16, 32, 64, 128, 256, 512])
    e = np.array([0.4, 0.2, 0.1, 0.1, 0.1, 0.1])
    assert 50 <= hinge_plateau(w, e) <= 80
    E = np.stack([e, e * 1.01, e * 0.99], 1)
    assert plateau_by_noise(w, E) == 64
