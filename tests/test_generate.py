import numpy as np

from data.generate import heat1d, make_splits, step_adv1d, tophat_cells
from nwidth.config import component
from nwidth.datasets import load_task, subsample
from tests.conftest import TINY


def test_heat_matches_exact_fourier_damping():
    rng = np.random.default_rng(0)
    a, u, mu = heat1d(4, rng, n_x=64, kappa=(0.01, 0.02), T=0.1, n_modes=16)
    assert a.shape == (4, 2, 64) and u.shape == (4, 1, 64) and mu.shape == (4, 1)
    f0, fT = np.fft.rfft(a[:, 0]), np.fft.rfft(u[:, 0])
    k = np.arange(1, 17)
    damp = np.exp(-mu[:, :1] * (2 * np.pi * k) ** 2 * 0.1)
    np.testing.assert_allclose(fT[:, 1:17], f0[:, 1:17] * damp, rtol=1e-8, atol=1e-10)
    assert np.all(np.abs(fT[:, 17:]) < 1e-9)  # no energy outside the initial modes


def test_tophat_cell_averages_conserve_mass_and_wrap():
    s = np.array([0.0, 0.3, 0.95, 0.999])
    v = tophat_cells(s, 0.5, 40)
    np.testing.assert_allclose(v.mean(1), 0.5, atol=1e-12)
    assert v.min() >= 0 and v.max() <= 1 + 1e-12
    assert abs(v[2, 0] - 1.0) < 1e-12 and v[2, 20] == 0.0  # [0.95, 1.45) wraps onto [0, 0.45)


def test_step_advection_is_exact_shift():
    rng = np.random.default_rng(1)
    a, u, mu = step_adv1d(8, rng, n_x=64, speed=(0.5, 1.5), T=1.0, step_width=0.5)
    x0, c = mu[:, 0], mu[:, 1]
    np.testing.assert_allclose(a[:, 0], tophat_cells(x0, 0.5, 64))
    np.testing.assert_allclose(u[:, 0], tophat_cells(np.mod(x0 + c, 1.0), 0.5, 64))
    np.testing.assert_allclose(a[:, 1], ((c - 0.5) / 1.0)[:, None] * np.ones(64))


def test_splits_are_cached_and_independent():
    task = component("tasks", {"name": "step_adv1d", **TINY})
    d1 = load_task(task)
    d2 = load_task(task)
    for k in d1:
        np.testing.assert_array_equal(d1[k], d2[k])
    assert d1["train_a"].shape == (256, 2, 64) and d1["val_u"].shape == (32, 1, 64)
    assert not np.allclose(d1["train_mu"][:32], d1["val_mu"])
    np.testing.assert_array_equal(make_splits(task)["test_u"], d1["test_u"])


def test_subsample_is_nested():
    small, big = subsample(1000, 64, 3), subsample(1000, 256, 3)
    np.testing.assert_array_equal(small, big[:64])
    assert len(set(big)) == 256
    assert not np.array_equal(subsample(1000, 64, 4), small)
