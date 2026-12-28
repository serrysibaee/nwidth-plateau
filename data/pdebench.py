"""Loaders for the PDEBench HDF5 files (Takamoto et al., NeurIPS 2022 Datasets and Benchmarks).

Download the files from the DaRUS repository linked from the PDEBench GitHub page into
$NW_ROOT/pdebench/. Each loader returns inputs a (N, c_in, *grid) and outputs
u (N, 1, *grid): the field at t = 0 and at time index t_index for the time-dependent
tasks, the coefficient field and the pressure for Darcy.

NOT YET CHECKED AGAINST THE REAL FILES (none were downloaded when this was written).
The file names and HDF5 keys follow the PDEBench release:
  1D advection / Burgers   "tensor" (N, nt, nx)
  2D Darcy                 "nu" (N, H, W) coefficient, "tensor" (N, 1, H, W) solution
  2D shallow water         one group per case, each with "data" (nt, H, W, 1)
Check them with h5py on first use.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FILES = {
    "advection1d": "1D_Advection_Sols_beta{param}.hdf5",
    "burgers1d": "1D_Burgers_Sols_Nu{param}.hdf5",
    "darcy2d": "2D_DarcyFlow_beta{param}_Train.hdf5",
    "swe2d": "2D_rdb_NA_NA.h5",
}


def _paths(task: dict, root: Path) -> list[Path]:
    pattern = FILES[task["pde"]]
    params = task.get("params", [None])
    return [root / pattern.format(param=p) for p in params]


def files_present(task: dict, root: Path) -> bool:
    return all(p.exists() for p in _paths(task, root))


def _time_index(t_index: int, nt: int) -> int:
    return t_index + nt if t_index < 0 else t_index


def _read(path: Path, task: dict, n_max: int):
    import h5py

    s = int(task.get("stride", 1))
    pde = task["pde"]
    with h5py.File(path, "r") as f:
        if pde in ("advection1d", "burgers1d"):
            d = f["tensor"]
            n = min(n_max, d.shape[0])
            t = _time_index(int(task.get("t_index", -1)), d.shape[1])
            a = d[:n, 0, ::s]
            u = d[:n, t, ::s]
            return a[:, None], u[:, None]
        if pde == "darcy2d":
            n = min(n_max, f["nu"].shape[0])
            a = f["nu"][:n, ::s, ::s]
            u = f["tensor"][:n, 0, ::s, ::s]
            return a[:, None], u[:, None]
        if pde == "swe2d":
            keys = sorted(f.keys())[:n_max]
            t = int(task.get("t_index", -1))
            a, u = [], []
            for k in keys:
                d = f[k]["data"]
                a.append(d[0, ::s, ::s, 0])
                u.append(d[_time_index(t, d.shape[0]), ::s, ::s, 0])
            return np.stack(a)[:, None], np.stack(u)[:, None]
    raise ValueError(f"unknown PDEBench task {pde!r}")


def make_splits(task: dict, root: Path) -> dict:
    paths = _paths(task, root)
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"PDEBench files missing: {missing}")
    need = int(task["pool"]) + int(task["n_val"]) + int(task["n_test"])
    params = task.get("params", [None])
    a_all, u_all, mu_all = [], [], []
    for p, path in zip(params, paths):
        a, u = _read(path, task, need)
        if len(params) > 1:  # several files, one parameter each: add it as a constant channel
            const = np.full((a.shape[0], 1) + a.shape[2:], np.log(float(p)), dtype=a.dtype)
            a = np.concatenate([a, const], axis=1)
        a_all.append(a)
        u_all.append(u)
        mu_all.append(np.full((a.shape[0], 1), float(p) if p is not None else np.nan))
    a, u, mu = (np.concatenate(x) for x in (a_all, u_all, mu_all))
    if len(a) < need:
        raise ValueError(f"{task['name']}: {len(a)} cases found, {need} needed (pool + n_val + n_test)")
    perm = np.random.default_rng(int(task["data_seed"])).permutation(len(a))[:need]
    cuts = np.cumsum([0, task["pool"], task["n_val"], task["n_test"]])
    out = {}
    for i, split in enumerate(("train", "val", "test")):
        idx = perm[cuts[i]:cuts[i + 1]]
        out[f"{split}_a"] = a[idx].astype(np.float32)
        out[f"{split}_u"] = u[idx].astype(np.float32)
        out[f"{split}_mu"] = mu[idx].astype(np.float32)
    return out
