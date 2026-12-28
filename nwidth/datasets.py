"""Tasks as arrays: a training pool, a validation set and a test set, cached under $NW_ROOT/data.

Each split has inputs a (N, c_in, *grid) and outputs u (N, c_out, *grid) on a uniform
grid of [0, 1)^d, plus the case parameters mu where the generator knows them. The
validation and test sets are fixed by the task's data_seed; the run seed only picks
which D cases of the training pool a run sees (see `subsample`).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

from . import paths
from .config import REPO

if str(REPO) not in sys.path:  # the top-level data/ package lives next to nwidth/
    sys.path.insert(0, str(REPO))

# Task keys that describe the experiment, not the arrays: they do not change the cache file.
_NOT_DATA = {"D_grid", "expected_decay", "notes"}


def task_hash(task: dict) -> str:
    key = {k: v for k, v in task.items() if k not in _NOT_DATA}
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:10]


def available(task: dict) -> bool:
    """Generated tasks are always available; PDEBench tasks need their files downloaded."""
    if task["kind"] == "generated":
        return True
    from data.pdebench import files_present
    return files_present(task, paths.pdebench_dir())


def load_task(task: dict) -> dict:
    path = paths.data_dir() / f"{task['name']}_{task_hash(task)}.npz"
    if not path.exists():
        if task["kind"] == "generated":
            from data.generate import make_splits
            arrays = make_splits(task)
        elif task["kind"] == "pdebench":
            from data.pdebench import make_splits
            arrays = make_splits(task, paths.pdebench_dir())
        else:
            raise ValueError(f"unknown task kind {task['kind']!r}")
        # Write under a private name, then rename: runs starting together on the
        # server may all try to build the same cache file.
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def subsample(n_pool: int, D: int, seed: int) -> np.ndarray:
    """The D training cases a run uses. For one seed the sets are nested: D = 256 is a subset of D = 1,024."""
    if D > n_pool:
        raise ValueError(f"D = {D} is larger than the training pool ({n_pool} cases)")
    return np.random.default_rng([int(seed), 7919]).permutation(n_pool)[:D]
