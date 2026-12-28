"""Surrogate models. Each maps inputs a (B, c_in, *grid) to outputs (B, c_out, *grid).

forward(a, return_features=True) also returns the last-layer features (B, P, F) used for
the effective-rank diagnostic: per-point features for FNO and the transformer, a single
vector per case for DeepONet, PCA-Net and NOMAD.
"""
from __future__ import annotations

from .deeponet import DeepONet
from .fno import FNO
from .nomad import NOMAD
from .pcanet import PCANet
from .transformer import PatchTransformer

REGISTRY = {
    "fno": FNO,
    "transformer": PatchTransformer,
    "deeponet": DeepONet,
    "pcanet": PCANet,
    "nomad": NOMAD,
}
# The models the muP and Depth-muP code is written for.
SUPPORTS_MUP = ("fno", "transformer")


def build_model(mcfg: dict, c_in: int, c_out: int, grid_shape, **extra):
    kwargs = {k: v for k, v in mcfg.items() if k != "name"}
    kwargs.update(extra)
    grid = tuple(int(g) for g in grid_shape)
    return REGISTRY[mcfg["name"]](c_in=int(c_in), c_out=int(c_out), grid_shape=grid, **kwargs)
