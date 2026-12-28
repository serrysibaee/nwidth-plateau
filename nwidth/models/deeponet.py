"""DeepONet (Lu et al., 2019): a linear decoder. Width = number of trunk functions p."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .common import MLP, grid_coords


class DeepONet(nn.Module):
    def __init__(self, c_in, c_out, grid_shape, width=64, depth=3, hidden=128, sensor_stride=1):
        super().__init__()
        self.grid = tuple(grid_shape)
        self.dim = len(grid_shape)
        self.c_out, self.p, self.stride = c_out, width, sensor_stride
        n_sensors = c_in * math.prod(math.ceil(g / sensor_stride) for g in grid_shape)
        self.branch = MLP(n_sensors, hidden, width * c_out, depth)
        self.trunk = MLP(self.dim, hidden, width * c_out, depth, final_act=True)
        pts = grid_coords(grid_shape).reshape(self.dim, -1).T.contiguous()  # (P, d)
        self.register_buffer("points", pts, persistent=False)
        self.bias = nn.Parameter(torch.zeros(c_out))

    def forward(self, a, return_features=False):
        s = self.stride
        sensors = a[..., ::s] if self.dim == 1 else a[..., ::s, ::s]
        B = a.shape[0]
        b = self.branch(sensors.flatten(1)).reshape(B, self.c_out, self.p)
        t = self.trunk(self.points.to(a.dtype)).reshape(-1, self.c_out, self.p)
        # Every output lies in the span of the p trunk functions. The 1/sqrt(p) keeps
        # the output scale at initialisation from growing with width.
        out = torch.einsum("bcp,ncp->bcn", b, t) / math.sqrt(self.p) + self.bias[None, :, None]
        out = out.reshape(B, self.c_out, *self.grid)
        return (out, b.reshape(B, 1, -1)) if return_features else out
