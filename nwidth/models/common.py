from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def grid_coords(grid_shape) -> torch.Tensor:
    """Cell-start coordinates of a uniform grid of [0, 1)^d, shape (d, *grid)."""
    axes = [torch.arange(n, dtype=torch.float32) / n for n in grid_shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)


class MLP(nn.Module):
    """n_hidden hidden layers of size `hidden` with GELU, then a linear output layer."""

    def __init__(self, n_in, hidden, n_out, n_hidden, final_act=False):
        super().__init__()
        layers, d = [], n_in
        for _ in range(n_hidden):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, n_out)
        self.final_act = final_act

    def forward(self, x, return_hidden=False):
        h = self.body(x)
        y = self.out(h)
        if self.final_act:
            y = F.gelu(y)
        return (y, h) if return_hidden else y
