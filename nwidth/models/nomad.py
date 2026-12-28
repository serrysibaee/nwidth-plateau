"""NOMAD (Seidman et al., 2022): an explicit nonlinear decoder, the reference for Proposition 4.

A branch MLP maps the input to a latent vector of size `latent`; a decoder MLP maps
(latent, x) to u(x). Width = hidden size of both MLPs.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .common import MLP, grid_coords


class NOMAD(nn.Module):
    def __init__(self, c_in, c_out, grid_shape, width=128, depth=3, latent=8):
        super().__init__()
        self.grid = tuple(grid_shape)
        self.dim = len(grid_shape)
        self.c_out = c_out
        self.branch = MLP(c_in * math.prod(grid_shape), width, latent, depth)
        self.decoder = MLP(latent + self.dim, width, c_out, depth)
        pts = grid_coords(grid_shape).reshape(self.dim, -1).T.contiguous()
        self.register_buffer("points", pts, persistent=False)

    def forward(self, a, return_features=False):
        B = a.shape[0]
        beta = self.branch(a.flatten(1))
        P = self.points.shape[0]
        z = torch.cat([beta[:, None, :].expand(B, P, -1),
                       self.points[None].expand(B, P, -1).to(beta.dtype)], dim=-1)
        out = self.decoder(z).transpose(1, 2).reshape(B, self.c_out, *self.grid)
        return (out, beta[:, None, :]) if return_features else out
