"""Pre-LN patch transformer for 1D and 2D grids. Width = d_model, depth = blocks.

The head dimension is fixed (head_dim) and the number of heads grows with width, so the
attention-logit scale does not change with width and needs no muP correction.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import grid_coords


class Block(nn.Module):
    def __init__(self, width, n_heads, mlp_ratio, branch_mult):
        super().__init__()
        self.n_heads = n_heads
        self.mult = branch_mult
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, mlp_ratio * width)
        self.fc2 = nn.Linear(mlp_ratio * width, width)

    def forward(self, x):
        B, T, W = x.shape
        qkv = self.qkv(self.ln1(x)).reshape(B, T, 3, self.n_heads, W // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, W)
        x = x + self.mult * self.proj(y)
        return x + self.mult * self.fc2(F.gelu(self.fc1(self.ln2(x))))


class PatchTransformer(nn.Module):
    BLOCK_PREFIXES = ("blocks.",)

    def __init__(self, c_in, c_out, grid_shape, width=128, depth=6, patch=8, mlp_ratio=4,
                 head_dim=32, branch_mult=1.0):
        super().__init__()
        self.dim = len(grid_shape)
        self.patch = patch
        self.c_out = c_out
        if any(g % patch for g in grid_shape):
            raise ValueError(f"grid {tuple(grid_shape)} is not divisible by patch {patch}")
        self.tokens = tuple(g // patch for g in grid_shape)
        n_heads = max(1, width // head_dim)
        if width % n_heads:
            raise ValueError(f"width {width} is not divisible by {n_heads} heads")
        self.register_buffer("coords", grid_coords(grid_shape)[None], persistent=False)
        self.embed = nn.Linear((c_in + self.dim) * patch ** self.dim, width)
        self.pos = nn.Parameter(torch.randn(1, math.prod(self.tokens), width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, n_heads, mlp_ratio, branch_mult) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, c_out * patch ** self.dim)

    def patchify(self, x):  # (B, C, *grid) -> (B, T, C * p^d)
        B, C, p = x.shape[0], x.shape[1], self.patch
        if self.dim == 1:
            (t,) = self.tokens
            return x.reshape(B, C, t, p).permute(0, 2, 1, 3).reshape(B, t, C * p)
        th, tw = self.tokens
        x = x.reshape(B, C, th, p, tw, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, th * tw, C * p * p)

    def unpatchify(self, y, C):  # (B, T, C * p^d) -> (B, C, *grid)
        B, p = y.shape[0], self.patch
        if self.dim == 1:
            (t,) = self.tokens
            return y.reshape(B, t, C, p).permute(0, 2, 1, 3).reshape(B, C, t * p)
        th, tw = self.tokens
        y = y.reshape(B, th, tw, C, p, p).permute(0, 3, 1, 4, 2, 5)
        return y.reshape(B, C, th * p, tw * p)

    def forward(self, a, return_features=False):
        coords = self.coords.expand(a.shape[0], *self.coords.shape[1:]).to(a.dtype)
        h = self.embed(self.patchify(torch.cat([a, coords], dim=1))) + self.pos
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        out = self.unpatchify(self.head(h), self.c_out)
        return (out, h) if return_features else out
