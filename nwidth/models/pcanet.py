"""PCA-Net (Bhattacharya et al., 2020): input PCA -> MLP -> output POD basis. Width = MLP hidden size.

Inputs: by default (r_in: null) the MLP sees every principal direction of the training
inputs, up to their numerical rank and at most r_in_max. The projections share one scale
(each input channel has unit total variance on average). Directions are not whitened one
by one, because that would blow up the nearly empty ones. At small D there can be more
input directions than cases, so the loss gets a ridge penalty, ridge * (sum of squares of
the MLP's weight matrices); nwidth.train adds `penalty()` to the loss. Unlike AdamW weight
decay, its strength does not depend on the learning rate or the number of steps.

Outputs: the uncentred rank-r_out POD basis of the training outputs, so every prediction
lies in a fixed r_out-dimensional space: the linear reconstruction of Result 1. The MLP
predicts the coefficients on one shared scale, like the inputs. `setup`
must be called on the (normalised) training arrays before training. If D < r, the unused
basis columns stay zero.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .common import MLP


class PCANet(nn.Module):
    def __init__(self, c_in, c_out, grid_shape, width=128, depth=3, r_in=None, r_out=32, r_in_max=1024,
                 ridge=1e-3):
        super().__init__()
        self.out_shape = (c_out, *grid_shape)
        self.c_in = c_in
        n_in = c_in * math.prod(grid_shape)
        n_out = c_out * math.prod(grid_shape)
        self.r_in = min(n_in, int(r_in_max)) if r_in is None else int(r_in)
        self.r_out = r_out
        self.ridge = float(ridge)
        self.register_buffer("in_mean", torch.zeros(n_in))
        self.register_buffer("in_basis", torch.zeros(n_in, self.r_in))
        self.register_buffer("in_scale", torch.ones(()))
        self.register_buffer("in_rank_used", torch.zeros((), dtype=torch.long))
        self.register_buffer("out_basis", torch.zeros(n_out, r_out))
        self.register_buffer("out_scale", torch.ones(r_out))
        self.register_buffer("rank_used", torch.zeros((), dtype=torch.long))
        self.mlp = MLP(self.r_in, width, r_out, depth)

    def penalty(self):
        """The ridge term added to the training loss."""
        if self.ridge <= 0:
            return None
        return self.ridge * sum((p.float() ** 2).sum() for p in self.mlp.parameters() if p.ndim >= 2)

    @torch.no_grad()
    def setup(self, a, u):
        A = a.reshape(len(a), -1).double()
        m = A.mean(0)
        _, S, Vt = torch.linalg.svd(A - m, full_matrices=False)
        rank = int((S > S[0] * 1e-6).sum()) if S.numel() and S[0] > 0 else 0
        k = min(self.r_in, rank)
        self.in_mean.copy_(m.float())
        self.in_basis.zero_()
        self.in_basis[:, :k] = Vt[:k].T.float()
        self.in_scale.fill_(max(math.sqrt(float((S ** 2).sum()) / len(A) / self.c_in), 1e-8))
        self.in_rank_used.fill_(k)

        U = u.reshape(len(u), -1).double()
        _, S, Vt = torch.linalg.svd(U, full_matrices=False)
        k = min(self.r_out, Vt.shape[0])
        self.out_basis[:, :k] = Vt[:k].T.float()
        # One shared scale, as for the inputs: the target coefficients keep their relative
        # sizes. Whitening only one side (each output coefficient to unit size from inputs
        # that keep their sizes) would need large weights for the small modes, which Adam
        # reaches only slowly.
        self.out_scale.fill_(max(math.sqrt(float((S[:k] ** 2).sum()) / len(U)), 1e-8))
        self.rank_used.fill_(k)

    def forward(self, a, return_features=False):
        z = ((a.flatten(1) - self.in_mean) @ self.in_basis) / self.in_scale
        c, h = self.mlp(z, return_hidden=True)
        out = ((c * self.out_scale) @ self.out_basis.T).reshape(a.shape[0], *self.out_shape)
        return (out, h[:, None, :]) if return_features else out
