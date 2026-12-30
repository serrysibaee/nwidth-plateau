"""Fourier neural operator (Li et al., 2020) for 1D and 2D grids. Width = channels, depth = Fourier layers."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import grid_coords


def _conv1x1(dim, cin, cout):
    return (nn.Conv1d if dim == 1 else nn.Conv2d)(cin, cout, 1)


def _irfft(xf, n):
    """torch.fft.irfft along the last axis, with the same result on CPU and GPU.

    A real signal has a real zero frequency (and Nyquist frequency, for even n). The learned
    complex weights break that. The CPU transform ignores those imaginary parts; cuFFT ignores
    them for small inputs only, and for large ones (batch x width x n) returns something else.
    So they are set to zero here.
    """
    keep = torch.ones(xf.shape[-1], device=xf.device)
    keep[0] = 0.0
    if n % 2 == 0 and xf.shape[-1] == n // 2 + 1:
        keep[-1] = 0.0
    return torch.fft.irfft(torch.complex(xf.real, xf.imag * keep), n=n)


class SpectralConv(nn.Module):
    """Keep the lowest `modes` frequencies per axis and mix channels there.

    Weights are stored as real tensors (cout, cin, blocks, modes..., 2), with dim 0 the
    fan-out and dim 1 the fan-in like nn.Linear, so the muP code can classify them. In
    2D, block 0 holds the non-negative and block 1 the negative first-axis frequencies.
    The FFT always runs in float32, also under bf16 autocast.
    """

    def __init__(self, cin, cout, modes, dim):
        super().__init__()
        self.dim, self.modes = dim, modes
        blocks = 1 if dim == 1 else 2
        shape = (cout, cin, blocks) + (modes,) * dim + (2,)
        # Real and imaginary parts each N(0, 1/(4 cin)): output variance about half the
        # input's, the other half coming from the pointwise path.
        self.weight = nn.Parameter(torch.randn(shape) / (2.0 * math.sqrt(cin)))

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            w = torch.view_as_complex(self.weight.float())
            B = x.shape[0]
            cout = w.shape[0]
            if self.dim == 1:
                n = x.shape[-1]
                m = min(self.modes, n // 2 + 1)
                xf = torch.fft.rfft(x)
                out = torch.zeros(B, cout, xf.shape[-1], dtype=xf.dtype, device=x.device)
                out[..., :m] = torch.einsum("bik,oik->bok", xf[..., :m], w[:, :, 0, :m])
                return _irfft(out, n)
            h, wd = x.shape[-2:]
            m1 = min(self.modes, h // 2)
            m2 = min(self.modes, wd // 2 + 1)
            xf = torch.fft.rfft2(x)
            out = torch.zeros(B, cout, h, wd // 2 + 1, dtype=xf.dtype, device=x.device)
            out[:, :, :m1, :m2] = torch.einsum("bixy,oixy->boxy", xf[:, :, :m1, :m2], w[:, :, 0, :m1, :m2])
            out[:, :, -m1:, :m2] = torch.einsum("bixy,oixy->boxy", xf[:, :, -m1:, :m2], w[:, :, 1, :m1, :m2])
            return _irfft(torch.fft.ifft(out, dim=-2), wd)  # irfft2, one axis at a time


class FNO(nn.Module):
    # Parameters inside the repeated blocks (used by Depth-muP).
    BLOCK_PREFIXES = ("spec.", "pw.")

    def __init__(self, c_in, c_out, grid_shape, width=64, depth=4, modes=16, proj_hidden=128,
                 residual=False, branch_mult=1.0):
        super().__init__()
        self.dim = len(grid_shape)
        self.register_buffer("coords", grid_coords(grid_shape)[None], persistent=False)
        self.lift = _conv1x1(self.dim, c_in + self.dim, width)
        self.spec = nn.ModuleList(SpectralConv(width, width, modes, self.dim) for _ in range(depth))
        self.pw = nn.ModuleList(_conv1x1(self.dim, width, width) for _ in range(depth))
        self.proj1 = _conv1x1(self.dim, width, proj_hidden)
        self.proj2 = _conv1x1(self.dim, proj_hidden, c_out)
        self.residual = residual
        self.branch_mult = branch_mult

    def forward(self, a, return_features=False):
        coords = self.coords.expand(a.shape[0], *self.coords.shape[1:]).to(a.dtype)
        x = self.lift(torch.cat([a, coords], dim=1))
        L = len(self.spec)
        for i, (spec, pw) in enumerate(zip(self.spec, self.pw)):
            y = spec(x) + pw(x)
            if self.residual:
                x = x + self.branch_mult * F.gelu(y)
            else:  # the original FNO: no activation after the last Fourier layer
                x = F.gelu(y) if i < L - 1 else y
        out = self.proj2(F.gelu(self.proj1(x)))
        if return_features:
            return out, x.flatten(2).transpose(1, 2)
        return out
