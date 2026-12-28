"""Optimizer parameter groups for standard parametrization (SP) and muP.

muP for Adam (Tensor Programs V, Table 3), relative to a base width w0, with m = w / w0:
  input weights, biases, norms   (only the fan-out grows with width)  LR eta
  hidden weights                 (fan-in and fan-out grow)            LR eta / m
  output weights                 (only the fan-in grows)              LR eta / m, zero init
A parameter's role is found as in the `mup` package: build the same model at another
width on the meta device and see which dimensions change. Dim 0 is the fan-out and
dim 1 the fan-in, as in nn.Linear and nn.Conv.

Depth-muP (Tensor Programs VI), with train.depth_mup: residual branches are multiplied
by sqrt(L0 / L) (done in the model through branch_mult) and the LR of the parameters
inside the blocks by sqrt(L0 / L), the Adam rule. Check both with a coordinate check
before the depth sweep.
"""
from __future__ import annotations

import math

import torch

from .models import SUPPORTS_MUP


def mup_roles(model, probe) -> dict[str, str]:
    probe_shapes = {n: p.shape for n, p in probe.named_parameters()}
    roles = {}
    for name, p in model.named_parameters():
        inf = tuple(i for i, (x, y) in enumerate(zip(p.shape, probe_shapes[name])) if x != y)
        if not inf:
            roles[name] = "finite"
        elif len(inf) >= 2:
            roles[name] = "hidden"
        elif p.ndim >= 2 and inf == (1,):
            roles[name] = "output"
        else:
            roles[name] = "input"
    return roles


def param_groups(model, tcfg: dict, mcfg: dict, build) -> list[dict]:
    """`build(**overrides)` must build the same model with some settings changed (used for the probe)."""
    lr = float(tcfg["lr"])
    if tcfg["param"] == "sp":
        return [{"params": list(model.parameters()), "lr": lr, "lr_scale": 1.0, "role": "all"}]
    if tcfg["param"] != "mup":
        raise ValueError(f"train.param must be sp or mup, got {tcfg['param']!r}")
    if mcfg["name"] not in SUPPORTS_MUP:
        raise ValueError(f"muP is implemented for {SUPPORTS_MUP}, not {mcfg['name']!r}")
    width, base = int(mcfg["width"]), int(tcfg["base_width"])
    with torch.device("meta"):
        probe = build(width=2 * width if width == base else base)
    roles = mup_roles(model, probe)
    m = width / base
    depth_scale = math.sqrt(tcfg["base_depth"] / mcfg["depth"]) if tcfg.get("depth_mup") else 1.0
    prefixes = tuple(getattr(model, "BLOCK_PREFIXES", ()))
    buckets: dict[tuple[str, float], list] = {}
    for name, p in model.named_parameters():
        role = roles[name]
        scale = 1.0 / m if role in ("hidden", "output") else 1.0
        if prefixes and name.startswith(prefixes):
            scale *= depth_scale
        if role == "output" and p.ndim >= 2:
            with torch.no_grad():
                p.zero_()
        buckets.setdefault((role, scale), []).append(p)
    return [{"params": ps, "lr": lr * s, "lr_scale": s, "role": r} for (r, s), ps in buckets.items()]


def lr_lambda(total_steps: int, warmup_frac: float):
    """Linear warm-up, then cosine decay to zero."""
    warm = max(1, int(round(warmup_frac * total_steps)))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        progress = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return f
