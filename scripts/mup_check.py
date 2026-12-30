#!/usr/bin/env python
"""muP coordinate check (Tensor Programs V): do layer outputs keep their size as width grows?

    python scripts/mup_check.py                       # FNO and transformer, widths 16-1024
    python scripts/mup_check.py --task step_adv1d --steps 10 --seeds 3

For each width it takes a few optimiser steps on fixed batches with train.param mup and sp,
at the default learning rate without warm-up, and records with forward hooks, for every
layer, the RMS of its output after the steps and the RMS of the change since initialisation.
Under muP both should stay roughly flat in width; under SP the output layer's change grows.
The slopes of log RMS against log width are fitted over widths from base_width up.
Writes $NW_ROOT/mup_check/<task>.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import csv  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nwidth import paths  # noqa: E402
from nwidth.config import resolve  # noqa: E402
from nwidth.models import build_model  # noqa: E402
from nwidth.param import param_groups  # noqa: E402

WIDTHS = [16, 32, 64, 128, 256, 512, 1024]
DEPTHS = {"fno": 4, "transformer": 6}  # those of the width and muP blocks


def layer_outputs(model, x) -> dict:
    """The output of every module that owns parameters itself, and of the whole model."""
    out, handles = {}, []
    for name, mod in model.named_modules():
        if name and next(mod.parameters(recurse=False), None) is not None:
            handles.append(mod.register_forward_hook(
                lambda m, i, o, name=name: out.__setitem__(name, o.detach().float())))
    with torch.no_grad():
        out["model output"] = model(x).float()
    for h in handles:
        h.remove()
    return out


def _rms(t) -> float:
    return float(t.pow(2).mean().sqrt())


def coordinates(cfg: dict, A, U, steps: int, seed: int) -> dict:
    """{layer: (RMS after the steps, RMS of the change since init)}. A and U: (steps + 1) batches,
    the last one for measuring."""
    tcfg, mcfg = cfg["train"], cfg["model"]

    def build(**over):
        return build_model({**mcfg, **over}, A.shape[2], U.shape[2], tuple(A.shape[3:]))

    torch.manual_seed(seed)
    model = build().to(A.device)
    opt = torch.optim.AdamW(param_groups(model, tcfg, mcfg, build), lr=float(tcfg["lr"]),
                            weight_decay=float(tcfg["weight_decay"]))
    before = layer_outputs(model, A[-1])
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        F.mse_loss(model(A[i]).float(), U[i]).backward()
        if tcfg["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
        opt.step()
    after = layer_outputs(model, A[-1])
    return {k: (_rms(after[k]), _rms(after[k] - before[k])) for k in after}


def check(task, models, widths, A, U, steps: int, seeds: int) -> list[dict]:
    rows = []
    for name in models:
        for param in ("mup", "sp"):
            for w in widths:
                cfg = resolve({"task": task, "model": {"name": name, "width": w, "depth": DEPTHS[name]},
                               "train": {"param": param}})
                runs = [coordinates(cfg, A, U, steps, s) for s in range(seeds)]
                for layer in runs[0]:
                    rms, change = np.mean([r[layer] for r in runs], axis=0)
                    rows.append({"model": name, "param": param, "layer": layer, "width": w,
                                 "rms": float(rms), "change": float(change)})
    return rows


def slopes(rows: list[dict], base_width: int = 32) -> list[dict]:
    """Per model, parametrisation and layer: slopes of log RMS against log width from base_width up."""
    g: dict = {}
    for r in rows:
        if r["width"] >= base_width:
            g.setdefault((r["model"], r["param"], r["layer"]), []).append(r)
    out = []
    for (model, param, layer), rs in g.items():
        x = np.log([r["width"] for r in rs])
        fit = {k: float(np.polyfit(x, np.log([max(r[k], 1e-30) for r in rs]), 1)[0]) for k in ("rms", "change")}
        out.append({"model": model, "param": param, "layer": layer, "rms_slope": fit["rms"],
                    "change_slope": fit["change"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", default="step_adv1d")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args(argv)

    from nwidth.config import component
    from nwidth.datasets import load_task
    from nwidth.train import Normalizer

    data = load_task(component("tasks", args.task))
    n = 32 * (args.steps + 1)
    a, u = data["train_a"][:n], data["train_u"][:n]
    norm = Normalizer.fit(a, u)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    A = torch.from_numpy(norm.a(a)).to(device).reshape(args.steps + 1, 32, *a.shape[1:])
    U = torch.from_numpy(norm.u(u)).to(device).reshape(args.steps + 1, 32, *u.shape[1:])
    rows = check(args.task, list(DEPTHS), WIDTHS, A, U, args.steps, args.seeds)
    out = paths.root() / "mup_check" / f"{args.task}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    s = {(r["model"], r["param"], r["layer"]): r for r in slopes(rows)}
    print(f"slopes against log width (32 to 1024) after {args.steps} steps; 0 = flat")
    print(f"{'model':12s} {'layer':18s} {'muP rms':>9s} {'muP change':>11s} {'SP rms':>9s} {'SP change':>10s}")
    for (model, param, layer), r in s.items():
        if param == "mup":
            q = s[(model, "sp", layer)]
            print(f"{model:12s} {layer:18s} {r['rms_slope']:9.2f} {r['change_slope']:11.2f} "
                  f"{q['rms_slope']:9.2f} {q['change_slope']:10.2f}")
    for model in DEPTHS:
        for param in ("mup", "sp"):
            v = [f"{r['change']:.3g}" for r in rows
                 if (r["model"], r["param"], r["layer"]) == (model, param, "model output")]
            print(f"{model} {param}: change of the model output at widths {WIDTHS}: {' '.join(v)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
