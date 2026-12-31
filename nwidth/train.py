"""Train one surrogate. One config plus one seed is one run:

    python -m nwidth.train --config X --seed S [--set model.width=64 --set data.D=256]

The run folder is $NW_ROOT/runs/<sweep>/<run id> and holds:
  config.yaml   the resolved config (with the seed): enough to repeat the run
  meta.json     git commit, versions, device, parameter count, FLOPs per step
  metrics.csv   loss, train and validation error at every evaluation
  ckpt.pt       while training; a killed run resumes from it
  final.json    final train, validation and test error and effective ranks
  model.pt      final weights and normalisation, the checkpoint of record
  DONE          written last. A run whose DONE exists skips itself.

The seed fixes the D training cases (nested across D), the initialisation and the
batch order. Errors are relative: sum ||f - u||^2 / sum ||u||^2 over a set, in the
original units.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import paths
from .config import REPO, load_yaml, parse_value, resolve, run_id, set_dotted
from .datasets import load_task, subsample
from .diagnostics import effective_rank, feature_matrix
from .models import build_model
from .param import lr_lambda, param_groups

METRIC_FIELDS = ["step", "loss", "train_err", "val_err", "lr", "elapsed_s"]


def git_commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10)
        if h.returncode != 0:
            return "nogit"
        d = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, timeout=10)
        return h.stdout.strip() + ("-dirty" if d.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "nogit"


class Normalizer:
    """Per-channel mean and standard deviation of the training inputs and outputs."""

    def __init__(self, a_mean, a_std, u_mean, u_std):
        self.a_mean, self.a_std, self.u_mean, self.u_std = a_mean, a_std, u_mean, u_std

    @staticmethod
    def _stats(x):
        axes = (0,) + tuple(range(2, x.ndim))
        x = x.astype(np.float64)
        return (x.mean(axis=axes, keepdims=True).astype(np.float32),
                np.maximum(x.std(axis=axes, keepdims=True), 1e-6).astype(np.float32))

    @classmethod
    def fit(cls, a, u):
        return cls(*cls._stats(a), *cls._stats(u))

    def a(self, x):
        return ((x - self.a_mean) / self.a_std).astype(np.float32)

    def u(self, x):
        return ((x - self.u_mean) / self.u_std).astype(np.float32)

    def u_inv(self, x):
        return x * self.u_std + self.u_mean

    def state(self):
        return {k: torch.from_numpy(v) for k, v in vars(self).items()}


def rel_err(pred, true) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    return float(((pred - true) ** 2).sum() / (true ** 2).sum())


@torch.no_grad()
def predict(model, a, device, amp, batch=256, features=False):
    was_training = model.training
    model.eval()
    outs, feats = [], []
    for i in range(0, len(a), batch):
        x = a[i:i + batch].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            if features:
                y, f = model(x, return_features=True)
                feats.append(f.float().cpu())
            else:
                y = model(x)
        outs.append(y.float().cpu())
    model.train(was_training)
    y = torch.cat(outs).numpy()
    return (y, torch.cat(feats).numpy()) if features else y


def flops_per_step(model, xa, xu) -> int:
    """FLOPs of one forward and backward pass, as counted by PyTorch (FFTs are not counted)."""
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc:
        F.mse_loss(model(xa), xu).backward()
    model.zero_grad(set_to_none=True)
    return int(fc.get_total_flops())


def pcanet_floor(model, norm, u) -> float:
    """Smallest error any output of this PCA-Net can reach on u: the Result 1 bound for its basis."""
    k = int(model.rank_used)
    basis = model.out_basis[:, :k].double().cpu().numpy()
    shape = (1,) + u.shape[1:]
    std = np.broadcast_to(norm.u_std, shape).reshape(-1).astype(np.float64)
    mean = np.broadcast_to(norm.u_mean, shape).reshape(-1).astype(np.float64)
    Q, _ = np.linalg.qr(std[:, None] * basis)
    R = u.reshape(len(u), -1).astype(np.float64) - mean
    res = R - (R @ Q) @ Q.T
    return float((res ** 2).sum() / (u.astype(np.float64) ** 2).sum())


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _truncate_metrics(path: Path, step: int):
    """Drop rows written after the checkpoint we resume from."""
    if not path.exists():
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= step]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        w.writeheader()
        w.writerows(rows)


def run(cfg: dict, seed: int, run_dir: Path, stop_after: int | None = None, log=print) -> str:
    tcfg, mcfg = cfg["train"], cfg["model"]
    run_dir.mkdir(parents=True, exist_ok=True)
    device = _device(tcfg["device"])
    amp = tcfg["amp"] == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_compile = bool(tcfg["compile"]) and device.type == "cuda"
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "seed": seed}, f, sort_keys=False)

    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_task(cfg["task"])
    D = int(cfg["data"]["D"])
    idx = subsample(len(data["train_u"]), D, seed)
    if cfg["data"].get("inner_split"):
        # Choosing a setting: train on 80% of the D cases and score on the other 20%, the split that
        # picks the baseline's regressor (svd.rank_curves). The validation and test sets are not used.
        perm = np.random.default_rng([seed, 1]).permutation(D)
        n_va = max(1, int(round(0.2 * D)))
        held, idx = idx[perm[:n_va]], idx[perm[n_va:]]
        D = len(idx)
        data = {**data, **{f"{s}_{x}": data[f"train_{x}"][held] for s in ("val", "test") for x in ("a", "u")}}
    tr_a, tr_u = data["train_a"][idx], data["train_u"][idx]
    norm = Normalizer.fit(tr_a, tr_u)
    A, U = torch.from_numpy(norm.a(tr_a)), torch.from_numpy(norm.u(tr_u))
    VA, TA = torch.from_numpy(norm.a(data["val_a"])), torch.from_numpy(norm.a(data["test_a"]))
    n_ev = min(D, int(tcfg["n_train_eval"]))

    c_in, c_out, grid = tr_a.shape[1], tr_u.shape[1], tr_u.shape[2:]
    extra = {}
    if tcfg.get("depth_mup"):
        if tcfg["param"] != "mup":
            raise ValueError("train.depth_mup needs train.param: mup")
        if mcfg["name"] == "fno" and not mcfg.get("residual"):
            raise ValueError("Depth-muP needs a residual FNO: set model.residual: true")
        extra["branch_mult"] = math.sqrt(tcfg["base_depth"] / mcfg["depth"])

    def build(**over):
        return build_model({**mcfg, **over}, c_in, c_out, grid, **extra)

    model = build()
    if hasattr(model, "setup"):
        model.setup(A, U)
    model.to(device)
    groups = param_groups(model, tcfg, mcfg, build)
    penalty = getattr(model, "penalty", None)
    opt = torch.optim.AdamW(groups, lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    B = min(int(tcfg["batch_size"]), D)
    fps = flops_per_step(model, A[:B].to(device), U[:B].to(device))
    if tcfg["budget"] == "steps":
        steps = int(tcfg["steps"])
    elif tcfg["budget"] == "compute":
        steps = max(1, int(float(tcfg["flops"]) // max(fps, 1)))
    else:
        raise ValueError(f"train.budget must be steps or compute, got {tcfg['budget']!r}")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps, float(tcfg["warmup_frac"])))
    gen = torch.Generator().manual_seed(seed)

    ckpt_path, metrics_path, meta_path = run_dir / "ckpt.pt", run_dir / "metrics.csv", run_dir / "meta.json"
    start = 0
    if ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"].cpu())  # map_location may have moved it to the GPU
        start = int(st["step"])
        _truncate_metrics(metrics_path, start)
        log(f"resumed from step {start}")
    elif metrics_path.exists():
        metrics_path.unlink()

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "git_commit": git_commit(), "torch": torch.__version__, "python": platform.python_version(),
        "host": platform.node(), "n_params": sum(p.numel() for p in model.parameters()),
        "flops_per_step": fps, "steps": steps, "batch_size": B, "starts": []}
    meta["starts"].append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": start,
                           "device": str(device), "amp": amp, "compile": use_compile})
    meta_path.write_text(json.dumps(meta, indent=2))

    def save_ckpt(step):
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "gen": gen.get_state(), "step": step}, ckpt_path)

    fwd = torch.compile(model) if use_compile else model
    model.train()
    t0 = time.time()
    diverged = False
    new_file = not metrics_path.exists()
    with open(metrics_path, "a", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=METRIC_FIELDS)
        if new_file:
            writer.writeheader()
        for step in range(start, steps):
            bi = torch.randint(D, (B,), generator=gen)
            xa, xu = A[bi].to(device, non_blocking=True), U[bi].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                pred = fwd(xa)
            loss = F.mse_loss(pred.float(), xu)
            if penalty is not None:  # PCA-Net's ridge term (logged loss includes it)
                pen = penalty()
                if pen is not None:
                    loss = loss + pen
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            opt.step()
            sched.step()
            s = step + 1
            if not math.isfinite(loss.item()):
                diverged = True
                log(f"loss is {loss.item()} at step {s}: stopping")
                break
            if s % int(tcfg["eval_every"]) == 0 or s == steps:
                tr = rel_err(norm.u_inv(predict(model, A[:n_ev], device, amp)), tr_u[:n_ev])
                va = rel_err(norm.u_inv(predict(model, VA, device, amp)), data["val_u"])
                writer.writerow({"step": s, "loss": f"{loss.item():.6g}", "train_err": f"{tr:.6g}",
                                 "val_err": f"{va:.6g}", "lr": f"{sched.get_last_lr()[0]:.6g}",
                                 "elapsed_s": f"{time.time() - t0:.1f}"})
                mf.flush()
            stopping = stop_after is not None and stop_after <= s < steps
            if s % int(tcfg["ckpt_every"]) == 0 or stopping:
                save_ckpt(s)
            if stopping:
                log(f"stopped at step {s} (--stop-after)")
                return "stopped"

    pred_tr = norm.u_inv(predict(model, A[:n_ev], device, amp))
    pred_va = norm.u_inv(predict(model, VA, device, amp))
    _, feats = predict(model, VA[:512], device, amp, features=True)
    pred_te = norm.u_inv(predict(model, TA, device, amp))
    final = {
        "run_id": run_dir.name, "seed": seed, "D": int(cfg["data"]["D"]), "task": cfg["task"]["name"], "model": mcfg["name"],
        "width": mcfg["width"], "depth": mcfg["depth"], "param": tcfg["param"], "lr": tcfg["lr"],
        "steps": steps, "diverged": diverged, "n_params": meta["n_params"], "flops_per_step": fps,
        "train_err": rel_err(pred_tr, tr_u[:n_ev]), "val_err": rel_err(pred_va, data["val_u"]),
        "test_err": rel_err(pred_te, data["test_u"]),
        "eff_rank_val_pred": effective_rank(pred_va), "eff_rank_val_true": effective_rank(data["val_u"]),
        "eff_rank_features": effective_rank(feature_matrix(feats, seed=seed)),
        "train_seconds": time.time() - t0,
    }
    if mcfg["name"] == "pcanet":
        final["pcanet_val_floor"] = pcanet_floor(model, norm, data["val_u"])
        final["pcanet_rank_used"] = int(model.rank_used)
        final["pcanet_in_rank_used"] = int(model.in_rank_used)
    (run_dir / "final.json").write_text(json.dumps(final, indent=2))
    _atomic_save({"model": model.state_dict(), "norm": norm.state()}, run_dir / "model.pt")
    (run_dir / "DONE").write_text("")
    ckpt_path.unlink(missing_ok=True)
    log(f"done: train {final['train_err']:.4g}  val {final['val_err']:.4g}  test {final['test_err']:.4g}")
    return "done"


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: the config's seed, else 0")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config field, e.g. --set model.width=64")
    ap.add_argument("--run-dir", help="default: $NW_ROOT/runs/<sweep>/<run id>")
    ap.add_argument("--device", help="cpu, cuda, cuda:1 ... (default: train.device)")
    ap.add_argument("--no-amp", action="store_true", help="no bf16 autocast")
    ap.add_argument("--no-compile", action="store_true", help="no torch.compile")
    ap.add_argument("--stop-after", type=int, help="for tests: stop after this many steps, as if killed")
    args = ap.parse_args(argv)

    raw = load_yaml(args.config)
    seed = args.seed if args.seed is not None else int(raw.get("seed", 0))
    raw.pop("seed", None)
    for kv in args.set:
        key, _, value = kv.partition("=")
        set_dotted(raw, key.strip(), parse_value(value))
    if args.no_amp:
        set_dotted(raw, "train.amp", "none")
    if args.no_compile:
        set_dotted(raw, "train.compile", False)
    if args.device:
        set_dotted(raw, "train.device", args.device)
    cfg = resolve(raw)
    rid = run_id(cfg, seed)
    run_dir = Path(args.run_dir) if args.run_dir else paths.runs_dir() / cfg["sweep"] / rid
    if (run_dir / "DONE").exists():
        print(f"skip {rid}: already done")
        return "skipped"
    print(f"run {rid}")
    return run(cfg, seed, run_dir, args.stop_after)


if __name__ == "__main__":
    main()
