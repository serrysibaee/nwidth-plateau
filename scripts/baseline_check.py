#!/usr/bin/env python
"""Laptop evidence for a change of the rank-r*(D) baseline, embedded in the next predictions file.

    python scripts/baseline_check.py --sweep configs/sweeps/p2_laptop.yaml --runs p2_laptop \
        --old $NW_ROOT/predictions/predictions_2026-12-23_laptop.json --tag laptop

For each task and D of the sweep it recomputes the baseline with the current regressor
candidates (as predict.py does), and on heat1d an exact-feature check: ridge from the
features a_k exp(-kappa (2 pi k)^2 T), each Fourier coefficient of the initial field times
its exact decay. These predict the POD coefficients exactly, so what is left is the error
of linear reconstruction from the D-case POD basis. The wide, shallow models of the
sweep's finished runs are put against the old baseline, the new one and the exact-feature
one. Everything is written to $NW_ROOT/predictions/evidence_<date>_<tag>.json, for
predict.py --evidence. The exact-feature check uses the known solution of the heat
equation, so it is a diagnostic only and never part of the baseline.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

from nwidth import paths  # noqa: E402
from nwidth.datasets import load_task, subsample  # noqa: E402
from nwidth.svd import PROD_POWERS, REGRESSORS, _ridge_loo, flat, r_star  # noqa: E402
from nwidth.train import git_commit  # noqa: E402
from predict import P2_RESTATED, analyse, tasks_from_args  # noqa: E402
from summarize import collect, p2_table  # noqa: E402


def exact_heat_features(task: dict, a) -> np.ndarray:
    """Fourier coefficients of the initial field times exp(-kappa (2 pi k)^2 T), real and imaginary parts."""
    lo, hi = task["kappa"]
    u0 = np.asarray(a[:, 0], dtype=np.float64)
    kap = lo + np.asarray(a[:, 1, 0], dtype=np.float64) * (hi - lo)
    k = np.arange(u0.shape[-1] // 2 + 1)
    c = np.fft.rfft(u0, axis=-1) * np.exp(-kap[:, None] * (2 * np.pi * k[None, :]) ** 2 * task["T"])
    return np.hstack([c.real, c.imag]) / np.sqrt(u0.shape[-1])


def exact_feature_check(task: dict, D: int, seed: int, rmax: int) -> dict:
    data = load_task(task)
    idx = subsample(len(data["train_u"]), D, seed)
    U, Ue = flat(data["train_u"][idx]), flat(data["val_u"])
    _, _, Vt = np.linalg.svd(U, full_matrices=False)
    Phi = Vt[:min(rmax, Vt.shape[0])].T
    C, Ce = U @ Phi, Ue @ Phi
    norm = float((Ue ** 2).sum())
    captured = np.concatenate([[0.0], np.cumsum((Ce ** 2).sum(0))])
    chat = _ridge_loo(exact_heat_features(task, data["train_a"][idx]), C)[1](
        exact_heat_features(task, data["val_a"]))
    miss = np.concatenate([[0.0], np.cumsum(((Ce - chat) ** 2).sum(0))])
    e_proj = (norm - captured) / norm
    e = e_proj + miss / norm
    r = r_star({"e_reg": e})
    return {"r_star": r, "e_reg_at_r_star": float(e[r]), "e_proj_at_r_star": float(e_proj[r]),
            "min_e_reg": float(e[1:].min())}


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sweep", required=True, help="sweep YAML: tasks, task settings and D values")
    ap.add_argument("--runs", required=True, help="the sweep name whose finished runs are compared")
    ap.add_argument("--old", required=True, help="the predictions file the runs were first checked against")
    ap.add_argument("--tag", default="", help="added to the file name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rmax", type=int, default=256)
    ap.add_argument("--mlp-steps", type=int, default=5000)
    args = ap.parse_args(argv)

    old_body = json.loads(Path(args.old).read_text(encoding="utf-8"))
    old_ref = old_body["predictions"]["P2"]["reference_e_reg_at_r_star"]
    baseline, exact = {}, {}
    for task, Ds in tasks_from_args(argparse.Namespace(sweep=args.sweep, tasks=None)):
        res = analyse(task, Ds, args.seed, 0, args.rmax, args.mlp_steps)
        keep = ("D", "regressor", "r_star", "r_star_by_tol", "e_reg_at_r_star", "e_proj_at_r_star",
                "inner_min_e_reg", "min_e_reg_other_regressors_report_only")
        baseline[task["name"]] = [{k: row[k] for k in keep} for row in res["per_D"]]
        if task["name"] == "heat1d":
            exact["heat1d"] = {str(row["D"]): exact_feature_check(task, row["D"], args.seed, args.rmax)
                               for row in res["per_D"]}

    new_ref = {t: {str(x["D"]): x["e_reg_at_r_star"] for x in rows} for t, rows in baseline.items()}
    exact_ref = {t: {D: v["e_reg_at_r_star"] for D, v in d.items()} for t, d in exact.items()}
    runs = collect(args.runs)

    def table(ref):
        return {(r["task"], r["D"], r["model"]): r
                for r in p2_table(runs, {"predictions": {"P2": {**P2_RESTATED, "reference_e_reg_at_r_star": ref}}})}

    t_old, t_new, t_exact = table(old_ref), table(new_ref), table(exact_ref)
    models = []
    for key, r in sorted(t_new.items()):
        o, x = t_old.get(key), t_exact.get(key)
        models.append({"task": r["task"], "D": r["D"], "model": r["model"], "decoder": r["decoder"],
                       "width": r["width"], "depth": r["depth"], "val_err": r["val_err"],
                       "old_reference": o and o["e_reg_at_r_star"], "beats_old_by": o and o["beats_by"],
                       "new_reference": r["e_reg_at_r_star"], "beats_new_by": r["beats_by"],
                       "verdict_new": r["verdict"],
                       "exact_feature_reference": x and x["e_reg_at_r_star"], "beats_exact_by": x and x["beats_by"]})

    control = {}
    for D in sorted({m["D"] for m in models if m["task"] == "heat1d"}):
        ms = [m for m in models if m["task"] == "heat1d" and m["D"] == D]
        top = {k: max(ms, key=lambda m: m[k] or 0.0) for k in ("beats_old_by", "beats_new_by", "beats_exact_by")}
        control[str(D)] = {k: {"model": m["model"], "factor": m[k]} for k, m in top.items()}

    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    body = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
            "sweep": Path(args.sweep).name, "runs": args.runs, "seed": args.seed, "rmax": args.rmax,
            "mlp_steps": args.mlp_steps, "candidates": list(REGRESSORS), "prod_powers": list(PROD_POWERS),
            "old_predictions": {"file": Path(args.old).name, "created": old_body["created"],
                                "sha256": old_body.get("sha256")},
            "baseline": baseline, "exact_feature_check": exact, "models": models,
            "heat1d_control_largest_factor": control}
    text = json.dumps(body, indent=1)
    body["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    out = paths.predictions_dir() / f"evidence_{date}{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps(body, indent=1), encoding="utf-8")

    for t, rows in baseline.items():
        for row in rows:
            ex = exact.get(t, {}).get(str(row["D"]))
            print(f"{t:10s} D = {row['D']:5d}  {row['regressor']:10s}  r* = {row['r_star']:3d}  "
                  f"e_reg(r*) = {row['e_reg_at_r_star']:.3e}  old = {old_ref[t][str(row['D'])]:.3e}"
                  + (f"  exact features: r* = {ex['r_star']}, e_reg(r*) = {ex['e_reg_at_r_star']:.3e}" if ex else ""))
    print(f"\n{'task':10s} {'D':>5s}  {'model':11s} {'val_err':>9s}  {'x old':>7s} {'x new':>7s} {'x exact':>8s}  verdict (new)")
    for m in models:
        f = (lambda v: f"{v:7.3g}" if v is not None else "      -")
        print(f"{m['task']:10s} {m['D']:5d}  {m['model']:11s} {m['val_err']:9.3e}  {f(m['beats_old_by'])} "
              f"{f(m['beats_new_by'])} {f(m['beats_exact_by'])}   {m['verdict_new']}")
    print(f"\nwrote {out}")
    return out


if __name__ == "__main__":
    main()
