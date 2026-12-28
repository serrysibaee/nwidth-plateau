#!/usr/bin/env python
"""Freeze the before-training predictions (P1 to P8) from snapshot SVDs.

    python scripts/predict.py --all                          # every task config, its D_grid
    python scripts/predict.py --sweep configs/sweeps/smoke.yaml
    python scripts/predict.py --sweep configs/sweeps/minimum.yaml --evidence <evidence file>

For every task and data size D it computes, on the D training cases a run sees and the
task's validation set, the error curves of rank-r surrogates (nwidth.svd.rank_curves),
the data-limited rank r*(D) at the frozen 2% tolerance (1% and 5% as a sensitivity check)
and the slope of log r*(D) against log D. It writes them, with each prediction's failure
condition, to $NW_ROOT/predictions/predictions_<date>.json. --evidence embeds the laptop
evidence for the latest baseline change (scripts/baseline_check.py). Each task's arrays
are recorded by checksum, so a server can check it has the same data.
An existing file is never overwritten without --force, because predictions are frozen
before the sweeps run. PDEBench tasks whose files are missing are skipped and listed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

from nwidth import paths  # noqa: E402
from nwidth.config import CONFIGS, component, load_yaml  # noqa: E402
from nwidth.datasets import available, load_task, subsample  # noqa: E402
from nwidth.svd import (PROD_POWERS, REGRESSORS, TOL, loglog_slope, r_star, r_star_proj_argmin, r_star_sensitivity,  # noqa: E402
                        rank_curves, spectrum)
from nwidth.train import git_commit  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep import task_spec  # noqa: E402

EXPECTED = {
    "exponential": {"r_star_growth": "log D", "expected_slope": 0.0,
                    "statement": "r*(D) grows like log D, so w*(D) is nearly flat in D"},
    "algebraic_half": {"r_star_growth": "D^(1/2)", "expected_slope": 0.5,
                       "statement": "r*(D) grows like D^(1/2): slope about 0.5 in log-log"},
    "algebraic_fast": {"r_star_growth": "slow algebraic", "expected_slope": None,
                       "statement": "fast algebraic n-width decay: r*(D) grows slowly"},
    "slow_shocks": {"r_star_growth": "algebraic (shocks)", "expected_slope": None,
                    "statement": "shocks slow the n-width decay: r*(D) grows with D"},
    "medium": {"r_star_growth": "algebraic", "expected_slope": None, "statement": "medium n-width decay"},
}
SMOOTH = ("exponential", "algebraic_fast")


def tasks_from_args(args):
    """(task config, D list) pairs."""
    if args.sweep:
        sweep = load_yaml(args.sweep)
        out = {}
        for block in sweep["blocks"]:
            Ds = block.get("grid", {}).get("data.D", "from_task")
            for t in block["tasks"]:
                cfg = component("tasks", task_spec(sweep, block, t))
                ds = cfg["D_grid"] if Ds == "from_task" else (Ds if isinstance(Ds, list) else [Ds])
                prev = out.get(t, (cfg, []))[1]
                out[t] = (cfg, sorted({*prev, *ds}))
        return list(out.values())
    names = args.tasks or sorted(p.stem for p in (CONFIGS / "tasks").glob("*.yaml"))
    return [(component("tasks", n), None) for n in names]


def data_sha256(data: dict) -> str:
    """Checksum of a task's arrays: the same value means the same training pool, validation and test sets."""
    digest = hashlib.sha256()
    for k in sorted(data):
        digest.update(k.encode())
        digest.update(np.ascontiguousarray(data[k]).tobytes())
    return digest.hexdigest()


def verify(path) -> bool:
    """Check that this machine builds the same arrays as the ones a predictions file was made from."""
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    ok = True
    for task, _ in tasks_from_args(argparse.Namespace(sweep=body["sweep"], tasks=None)):
        if task["name"] not in body["tasks"]:
            continue
        want, got = body["tasks"][task["name"]].get("data_sha256"), data_sha256(load_task(task))
        print(f"{task['name']}: {'same data' if got == want else 'DIFFERENT DATA'} ({got[:12]})")
        ok &= got == want
    return ok


def analyse(task: dict, Ds, seed: int, curve_len: int, rmax: int, mlp_steps: int):
    data = load_task(task)
    a, u = data["train_a"], data["train_u"]
    Ds = [int(d) for d in (Ds or task["D_grid"]) if d <= len(u)]
    rows = []
    for D in Ds:
        idx = subsample(len(u), D, seed)  # the same D cases as a run with this seed
        cur = rank_curves(a[idx], u[idx], data["val_a"], data["val_u"], rmax=rmax, seed=seed, mlp_steps=mlp_steps)
        r = r_star(cur)
        n = min(len(cur["r"]), max(curve_len, 4 * r))
        rows.append({
            "D": D, "r_star": r, "r_star_by_tol": r_star_sensitivity(cur), "r_max": int(cur["r"][-1]),
            "regressor": cur["regressor"], "inner_min_e_reg": cur["inner_min"],
            "e_reg_at_r_star": float(cur["e_reg"][r]), "e_proj_at_r_star": float(cur["e_proj"][r]),
            "r_star_proj_argmin": r_star_proj_argmin(cur),
            "e_proj": [float(x) for x in cur["e_proj"][:n]],
            "e_reg": [float(x) for x in cur["e_reg"][:n]],
            "min_e_reg_other_regressors_report_only": {k: float(v[1:].min()) for k, v in cur["e_reg_all"].items()},
        })
    s, tail = spectrum(u[subsample(len(u), max(Ds), seed)])
    return {
        "data_sha256": data_sha256(data),
        "expected_decay": task.get("expected_decay"),
        "expected": EXPECTED.get(task.get("expected_decay"), {}),
        "singular_values": [float(x) for x in s[:64]],
        "pod_tail": [float(x) for x in tail[:65]],
        "per_D": rows,
        "r_star_slope_loglog": loglog_slope([r["D"] for r in rows], [r["r_star"] for r in rows]),
    }


R_STAR_RULE = ("r*(D) is the smallest r within 2% (frozen; 1% and 5% only as a sensitivity check) of the "
               "minimum over r of e_reg(r, D), the validation error of a rank-r surrogate: POD basis of the D "
               "training cases, each coefficient predicted from the inputs by one regressor (k-nearest "
               "neighbours, ridge, ridge on the inputs and their products with each scalar-parameter input "
               "(added 2026-12-28, see baseline_change) or an MLP, picked once for each task and D on an "
               "inner 80/20 split of the D cases, then refit on all of them), then reconstructed "
               "(nwidth.svd.rank_curves)")

# The baseline change of 28 December 2026. Kept word for word in every predictions file written from now on.
BASELINE_CHANGE = {
    "changed_on": "2026-12-28",
    "change": ("A fourth candidate regressor for the rank-r*(D) baseline, ridge_prod: ridge on the input "
               "features and on their products with each input that is constant in space (the diffusivity "
               "kappa on heat1d, the speed on step_adv1d), with that input to the powers 1 .. P, P in "
               "{1, 2, 3}; P and the penalty chosen for each coefficient by leave-one-out error "
               "(nwidth.svd._fit_ridge_prod). It stays linear in the input field, so the baseline is still a "
               "linear-decoder surrogate. The pick among the four candidates is made as before, once for each "
               "task and D on an inner 80/20 split. The 2% tolerance, the restated P2 and its failure lines "
               "are unchanged. PDEBench tasks have no scalar-parameter input (one parameter value per file), "
               "so they keep the three original candidates."),
    "why": ("The laptop rerun of the P2 comparison (sweep p2_laptop: 128-point grid, 2,000 steps, seed 0), "
            "checked against predictions_2026-12-23_laptop.json, violated the heat1d control: FNO beat "
            "e_reg(r*(D), D) by 13x at D = 64 and 12x at D = 512. By the frozen rule the baseline was too weak, "
            "so it is strengthened and r*(D) recomputed before P1 or P2 are read. On heat each output Fourier "
            "coefficient is the input coefficient times exp(-kappa k^2 T), so the products are a low-order "
            "approximation of the exact map."),
    "exact_feature_check": ("A one-off diagnostic, never part of the baseline: ridge from the exact features "
                            "a_k exp(-kappa (2 pi k)^2 T) on heat1d. They predict the POD coefficients exactly, "
                            "so what is left is the error of linear reconstruction from the D-case POD basis. "
                            "If FNO's lead disappears against it, the regressor was the gap; if it stays near "
                            "12x, the gap comes from linear reconstruction itself."),
    "laptop_reading": ("On the p2_laptop data (full numbers under evidence), heat1d: the new baseline picks "
                       "ridge_prod at both D; e_reg(r*) falls from 4.29e-3 to 4.18e-4 at D = 64 (r* 10 -> 12) "
                       "and from 2.35e-4 to 8.70e-6 at D = 512 (r* 13 -> 21). FNO now beats it by 1.26x at "
                       "D = 64 and is 2.3x worse at D = 512, so the control holds. With exact features, "
                       "e_reg(r*) is 3.8e-7 and 5.7e-10: linear reconstruction is not the limit, the regressor "
                       "was. step_adv1d: r* stays 3 at both D; ridge_prod is picked at D = 64 (e_reg(r*) 0.203, "
                       "was 0.193 with kNN), the MLP still at D = 512 (0.0937, unchanged)."),
    "agreed": "with the supervisor on 2026-12-28, before this file was frozen",
}

# P2 as restated on 23 December 2026. Kept word for word in every predictions file written from now on.
P2_RESTATED = {
    "restated_on": "2026-12-23",
    "history": ("Original wording, for every model: 'a wide, shallow model's validation error is within 1.5x of "
                "e_CV(r*(D), D)', failing if 'a wide, shallow FNO or transformer beats e_CV(r*(D), D) by more "
                "than 2x on step advection'. Restated on 2026-12-23, after the laptop small test (24 runs: "
                "128-point grid, 400 steps, seed 0, r*(D) from a k-nearest-neighbour placeholder) showed FNO "
                "beating the rank-r* baseline on step advection, and before that comparison was rerun with the "
                "new r*(D) rule and before any server sweep."),
    "reference": ("e_reg(r*(D), D): the validation error of the rank-r*(D) surrogate defined in r_star_rule. "
                  "e_proj(r*(D), D), the error of projecting onto the rank-r* POD basis, is recorded as the "
                  "floor for any rank-r* linear decoder."),
    "linear_decoder_models": ["deeponet", "pcanet"],
    "nonlinear_models": ["fno", "transformer", "nomad"],
    "wide_shallow_model": ("for each task, model and D: the widest width in the sweep, at the shallowest depth run "
                           "at that width, standard parametrisation and the default learning rate; validation "
                           "error, median over seeds"),
    "statement": ("For linear-decoder models (DeepONet, PCA-Net), a wide, shallow model's validation error is "
                  "within 1.5x of e_reg(r*(D), D) on every task and D."),
    "fails_if": "a wide, shallow DeepONet or PCA-Net beats e_reg(r*(D), D) by more than 2x on any task",
    "control": {
        "task": "heat1d",
        "statement": ("Heat solutions are smooth, so nonlinear reconstruction brings no advantage: no model of any "
                      "kind beats e_reg(r*(D), D) by more than 2x on heat1d."),
        "if_violated": ("the baseline regressor is too weak: strengthen it and recompute r*(D) before reading P1 "
                        "or P2"),
    },
    "nonlinear_rule": {
        "task": "step_adv1d",
        "statement": ("If a wide, shallow FNO or transformer beats e_reg(r*(D), D) by more than 2x on step "
                      "advection, this is read as nonlinear reconstruction (Lanthaler, Molinaro, Hadorn and "
                      "Mishra, ICLR 2023), not as a failure of the theory: P2 is then claimed for linear-decoder "
                      "models only, and the paper says so."),
    },
}


def build_predictions(results: dict) -> dict:
    smooth = [t for t, r in results.items() if r["expected_decay"] in SMOOTH]
    transport = [t for t, r in results.items() if r["expected_decay"] not in SMOOTH]
    return {
        "P1": {"statement": "plateau width w*(D) tracks r*(D)",
               "per_task": {t: {"r_star": {str(x["D"]): x["r_star"] for x in r["per_D"]},
                                "slope_from_data": r["r_star_slope_loglog"],
                                "slope_from_theory": r["expected"].get("expected_slope")}
                            for t, r in results.items()},
               "fails_if": "w*(D) is the same at all D on step advection, or the fitted slope of "
                           "log w* against log D is off from the slope above by more than 2x"},
        "P2": {**P2_RESTATED,
               "reference_e_reg_at_r_star": {t: {str(x["D"]): x["e_reg_at_r_star"] for x in r["per_D"]}
                                             for t, r in results.items()},
               "projection_floor_e_proj_at_r_star": {t: {str(x["D"]): x["e_proj_at_r_star"] for x in r["per_D"]}
                                                     for t, r in results.items()}},
        "P3": {"statement": "past w*, training error keeps falling while validation error stays flat",
               "fails_if": "validation error keeps falling past w* by more than seed noise"},
        "P4": {"statement": "the effective rank of validation predictions saturates near r*(D) as width grows",
               "fails_if": "the effective rank keeps rising with width past w*"},
        "P5": {"statement": "depth gain G(D) <= 1.1 on smooth tasks; G grows with D on transport tasks",
               "max_gain_smooth": 1.1, "smooth_tasks": smooth, "transport_tasks": transport,
               "fails_if": "depth helps equally on heat and advection, or G does not grow with D on advection"},
        "P6": {"statement": "depth saturates at a depth that does not depend on D",
               "fails_if": "the saturating depth grows steadily with D"},
        "P7": {"statement": "under muP the plateau moves by at most one width step", "max_shift_width_steps": 1,
               "fails_if": "muP removes the plateau (then H1 is wrong for that task)"},
        "P8": {"statement": "optional AeroZoo check", "status": "not computed"},
    }


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--all", action="store_true", help="every task in configs/tasks")
    ap.add_argument("--tasks", nargs="*", help="task names (default with --all: every task)")
    ap.add_argument("--sweep", help="take tasks, task settings and D values from this sweep YAML")
    ap.add_argument("--seed", type=int, default=0, help="the subsample and split seed (default 0)")
    ap.add_argument("--tag", default="", help="added to the file name")
    ap.add_argument("--curve-len", type=int, default=64, help="ranks of each curve to store")
    ap.add_argument("--rmax", type=int, default=256, help="largest rank of the curves (default 256)")
    ap.add_argument("--mlp-steps", type=int, default=5000, help="most steps for the MLP regressor (default 5000)")
    ap.add_argument("--evidence", help="evidence file from scripts/baseline_check.py, embedded in full")
    ap.add_argument("--force", action="store_true", help="overwrite an existing predictions file")
    ap.add_argument("--verify", metavar="FILE", help="only check that this machine has the data FILE was made from")
    args = ap.parse_args(argv)
    if args.verify:
        if not verify(args.verify):
            raise SystemExit("the data differ from the ones the predictions were made from")
        return Path(args.verify)
    if not (args.all or args.tasks or args.sweep):
        ap.error("give --all, --tasks, --sweep or --verify")

    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out = paths.predictions_dir() / f"predictions_{date}{'_' + args.tag if args.tag else ''}.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists and predictions are frozen; use --force to replace it")

    results, skipped = {}, []
    for task, Ds in tasks_from_args(args):
        if not available(task):
            skipped.append(task["name"])
            print(f"skip {task['name']}: PDEBench files not found in {paths.pdebench_dir()}")
            continue
        print(f"{task['name']}: computing r*(D)")
        results[task["name"]] = analyse(task, Ds, args.seed, args.curve_len, args.rmax, args.mlp_steps)
        for row in results[task["name"]]["per_D"]:
            tols = ", ".join(f"{k}: {v}" for k, v in row["r_star_by_tol"].items())
            print(f"  D = {row['D']:6d}  {row['regressor']:5s}  r* = {row['r_star']:4d} ({tols})"
                  f"  e_reg(r*) = {row['e_reg_at_r_star']:.3e}  e_proj(r*) = {row['e_proj_at_r_star']:.3e}"
                  f"  argmin e_proj = {row['r_star_proj_argmin']} of {row['r_max']}")
        print(f"  slope of log r* against log D: {results[task['name']]['r_star_slope_loglog']:.2f}")

    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8")) if args.evidence else None
    body = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
            "seed": args.seed, "sweep": args.sweep, "skipped_tasks": skipped,
            "r_star_rule": R_STAR_RULE, "r_star_tolerance": TOL, "candidates": list(REGRESSORS),
            "prod_powers": list(PROD_POWERS), "rmax": args.rmax, "mlp_steps": args.mlp_steps,
            "baseline_change": {**BASELINE_CHANGE, "evidence_file": args.evidence and Path(args.evidence).name,
                                "evidence": evidence},
            "tasks": results, "predictions": build_predictions(results)}
    text = json.dumps(body, indent=1)
    body["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    out.write_text(json.dumps(body, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
