#!/usr/bin/env python
"""Freeze the before-training predictions (P1 to P8) from snapshot SVDs.

    python scripts/predict.py --all                          # every task config, its D_grid
    python scripts/predict.py --sweep configs/sweeps/smoke.yaml
    python scripts/predict.py --sweep configs/sweeps/minimum.yaml --evidence <evidence file>
    python scripts/predict.py --from predictions/<earlier file> --tag <tag>   # same r*, current rules

For every task and data size D it computes, on the D training cases a run sees and the
task's validation set, the error curves of rank-r surrogates (nwidth.svd.rank_curves),
the data-limited rank r*(D) at the frozen 2% tolerance (1% and 5% as a sensitivity check)
and the slope of log r*(D) against log D. It writes them, with each prediction's failure
condition, to $NW_ROOT/predictions/predictions_<date>.json. --evidence embeds the laptop
evidence for the latest baseline change (scripts/baseline_check.py). Each task's arrays
are recorded by checksum, so a server can check it has the same data.
An existing file is never overwritten without --force, because predictions are frozen
before the sweeps run. PDEBench tasks whose files are missing are skipped and listed.
--from takes the r*(D) results of an earlier frozen file (its checksum is checked first and
recorded) and writes them again with the rules as they are now: a rule change without
recomputing r*.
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
from sweep import _values, grids, resolve_blocks, task_spec  # noqa: E402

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
        for block in resolve_blocks(sweep):
            for t in block["tasks"]:
                cfg = component("tasks", task_spec(sweep, block, t))
                for grid in grids(block):
                    ds = _values("data.D", grid.get("data.D", "from_task"), cfg)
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


# Agreed with the supervisor on 2026-12-28 and 2026-12-30, before stage 1 and before any server result.
# Kept word for word in every predictions file written from now on. nwidth/analysis.py and
# scripts/analyse.py carry them out.
TRAINING_LENGTH = {
    "agreed_on": ("2026-12-28 (the check), 2026-12-30 (muP and depth blocks, verdict stage, P7 at matched steps; "
                  "later the same day: a doubling covers every width or depth)"),
    "rule": ("For each task and model, the widest width (1,024) at the largest D is run again with twice the "
             "steps (10,000 instead of 5,000), 3 seeds: the steps_check blocks. If the median validation error "
             "over seeds improves by less than 5% against the 5,000-step runs at the same point, nothing is "
             "doubled for that task and model. If it improves by 5% or more, the whole task and model is run "
             "again with twice the steps: every grid width at every D, so that each curve has a single step "
             "count. At most one doubling. The learning-rate schedule "
             "(warm-up, then cosine to zero) is stretched to the new length, so a doubled run is a new run, not "
             "a continuation."),
    "blocks": {
        "width": "FNO, transformer, DeepONet and PCA-Net on heat1d and step_adv1d, each checked on its own "
                 "(block steps_check, stage 1).",
        "muP": ("FNO and the transformer on step_adv1d under muP, checked on their own, apart from the standard "
                "parametrisation (block steps_check_mup, stage 1)."),
        "depth": ("FNO and the transformer on heat1d and step_adv1d: the deepest depth (32) at the largest D, at "
                  "the depth-block width (block steps_check_depth, stage 2). If it improves by 5% or more, every "
                  "depth is doubled, at every D. The saturating depth that P5 and P6 read is fitted again on the results "
                  "after any doubling, because the extra steps can move it."),
        "one_step_count_per_series": ("A width series takes the doubled runs of width doublings only and a "
                                      "depth series those of depth doublings only, so each keeps one step count "
                                      "where the two share a point (the width block's depth at the depth-block "
                                      "width)."),
    },
    "reporting": ("Chosen on 2026-12-30, before any server result: the verdicts are read on 'after' (the doubled "
                  "points take the doubled runs), with 'before' (5,000 steps everywhere) reported next to them. "
                  "'After' equals 'before' wherever the check says no doubling. The check runs themselves enter "
                  "neither, except as doubled runs."),
    "p7_matched_steps": ("If only one of muP and the standard parametrisation is doubled for a model, P7 is also "
                         "reported at matched step counts, so that the comparison is not just a difference in "
                         "training length: the 'before' stage, 5,000 steps for both."),
    "changed_on_2026-12-30": {
        "replaces": ("The rule in predictions_2026-12-30_minimum.json, which doubled only the widths from w*(D) up "
                     "(or the depths from the saturating depth up)."),
        "reason": ("That left 5,000 steps below w* and 10,000 above it in one curve. The longer training alone "
                   "lowers the error above w*, which can shift the fitted w* and so P1 and P7. The extra cost of "
                   "doubling every width is small, because the narrow widths are the cheapest runs."),
        "when": "Agreed with the supervisor before stage 1, before any run of the minimum plan.",
    },
    "why": ("Rejected first proposal: double a model whose training error still falls by more than 5% over its "
            "last 1,000 of 5,000 steps. Past w* training error keeps falling (the P3 effect), so that would "
            "mostly give extra steps to the wide models. Rejected second proposal: the same test on validation "
            "error. The learning rate is still decaying over steps 4,000 to 5,000 (from about 11% of its peak "
            "to zero), so that decay alone would push some drops past 5% and set off doublings that are not "
            "needed, for some models only, which would bias the width comparison. The check at the widest "
            "width (or deepest depth) and largest D, where training is slowest, costs a few runs per task and "
            "model."),
    "laptop_reading": ("On the 32 p2_laptop runs (2,000 steps, seed 0), a drop of more than 5% over the last "
                       "quarter of training occurs in 8 runs in validation error and in 18 in training error, "
                       "most of the difference at D = 64."),
}

P1_READING = {
    "agreed_on": "2026-12-28",
    "slope": ("The pass band is from half to twice slope_from_data, the least-squares slope of log r*(D) against "
              "log D from the snapshot SVD (0.284 on step_adv1d, so 0.142 to 0.568): P1 is predicted before "
              "training. slope_from_theory (0.5 on step_adv1d, the limit for an ideal step) is a reference only."),
    "tasks": ("The slope test is read on the transport tasks (step_adv1d in the minimum plan). On the smooth "
              "tasks (heat1d: slope 0.08 from the data, 0 from theory) a band of half to twice a slope near zero "
              "has no meaning, so their slope is reported only."),
    "models": ("FNO and the transformer, standard parametrisation, default learning rate, each tested on its "
               "own. The slopes of the other models are reported."),
    "w_star": ("At each D, w*(D) is the hinge fit (nwidth.diagnostics.hinge_plateau) to the seed-mean "
               "validation error against width, on the 'after' runs of TRAINING_LENGTH."),
    "edges": ("If w*(D), rounded to the nearest grid width in log scale, is the smallest or the largest width of "
              "the grid, it is flagged and left out of the fit, because there the plateau width is unknown. "
              "With fewer than 2 D left, the slope is not measurable, and that is reported."),
    "interval": ("A 90% bootstrap interval of the slope (1,000 draws; at each width and D the seeds are resampled "
                 "with replacement) is reported next to the band. Over a 256x range of D a slope of 0.28 means "
                 "only about two doublings of w*, so the interval is expected to be wide."),
    "verdict": ("Fails if w*(D), rounded to the nearest grid width in log scale, is the same at every D left in "
                "the fit, or if the fitted slope is outside the band."),
}

DEPTH_WIDTH = {
    "agreed_on": "2026-12-28",
    "rule": ("The depth block uses one width for each task and model: that model's plateau width w*(D) at the "
             "task's largest D (16,384 for heat1d and step_adv1d; for the PDEBench tasks 9,000, and 900 for "
             "shallow water), from the hinge fit to its width-block runs (standard parametrisation, default "
             "learning rate) after any doubling under TRAINING_LENGTH, rounded up to the width grid. Taken at "
             "the largest D so that depth is not limited by width at any D, and P6 compares like with like. If "
             "w* is at the largest width of the grid, the largest width is used, and this is flagged."),
    "when": ("Fixed before stage 1 ends. The depth block launches once stage 1, with any doubled runs, is "
             "done (scripts/analyse.py depth-width prints its widths)."),
}


# Agreed with the supervisor on 2026-12-31, AFTER the 5,000-step runs of stage 1 had been seen.
W_STAR_READING = {
    "agreed_on": "2026-12-31",
    "made_after_seeing_results": True,
    "rule": ("w*(D) is read by the proposal's definition: the smallest width whose validation error is within "
             "seed noise of the best width at that D. In code (nwidth.diagnostics.plateau_by_noise, in the repo "
             "since before stage 1): the seed-mean error is at most the best width's seed-mean error plus one "
             "standard deviation of the best width's error over the seeds."),
    "used_for": ("Every reading of a plateau: w*(D) and the slope in P1, both curves (muP and standard) in P7, the "
                 "saturating depth in P5 and P6, and the depth-block width (w* at the largest D). It replaces the "
                 "hinge fit in P1_READING, DEPTH_WIDTH and TRAINING_LENGTH; their other parts stand (edges left out "
                 "of the slope fit, the pass band, the bootstrap, 'after' and 'before')."),
    "why": ("The hinge fit was a way to estimate w*. It assumes that the error stays flat past w*, but at small D it "
            "rises again with width: for FNO on step advection at D = 256 the best width is 32 and the error at "
            "width 1,024 is about 50x higher, and the hinge fit gives w* = 704."),
    "reporting": "The hinge-fit values are reported next to the new ones everywhere (the hinge columns of analyse.py).",
    "values_when_changed": {
        "runs": "stage 1, 5,000 steps ('before'); stage 1b was still running",
        "P1_slope_step_adv1d": {
            "fno": {"new": 0.55, "new_interval_90": [0.05, 0.70], "new_verdict": "holds",
                    "hinge": -0.42, "hinge_verdict": "fails"},
            "transformer": {"new": 0.45, "new_interval_90": [0.20, 0.50], "new_verdict": "holds",
                            "hinge": 0.09, "hinge_verdict": "fails"}},
        "P1_slope_heat1d_reported_only": {
            "fno": {"new": 0.25, "hinge": 0.07}, "transformer": {"new": 0.50, "hinge": 0.09},
            "note": "r* predicts 0.08 on heat; the transformer's w* grows about as fast there as on step advection"},
        "depth_block_width": {
            "step_adv1d fno": {"new": 512, "hinge": 128, "note": "final: this series is not doubled"},
            "step_adv1d transformer": {"new": 256, "hinge": 128, "note": "read again after its doubling"},
            "heat1d fno": {"new": 128, "hinge": 64, "note": "read again after its doubling"},
            "heat1d transformer": {"new": 512, "hinge": 128, "note": "read again after its doubling"}},
    },
}

PCANET_CHECK = {
    "agreed_on": "2026-12-31",
    "made_after_seeing_results": True,
    "problem": ("PCA-Net did not train on step_adv1d at most widths (loss stuck at 1, validation error 0.498): the "
                "ridge penalty of 1e-3 on the weights, chosen on 2026-12-23, drove all weights to zero. It also "
                "held the error on heat1d at about 0.011."),
    "pass_test": ("PCA-Net trains correctly if its training loss falls and its validation error is within about 10% "
                  "of the baseline's own MLP regressor at the same rank and D."),
    "until_it_passes": "P2 is reported for DeepONet only.",
    "role_in_P2": ("Matching the baseline is a check that training works. Once PCA-Net matches it, it agrees with the "
                   "linear baseline by construction, so it adds no independent evidence for P2. The real test of P2 "
                   "is DeepONet, which learns its own basis. The paper says so."),
}


PCANET_RIDGE = {
    "agreed_on": "2026-12-31",
    "rule": ("PCA-Net's ridge penalty is chosen once per task and D, never per width, on the inner split of the "
             "training cases that also picks the baseline's regressor: train on 80% of the D cases of seed 0, "
             "score on the other 20%. The penalty with the lowest geometric mean of that error over all widths is "
             "used at every width and seed. The validation cases, which decide the verdicts, are not used."),
    "candidates": [0.0, 1e-6, 1e-5, 1e-4, 1e-3],
    "steps": 5000,
    "why": ("No single value works at every D: with none PCA-Net overfits at small D, and with 1e-5 the error on "
            "heat1d is held up at large D (PCANET_CHECK; test on 2026-12-31 at D = 64, 1,024 and 16,384)."),
    "recorded": "Before any run of the choice (configs/sweeps/pcanet_ridge.yaml, scripts/pcanet_ridge.py).",
}

EXTRA_SEEDS = {
    "agreed_on": "2026-12-31",
    "rule": ("Seeds 3 and 4 are added to seeds 0 to 2 for FNO and the transformer on step_adv1d, standard "
             "parametrisation: at every width and D (P1; for the transformer at 5,000 and 10,000 steps, because "
             "its width series is doubled), and at every depth and D of the depth block (P5)."),
    "why": ("The proposal plans 5 seeds at the points that decide P1 and P5. With 3 seeds the definition of w* "
            "picks too wide a width in about 36% of draws from a flat plateau, with 5 in about 24%."),
    "recorded": "After the 3-seed results at 5,000 steps had been seen, before any run with seeds 3 and 4.",
    "training_length": "The training-length checks and their decisions stay on seeds 0 to 2.",
}


def build_predictions(results: dict) -> dict:
    smooth = [t for t, r in results.items() if r["expected_decay"] in SMOOTH]
    transport = [t for t, r in results.items() if r["expected_decay"] not in SMOOTH]
    return {
        "P1": {"statement": "plateau width w*(D) tracks r*(D)",
               "per_task": {t: {"r_star": {str(x["D"]): x["r_star"] for x in r["per_D"]},
                                "slope_from_data": r["r_star_slope_loglog"],
                                "slope_from_theory": r["expected"].get("expected_slope"),
                                "pass_band": [0.5 * r["r_star_slope_loglog"], 2 * r["r_star_slope_loglog"]],
                                "slope_test": t in transport}
                            for t, r in results.items()},
               "tested_models": ["fno", "transformer"],
               "reading": P1_READING,
               "w_star": "read by W_STAR_READING (2026-12-31), not by the hinge fit named in reading",
               "fails_if": ("w*(D) is the same at every D on step advection, or the fitted slope of log w* "
                            "against log D is outside pass_band: half to twice slope_from_data (see reading)")},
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
    ap.add_argument("--from", dest="source", metavar="FILE",
                    help="reuse the r*(D) results of this frozen file, with the current rules")
    args = ap.parse_args(argv)
    if args.verify:
        if not verify(args.verify):
            raise SystemExit("the data differ from the ones the predictions were made from")
        return Path(args.verify)
    if not (args.all or args.tasks or args.sweep or args.source):
        ap.error("give --all, --tasks, --sweep, --from or --verify")
    if args.source and (args.all or args.tasks or args.sweep or args.evidence):
        ap.error("--from takes everything but the rules from the earlier file")

    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out = paths.predictions_dir() / f"predictions_{date}{'_' + args.tag if args.tag else ''}.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists and predictions are frozen; use --force to replace it")

    if args.source:
        body = from_frozen(args.source)
        out.write_text(json.dumps(body, indent=1), encoding="utf-8")
        print(f"wrote {out}: the r*(D) of {Path(args.source).name} with the rules of today")
        return out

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
            "training_length": TRAINING_LENGTH, "depth_width": DEPTH_WIDTH, "w_star_reading": W_STAR_READING,
            "pcanet_check": PCANET_CHECK, "pcanet_ridge": PCANET_RIDGE, "extra_seeds": EXTRA_SEEDS,
            "tasks": results, "predictions": build_predictions(results)}
    seal(body)
    out.write_text(json.dumps(body, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return out


def seal(body: dict) -> dict:
    """Add the sha256 of the file's text without it."""
    body["sha256"] = hashlib.sha256(json.dumps(body, indent=1).encode()).hexdigest()
    return body


def read_frozen(path) -> dict:
    """A frozen predictions file, after checking that its content still matches its sha256."""
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    sha = body.pop("sha256", None)
    if hashlib.sha256(json.dumps(body, indent=1).encode()).hexdigest() != sha:
        raise SystemExit(f"{path}: the content does not match its sha256; it was changed after it was frozen")
    body["sha256"] = sha
    return body


def from_frozen(path) -> dict:
    """The r*(D) results of an earlier frozen file, with the rules of today."""
    old = read_frozen(path)
    if old.get("r_star_rule") != R_STAR_RULE or old.get("r_star_tolerance") != TOL:
        raise SystemExit(f"{path} was made with another r* rule: recompute instead of --from")
    bc = old.get("baseline_change", {})
    if {k: v for k, v in bc.items() if k not in ("evidence_file", "evidence")} != BASELINE_CHANGE:
        raise SystemExit(f"{path} has another baseline change: recompute instead of --from")
    keep = ("seed", "sweep", "skipped_tasks", "r_star_rule", "r_star_tolerance", "candidates", "prod_powers",
            "rmax", "mlp_steps", "baseline_change", "tasks")
    body = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
            "results_from": {"file": Path(path).name, "sha256": old["sha256"], "created": old["created"]},
            **{k: old[k] for k in keep},
            "training_length": TRAINING_LENGTH, "depth_width": DEPTH_WIDTH, "w_star_reading": W_STAR_READING,
            "pcanet_check": PCANET_CHECK, "pcanet_ridge": PCANET_RIDGE, "extra_seeds": EXTRA_SEEDS,
            "predictions": build_predictions(old["tasks"])}
    return seal(body)


if __name__ == "__main__":
    main()
