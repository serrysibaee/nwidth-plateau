#!/usr/bin/env python
"""Collect the final.json of every finished run of a sweep into one table.

    python scripts/summarize.py smoke
    python scripts/summarize.py smoke --predictions $NW_ROOT/predictions/predictions_<date>.json

Prints the table and writes $NW_ROOT/sweeps/<name>/summary.csv. With --predictions it also
checks P2 as stated in that frozen file: for each task, model and D, the wide, shallow
model's validation error against the reference e_reg(r*(D), D), and writes p2.csv. P2 is
read on the main blocks' runs ("before") and, once a training-length doubling has run, also
with the doubled runs in their place ("after"; nwidth.analysis.stage). The training-length
check's own runs are never part of either.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402

from nwidth import paths  # noqa: E402
from nwidth.config import CONFIGS, load_yaml, run_id  # noqa: E402

COLUMNS = ["task", "model", "param", "width", "depth", "D", "lr", "steps", "seed", "n_params", "train_err",
           "val_err", "test_err", "eff_rank_val_pred", "eff_rank_features", "pcanet_val_floor", "train_seconds",
           "blocks", "run_id"]


def sweep_blocks(sweep: str):
    """({run id: [its blocks]}, {block name: resolved block}) of configs/sweeps/<sweep>.yaml as it is
    now, or (None, {}) if there is no such file."""
    path = CONFIGS / "sweeps" / f"{sweep}.yaml"
    if not path.exists():
        return None, {}
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sweep import block_axis, resolve_blocks, run_blocks

    spec = load_yaml(path)
    blocks = {b["name"]: b for b in resolve_blocks(spec)}
    for b in blocks.values():
        b["axis"] = block_axis(b, blocks)
    return run_blocks(spec), blocks


def current_run_ids(sweep: str):
    """Run ids of the sweep as configs/sweeps/<sweep>.yaml defines it now, or None if there is no such file."""
    ids, _ = sweep_blocks(sweep)
    return None if ids is None else set(ids)


def collect(sweep: str) -> list[dict]:
    """Finished runs of the sweep. Runs left over from an older version of the sweep's YAML
    (another config, so another run id) are left out and counted. Each row also has `roles`,
    the roles of its blocks ("main" for a block without one), and for a training-length check
    run the check block, the block it checks and its axis. `doubled_axes` are the axes of the
    doubled blocks a run belongs to."""
    ids, blocks = sweep_blocks(sweep)
    rows, stale = [], 0
    for f in sorted((paths.runs_dir() / sweep).glob("*/final.json")):
        if ids is not None and f.parent.name not in ids:
            stale += 1
            continue
        r = json.loads(f.read_text())
        row = {c: r.get(c, "") for c in COLUMNS}
        names = ids[f.parent.name] if ids is not None else []
        row["blocks"] = " ".join(names)
        row["roles"] = {blocks[n].get("role", "main") for n in names} if ids is not None else {"main"}
        check = next((n for n in names if blocks[n].get("role") == "steps_check"), None)
        row["check_block"], row["check_from"] = check, check and blocks[check].get("from")
        row["check_axis"] = check and blocks[check]["axis"]
        row["doubled_axes"] = {blocks[n]["axis"] for n in names if blocks[n].get("role") == "doubled"}
        rows.append(row)
    if stale:
        print(f"left out {stale} finished runs that are not in the current configs/sweeps/{sweep}.yaml")
    rows.sort(key=lambda r: (r["task"], r["model"], r["param"], r["D"], r["depth"], r["width"], r["seed"]))
    return rows


P2_COLUMNS = ["stage", "task", "D", "model", "decoder", "width", "depth", "steps", "n_seeds", "val_err",
              "e_reg_at_r_star", "beats_by", "verdict"]


def p2_verdict(task: str, kind: str, val: float, ref: float, p2: dict) -> str:
    beats = ref / val  # above 1: the model is better than the rank-r* baseline by this factor
    notes = []
    if beats > 2 and task == p2["control"]["task"]:
        notes.append("control violated: baseline too weak")
    if kind == "linear":
        # "within 1.5x of e_reg(r*)" read both ways: at most 1.5x worse and at most 1.5x better.
        if beats > 2:
            notes.append("P2 FAILS: beats the baseline by more than 2x")
        elif beats > 1.5:
            notes.append("P2 not met: beats the baseline by 1.5-2x (short of the 2x failure line)")
        else:
            notes.append("P2 holds: within 1.5x" if val <= 1.5 * ref else "P2 not met: above 1.5x")
    elif kind == "nonlinear":
        if beats > 2 and task == p2["nonlinear_rule"]["task"]:
            notes.append("nonlinear reconstruction: P2 for linear decoders only")
        elif beats > 2 and task != p2["control"]["task"]:
            notes.append("beats the baseline by more than 2x")
        elif beats <= 2:
            notes.append("does not beat the baseline by more than 2x")
    return "; ".join(notes)


def p2_table(rows: list[dict], predictions: dict) -> list[dict]:
    """P2 as stated in the predictions file, on the runs of one sweep."""
    p2 = predictions["predictions"]["P2"]
    ref = p2["reference_e_reg_at_r_star"]
    lr0 = float(load_yaml(CONFIGS / "defaults.yaml")["train"]["lr"])
    linear, nonlinear = set(p2["linear_decoder_models"]), set(p2["nonlinear_models"])
    groups: dict = {}
    for r in rows:
        if r["param"] == "sp" and float(r["lr"]) == lr0 and str(r["D"]) in ref.get(r["task"], {}):
            groups.setdefault((r["task"], int(r["D"]), r["model"]), []).append(r)
    out = []
    for (task, D, model), rs in sorted(groups.items()):
        w = max(int(r["width"]) for r in rs)
        d = min(int(r["depth"]) for r in rs if int(r["width"]) == w)
        top = [r for r in rs if int(r["width"]) == w and int(r["depth"]) == d]
        vals = [float(r["val_err"]) for r in top]
        steps = " ".join(sorted({str(r.get("steps", "")) for r in top}))
        val, e = statistics.median(vals), float(ref[task][str(D)])
        kind = "linear" if model in linear else "nonlinear" if model in nonlinear else "unknown"
        out.append({"task": task, "D": D, "model": model, "decoder": kind, "width": w, "depth": d,
                    "steps": steps, "n_seeds": len(vals), "val_err": val, "e_reg_at_r_star": e,
                    "beats_by": e / val,
                    "verdict": "not read: PCA-Net has not passed its training check"
                    if model == "pcanet" and "pcanet_check" in predictions else p2_verdict(task, kind, val, e, p2)})
    return out


def print_table(rows: list[dict], columns: list[str]):
    table = [[fmt(r[c]) for c in columns] for r in rows]
    widths = [max(len(c), *(len(t[i]) for t in table)) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    for t in table:
        print("  ".join(v.ljust(w) for v, w in zip(t, widths)))


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fmt(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sweep", help="sweep name")
    ap.add_argument("--predictions", help="a frozen predictions file: also check P2 against it")
    args = ap.parse_args(argv)
    rows = collect(args.sweep)
    if not rows:
        raise SystemExit(f"no finished runs under {paths.runs_dir() / args.sweep}")
    out = paths.sweeps_dir() / args.sweep / "summary.csv"
    write_csv(out, rows, COLUMNS)
    print_table(rows, COLUMNS[:-2])
    print(f"\n{len(rows)} runs; wrote {out}")
    if args.predictions:
        from nwidth.analysis import stage

        pred = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
        stages = ["before"] + (["after"] if any("doubled" in r["roles"] for r in rows) else [])
        p2 = [{"stage": s, **r} for s in stages for r in p2_table(stage(rows, s), pred)]
        out2 = paths.sweeps_dir() / args.sweep / "p2.csv"
        write_csv(out2, p2, P2_COLUMNS)
        print(f"\nP2 (restated {pred['predictions']['P2'].get('restated_on', 'never')}; "
              f"predictions file created {pred['created']}):")
        print_table(p2, P2_COLUMNS)
        print(f"wrote {out2}")
    return rows


if __name__ == "__main__":
    main()
