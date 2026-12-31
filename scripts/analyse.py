#!/usr/bin/env python
"""Read a sweep by the rules in predictions_2026-12-31_minimum.json. The functions are in
nwidth/analysis.py, the rules in scripts/predict.py (TRAINING_LENGTH, P1_READING, DEPTH_WIDTH,
W_STAR_READING): w* is the smallest width within seed noise of the best; the hinge fit it
replaced on 2026-12-31 is printed next to it.

    python scripts/analyse.py steps-check minimum            # the training-length check
    python scripts/analyse.py steps-check minimum --write    # ... and add the doubled blocks to the YAML
    python scripts/analyse.py plateaus minimum [--axis width|depth] [--stage before|after]
    python scripts/analyse.py p1 minimum --predictions <file> [--stage before|after]
    python scripts/analyse.py p7 minimum
    python scripts/analyse.py depth-width minimum

steps-check compares each steps_check run point with the main runs at the same point. Where
twice the steps improve the median validation error by 5% or more, it lists what to run again:
every grid width (or, for a depth check, every depth) at every D, so that each curve has one
step count. --write appends one `doubled` block per
check that says so to configs/sweeps/<sweep>.yaml (none twice: at most one doubling), to run
with `sweep.py --blocks <their names>`. plateaus gives w*(D), or with --axis depth the saturating
depth (P6 reads it on "after"). p1 and plateaus read "after" by default, the verdict stage;
"before" is reported next to it. p7 prints both stages: where only one of muP and the standard
parametrisation was doubled, "before" is the comparison at matched step counts. depth-width
prints the task_model_overrides for the depth block. Each command writes a CSV under
$NW_ROOT/sweeps/<sweep>/analysis/.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import json  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from nwidth import analysis, paths  # noqa: E402
from nwidth.config import CONFIGS, component, load_yaml  # noqa: E402
from summarize import collect, print_table, write_csv  # noqa: E402
from sweep import _values, resolve_blocks, task_spec  # noqa: E402


def _out(sweep: str, name: str) -> Path:
    return paths.sweeps_dir() / sweep / "analysis" / name


def _lr0() -> float:
    return float(load_yaml(CONFIGS / "defaults.yaml")["train"]["lr"])


def doubled_yaml(plan: list[dict], blocks: dict) -> tuple[str, list[str]]:
    """The YAML text of one doubled block per task and model of the plan, and the block names."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    text, names = [], []
    for p in plan:
        src = blocks[p["from_block"]]
        name = f"doubled_{p['from_block']}_{p['task']}_{p['model']}"
        if isinstance(src["grid"], list):  # settings that go with D (PCA-Net's ridge): the same grid again
            grid = ["      - " + json.dumps(g) for g in src["grid"]]
        else:
            grid = [f"      model.{p['axis']}: {p['values']}", f"      data.D: {p['Ds']}"]
        text += [f"  # Added by scripts/analyse.py steps-check on {today}: twice the steps improved the median",
                 f"  # validation error by {100 * p['improvement']:.1f}% at w{p['width']}, depth {p['depth']}, "
                 f"D = {p['D']} (TRAINING_LENGTH).",
                 f"  - name: {name}", f"    from: {p['from_block']}", "    role: doubled",
                 f"    tasks: [{p['task']}]", f"    models: [{p['model']}]",
                 "    defaults:", f"      train: {{steps: {p['steps_check']}}}", "    grid:", *grid,
                 f"    est_minutes: {analysis.STEPS_FACTOR * float(src.get('est_minutes', 0)):g}"]
        names.append(name)
    return "\n".join(text) + ("\n" if text else ""), names


def cmd_steps_check(args, rows):
    checks = analysis.steps_check(rows)
    if not checks:
        raise SystemExit("no finished steps_check runs yet")
    cols = ["task", "model", "param", "axis", "width", "depth", "D", "steps_base", "steps_check", "n_base",
            "n_check", "val_base", "val_check", "improvement", "decision"]
    print_table([{c: r.get(c, "") for c in cols} for r in checks], cols)
    write_csv(_out(args.sweep, "steps_check.csv"), checks, cols)
    plan = analysis.doubling_plan(rows, checks)
    for p in plan:
        print(f"\n{p['task']} {p['model']} {p['param']} ({p['from_block']} block): run again with "
              f"{p['steps_check']} steps: {p['axis']}s {p['values']}, D {p['Ds']}")
    if any(c["decision"].startswith(("waiting", "error")) for c in checks):
        print("\nsome checks are not complete: the plan above covers only the finished ones")
    if not plan:
        print("\nno doubling needed")
        return
    path = CONFIGS / "sweeps" / f"{args.sweep}.yaml"
    sweep = load_yaml(path)
    blocks = {b["name"]: b for b in resolve_blocks(sweep)}
    text, names = doubled_yaml([p for p in plan if f"doubled_{p['from_block']}_{p['task']}_{p['model']}"
                                not in blocks], blocks)
    have = [f"doubled_{p['from_block']}_{p['task']}_{p['model']}" for p in plan]
    have = [n for n in have if n in blocks]
    if have:
        print(f"\nalready doubled (at most one doubling), left as they are: {', '.join(have)}")
    if not names:
        return
    if not args.write:
        print(f"\nadd with --write (appends to {path.name}):\n{text}")
        return
    old = path.read_text(encoding="utf-8")
    new = old.rstrip("\n") + "\n" + text
    path.write_text(new, encoding="utf-8")
    try:
        got = {b["name"] for b in resolve_blocks(load_yaml(path))}
        assert set(names) <= got
    except Exception:
        path.write_text(old, encoding="utf-8")
        raise
    rel = path.relative_to(CONFIGS.parent).as_posix()
    print(f"\nappended {len(names)} blocks to {rel}. Next:\n  python scripts/sweep.py {rel} --blocks {','.join(names)}")


def cmd_plateaus(args, rows):
    out = analysis.plateaus(analysis.stage(rows, args.stage, args.axis), args.axis)
    fixed = "depth" if args.axis == "width" else "width"
    cols = ["task", "model", "param", fixed, "D", "steps", "n_seeds", "best", "w_star", "w_lo", "w_hi", "edge",
            "w_hinge", "hinge_lo", "hinge_hi", "hinge_edge"]
    print(f"{'plateau width w*(D)' if args.axis == 'width' else 'saturating depth'} ({args.stage}; "
          f"interval {int(100 * analysis.LEVEL)}%):")
    print_table(out, cols)
    write_csv(_out(args.sweep, f"plateaus_{args.axis}_{args.stage}.csv"), out, cols)


def cmd_p7(args, rows):
    cols = ["stage", "task", "model", "D", "w_star_sp", "w_star_mup", "edge_sp", "edge_mup", "shift_width_steps",
            "hinge_shift", "steps_sp", "steps_mup", "matched_steps", "reading"]
    out = [{"stage": s, **r} for s in ("after", "before")
           for r in analysis.p7_table(analysis.stage(rows, s, "width"), _lr0())]
    print("P7, the plateau shift under muP ('after' is the verdict stage; 'before' has matched step counts):")
    print_table(out, cols)
    write_csv(_out(args.sweep, "p7.csv"), out, cols)


def cmd_p1(args, rows):
    if not args.predictions:
        raise SystemExit("p1 needs --predictions <frozen file>")
    pred = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    if "pass_band" not in next(iter(pred["predictions"]["P1"]["per_task"].values())):
        raise SystemExit(f"{args.predictions} predates P1_READING (2026-12-28): use a later predictions file")
    out = analysis.p1_table(analysis.stage(rows, args.stage, "width"), pred, _lr0())
    cols = ["task", "model", "depth", "slope", "slope_lo", "slope_hi", "band_lo", "band_hi", "r_star_slope",
            "theory_slope", "D_used", "D_at_edge", "w_star_by_D", "verdict", "hinge_slope", "hinge_by_D",
            "hinge_verdict"]
    print(f"P1 ({args.stage}; interval {int(100 * analysis.LEVEL)}%, seeds resampled at each width and D):")
    print_table(out, cols)
    write_csv(_out(args.sweep, f"p1_{args.stage}.csv"), out, cols)


def cmd_depth_width(args, rows):
    sweep = load_yaml(CONFIGS / "sweeps" / f"{args.sweep}.yaml")
    depth = next((b for b in resolve_blocks(sweep) if b["name"] == args.block), None)
    if depth is None:
        raise SystemExit(f"no block named {args.block}")
    tasks = {}
    for t in depth["tasks"]:
        cfg = component("tasks", task_spec(sweep, depth, t))
        tasks[t] = _values("data.D", "largest_from_task", cfg)[0]
    out = analysis.depth_widths(rows, tasks, depth["models"], _lr0())
    cols = ["task", "model", "D", "n_seeds", "w_star", "w_lo", "w_hi", "width", "w_hinge", "width_hinge", "note"]
    print_table([{c: r.get(c, "") for c in cols} for r in out], cols)
    write_csv(_out(args.sweep, "depth_width.csv"), out, cols)
    if all("width" in r for r in out):
        print(f"\nfor the {args.block} block in configs/sweeps/{args.sweep}.yaml:\n    task_model_overrides:")
        for t in sorted(tasks):
            pairs = ", ".join(f"{r['model']}: {{model.width: {r['width']}}}" for r in out if r["task"] == t)
            print(f"      {t}: {{{pairs}}}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["steps-check", "plateaus", "p1", "p7", "depth-width"])
    ap.add_argument("sweep", help="sweep name")
    ap.add_argument("--stage", choices=["before", "after"], default="after")
    ap.add_argument("--axis", choices=["width", "depth"], default="width", help="for plateaus")
    ap.add_argument("--predictions", help="frozen predictions file (for p1)")
    ap.add_argument("--block", default="depth", help="the depth block's name (for depth-width)")
    ap.add_argument("--write", action="store_true", help="steps-check: append the doubled blocks to the YAML")
    args = ap.parse_args(argv)
    rows = collect(args.sweep)
    if not rows:
        raise SystemExit(f"no finished runs under {paths.runs_dir() / args.sweep}")
    {"steps-check": cmd_steps_check, "plateaus": cmd_plateaus, "p1": cmd_p1, "p7": cmd_p7,
     "depth-width": cmd_depth_width}[args.command](args, rows)


if __name__ == "__main__":
    main()
