#!/usr/bin/env python
"""Pick PCA-Net's ridge penalty for each task and D from the pcanet_ridge sweep.

    python scripts/pcanet_ridge.py

The rule is PCANET_RIDGE in scripts/predict.py: the penalty with the lowest geometric mean, over
all widths, of the error on the inner 20% of the training cases. One value per task and D, never
per width. Writes $NW_ROOT/sweeps/pcanet_ridge/chosen.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

from nwidth import paths  # noqa: E402
from nwidth.config import CONFIGS, load_yaml  # noqa: E402


def choose(runs: list[dict], widths, ridges) -> list[dict]:
    """runs: dicts with task, D, width, ridge and err (the inner error). Raises if a run is missing."""
    err = {(r["task"], r["D"], r["ridge"], r["width"]): float(r["err"]) for r in runs}
    out = []
    for task, D in sorted({(r["task"], r["D"]) for r in runs}):
        score = {}
        for ridge in sorted(ridges):
            es = [err.get((task, D, ridge, w)) for w in widths]
            if None in es:
                raise SystemExit(f"{task} D = {D} ridge {ridge:g}: not every width has finished")
            score[ridge] = math.exp(sum(math.log(e) if math.isfinite(e) else math.inf for e in es) / len(es))
        out.append({"task": task, "D": D, "ridge": min(score, key=score.get), "scores": score})
    return out


def main():
    grid = load_yaml(CONFIGS / "sweeps/pcanet_ridge.yaml")["blocks"][0]["grid"]
    runs = []
    for f in sorted((paths.runs_dir() / "pcanet_ridge").glob("*/final.json")):
        r, cfg = json.loads(f.read_text()), load_yaml(f.parent / "config.yaml")
        assert cfg["data"]["inner_split"]
        runs.append({"task": r["task"], "D": r["D"], "width": r["width"], "ridge": float(cfg["model"]["ridge"]),
                     "err": r["val_err"]})
    if not runs:
        raise SystemExit("no finished pcanet_ridge runs")
    ridges = [float(x) for x in grid["model.ridge"]]
    rows = choose(runs, grid["model.width"], ridges)
    out = paths.sweeps_dir() / "pcanet_ridge" / "chosen.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "D", "ridge", *(f"inner_err_{x:g}" for x in sorted(ridges))])
        for r in rows:
            w.writerow([r["task"], r["D"], r["ridge"], *(f"{r['scores'][x]:.4g}" for x in sorted(ridges))])
    print("geometric mean over the widths of the inner error, by ridge:")
    for r in rows:
        print(f"{r['task']:10s} D = {r['D']:5d}: ridge {r['ridge']:g}   "
              + "  ".join(f"{x:g}: {e:.3g}" for x, e in r["scores"].items()))
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
