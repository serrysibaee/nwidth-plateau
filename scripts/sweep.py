#!/usr/bin/env python
"""Expand a sweep YAML into one resolved config per run and a manifest of commands.

    python scripts/sweep.py configs/sweeps/core.yaml > manifest.txt
    python scripts/sweep.py configs/sweeps/core.yaml --dry-run
    python scripts/sweep.py configs/sweeps/minimum.yaml --blocks width,mup > stage1.txt

The resolved configs go to $NW_ROOT/sweeps/<name>/configs/. Each manifest line is one
`python -m nwidth.train --config ... --seed ...` command. --dry-run prints the manifest
without writing anything. Both print the number of runs and the estimated GPU-hours
(from each block's est_minutes) to stderr. --blocks keeps only the named blocks; a run that
an earlier block of the YAML already has is listed under that block only.

A sweep has a name, optional `defaults` (merged into every run), optional `task_params`
(task overrides: "*" for all tasks, or by task name) and a list of blocks. Each block
has tasks, models, a grid of dotted keys to values, seeds and est_minutes, and may have
its own defaults, task_params and model_overrides ({model: {key: value}}). The grid
value `from_task` for data.D uses the task's D_grid.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import itertools  # noqa: E402

import yaml  # noqa: E402

from nwidth import paths  # noqa: E402
from nwidth.config import component, deep_merge, load_yaml, resolve, run_id, set_dotted  # noqa: E402


def task_spec(sweep: dict, block: dict, task: str) -> dict:
    spec = {"name": task}
    for source in (sweep.get("task_params", {}), block.get("task_params", {})):
        spec = deep_merge(spec, source.get("*", {}))
        spec = deep_merge(spec, source.get(task, {}))
    return spec


def _values(key, values, task_cfg):
    if values == "from_task":
        if key != "data.D":
            raise ValueError("from_task only works for data.D")
        return [d for d in task_cfg["D_grid"] if d <= task_cfg["pool"]]
    return values if isinstance(values, list) else [values]


def expand(sweep: dict):
    """Yield (resolved config, seed, block name, est_minutes), without duplicate runs."""
    seen = set()
    for block in sweep["blocks"]:
        grid = block.get("grid", {})
        for task in block["tasks"]:
            spec = task_spec(sweep, block, task)
            task_cfg = component("tasks", spec)
            axes = [_values(k, v, task_cfg) for k, v in grid.items()]
            for model in block["models"]:
                for combo in itertools.product(*axes):
                    raw = deep_merge(sweep.get("defaults", {}), block.get("defaults", {}))
                    raw.update({"sweep": sweep["name"], "task": spec, "model": {"name": model}})
                    for k, v in block.get("model_overrides", {}).get(model, {}).items():
                        set_dotted(raw, k, v)
                    for k, v in zip(grid, combo):
                        set_dotted(raw, k, v)
                    cfg = resolve(raw)
                    for seed in block.get("seeds", [0]):
                        rid = run_id(cfg, seed)
                        if rid in seen:
                            continue
                        seen.add(rid)
                        yield cfg, seed, block["name"], float(block.get("est_minutes", 0))


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sweep")
    ap.add_argument("--dry-run", action="store_true", help="print the manifest and the estimate, write nothing")
    ap.add_argument("--blocks", help="comma-separated block names to keep (default: every block)")
    args = ap.parse_args(argv)
    sweep = load_yaml(args.sweep)
    keep = set(args.blocks.split(",")) if args.blocks else None
    unknown = keep - {b["name"] for b in sweep["blocks"]} if keep else set()
    if unknown:
        ap.error(f"no block named {', '.join(sorted(unknown))} in {args.sweep}")
    out_dir = paths.sweeps_dir() / sweep["name"] / "configs"
    lines, minutes, per_block = [], 0.0, {}
    for cfg, seed, block, est in expand(sweep):
        if keep and block not in keep:
            continue
        rid = run_id(cfg, seed)
        path = out_dir / f"{rid}.yaml"
        if not args.dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
        lines.append(f'python -m nwidth.train --config "{path.as_posix()}" --seed {seed}')
        minutes += est
        per_block[block] = per_block.get(block, 0) + 1
    for line in lines:
        print(line)
    blocks = ", ".join(f"{b}: {n}" for b, n in per_block.items())
    print(f"# {len(lines)} runs ({blocks}); estimated {minutes / 60:.1f} GPU-hours", file=sys.stderr)
    return lines


if __name__ == "__main__":
    main()
