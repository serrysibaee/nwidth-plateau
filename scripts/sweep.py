#!/usr/bin/env python
"""Expand a sweep YAML into one resolved config per run and a manifest of commands.

    python scripts/sweep.py configs/sweeps/core.yaml > manifest.txt
    python scripts/sweep.py configs/sweeps/core.yaml --dry-run
    python scripts/sweep.py configs/sweeps/minimum.yaml --blocks width,mup,steps_check,steps_check_mup > stage1.txt

The resolved configs go to $NW_ROOT/sweeps/<name>/configs/. Each manifest line is one
`python -m nwidth.train --config ... --seed ...` command. --dry-run prints the manifest
without writing anything. Both print the number of runs and the estimated GPU-hours
(from each block's est_minutes) to stderr. --blocks keeps only the named blocks; a run that
an earlier block of the YAML already has is listed under that block only.

A sweep has a name, optional `defaults` (merged into every run), optional `task_params`
(task overrides: "*" for all tasks, or by task name) and a list of blocks. Each block
has tasks, models, a grid of dotted keys to values, seeds and est_minutes, and may have
its own defaults, task_params, model_overrides ({model: {key: value}}) and
task_model_overrides ({task: {model: {key: value}}}, applied after model_overrides). The
grid value `from_task` for data.D uses the task's D_grid, `largest_from_task` its largest
D. A grid may also be a list of grids: the runs of each, together.

A block with `from: <earlier block>` starts from that block: its tasks, models,
task_params, model_overrides, task_model_overrides, seeds and est_minutes, unless it sets
its own, and its defaults merged under the block's own. It needs its own grid. A block's
`role` says what scripts/analyse.py does with its runs: none (a main block),
`steps_check` (the training-length check) or `doubled` (runs again with twice the steps).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import copy  # noqa: E402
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
    if values in ("from_task", "largest_from_task"):
        if key != "data.D":
            raise ValueError(f"{values} only works for data.D")
        Ds = [d for d in task_cfg["D_grid"] if d <= task_cfg["pool"]]
        return Ds if values == "from_task" else [max(Ds)]
    return values if isinstance(values, list) else [values]


def grids(block: dict) -> list[dict]:
    g = block.get("grid", {})
    return g if isinstance(g, list) else [g]


_INHERITED = ("tasks", "models", "task_params", "model_overrides", "task_model_overrides", "seeds", "est_minutes")


def resolve_blocks(sweep: dict) -> list[dict]:
    """The sweep's blocks, with each `from:` block filled in from the earlier block it names."""
    out, by_name = [], {}
    for block in sweep["blocks"]:
        if "from" in block:
            base = by_name.get(block["from"])
            if base is None:
                raise ValueError(f"block {block['name']!r}: no earlier block named {block['from']!r}")
            if "grid" not in block:
                raise ValueError(f"block {block['name']!r} needs its own grid")
            new = {k: copy.deepcopy(base[k]) for k in _INHERITED if k in base}
            new.update(copy.deepcopy({k: v for k, v in block.items() if k != "defaults"}))
            new["defaults"] = deep_merge(base.get("defaults", {}), block.get("defaults", {}))
            block = new
        if block["name"] in by_name:
            raise ValueError(f"two blocks named {block['name']!r}")
        by_name[block["name"]] = block
        out.append(block)
    return out


def expand(sweep: dict, dedup: bool = True):
    """Yield (resolved config, seed, block name, est_minutes). With dedup, a run that an earlier
    block already has is not yielded again."""
    seen = set()
    for block in resolve_blocks(sweep):
        for task in block["tasks"]:
            spec = task_spec(sweep, block, task)
            task_cfg = component("tasks", spec)
            for grid in grids(block):
                axes = [_values(k, v, task_cfg) for k, v in grid.items()]
                for model in block["models"]:
                    for combo in itertools.product(*axes):
                        raw = deep_merge(sweep.get("defaults", {}), block.get("defaults", {}))
                        raw.update({"sweep": sweep["name"], "task": spec, "model": {"name": model}})
                        for k, v in block.get("model_overrides", {}).get(model, {}).items():
                            set_dotted(raw, k, v)
                        for k, v in block.get("task_model_overrides", {}).get(task, {}).get(model, {}).items():
                            set_dotted(raw, k, v)
                        for k, v in zip(grid, combo):
                            set_dotted(raw, k, v)
                        cfg = resolve(raw)
                        for seed in block.get("seeds", [0]):
                            rid = run_id(cfg, seed)
                            if dedup and rid in seen:
                                continue
                            seen.add(rid)
                            yield cfg, seed, block["name"], float(block.get("est_minutes", 0))


def block_axis(block: dict, blocks: dict):
    """'width' or 'depth': the axis a block's grid runs along (a `from:` block: its source's)."""
    if "from" in block:
        return block_axis(blocks[block["from"]], blocks)
    for grid in grids(block):
        for axis in ("width", "depth"):
            v = grid.get(f"model.{axis}")
            if isinstance(v, list) and len(v) > 1:
                return axis
    return None


def run_blocks(sweep: dict) -> dict[str, list[str]]:
    """Every run id of the sweep, with all the blocks it belongs to (in YAML order)."""
    out: dict[str, list[str]] = {}
    for cfg, seed, block, _ in expand(sweep, dedup=False):
        names = out.setdefault(run_id(cfg, seed), [])
        if block not in names:
            names.append(block)
    return out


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
