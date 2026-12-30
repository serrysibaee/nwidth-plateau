"""Read a sweep's runs by the rules frozen in predictions_2026-12-30_minimum.json (scripts/predict.py:
TRAINING_LENGTH, P1_READING, DEPTH_WIDTH): plateau widths w*(D), saturating depths, the P1
slope, P7 at matched step counts, the training-length check and the depth-block width.

The functions take run rows as scripts/summarize.py collects them: one dict per finished
run, with task, model, param, width, depth, D, lr, seed, steps, val_err, `roles` (the roles of
the blocks the run belongs to, "main" for a block with no role), `doubled_axes` (the axes of
the doubled blocks it belongs to) and, for a check run, `check_block`, `check_from` and
`check_axis`.

A series runs along one axis, width or depth, with everything else fixed. "After" a doubling
is read per axis: a width series takes the runs of width doublings only, a depth series those
of depth doublings only, so each series keeps one step count where the two share a point.
"""
from __future__ import annotations

import statistics

import numpy as np

from .diagnostics import hinge_plateau, hinge_plateau_boot, hinge_plateau_ci, plateau_by_noise
from .svd import loglog_slope

STEPS_FACTOR = 2        # the doubling
STEPS_THRESHOLD = 0.05  # double if twice the steps improve the median validation error by 5% or more
MIN_POINTS = 4          # a series needs this many widths (or depths) for a hinge fit
LEVEL = 0.9             # bootstrap intervals
N_BOOT = 1000
AXES = ("width", "depth")


def point(r) -> tuple:
    """A run's place in the sweep, seed and steps left out."""
    return (r["task"], r["model"], r["param"], int(r["width"]), int(r["depth"]), int(r["D"]), float(r["lr"]))


def stage(rows: list[dict], which: str, axis: str = "width") -> list[dict]:
    """'before': the runs of the main blocks (5,000 steps). 'after': the same, except that every
    point run again by a doubled block along this axis takes those runs instead."""
    if which not in ("before", "after") or axis not in AXES:
        raise ValueError(f"stage is before or after and axis width or depth, not {which!r}, {axis!r}")
    main = [r for r in rows if "main" in r["roles"]]
    if which == "before":
        return main
    doubled: dict = {}
    for r in rows:
        if "doubled" in r["roles"] and axis in r.get("doubled_axes", {axis}):
            doubled.setdefault(point(r), []).append(r)
    return [r for r in main if point(r) not in doubled] + [r for rs in doubled.values() for r in rs]


def series(rows: list[dict], axis: str = "width") -> dict:
    """{key: {D: (xs, seeds, E)}}, E[i, j] the validation error at xs[i] and seeds[j]; the key is
    (task, model, param, depth, lr) along width and (task, model, param, width, lr) along depth.
    Only seeds present at every x are kept, and only series with at least MIN_POINTS values."""
    other = "depth" if axis == "width" else "width"
    g: dict = {}
    for r in rows:
        key = (r["task"], r["model"], r["param"], int(r[other]), float(r["lr"]))
        g.setdefault(key, {}).setdefault(int(r["D"]), {}).setdefault(int(r[axis]), {})[int(r["seed"])] = \
            float(r["val_err"])
    out: dict = {}
    for key, by_D in g.items():
        for D, by_x in by_D.items():
            xs = sorted(by_x)
            seeds = sorted(set.intersection(*(set(by_x[x]) for x in xs)))
            if len(xs) >= MIN_POINTS and seeds:
                E = np.array([[by_x[x][s] for s in seeds] for x in xs])
                out.setdefault(key, {})[D] = (xs, seeds, E)
    return out


def width_series(rows: list[dict]) -> dict:
    return series(rows, "width")


def round_up(w: float, grid) -> int:
    """The smallest value of the grid at or above w."""
    grid = sorted(grid)
    return int(next((g for g in grid if g >= w * (1 - 1e-9)), grid[-1]))


def nearest(w: float, grid) -> int:
    """The value of the grid nearest to w in log scale."""
    grid = sorted(grid)
    return int(grid[int(np.argmin(np.abs(np.log(grid) - np.log(w))))])


def edge(w: float, grid) -> str:
    """'smallest' or 'largest' when w*, rounded to the nearest value of the grid (in log scale),
    is the smallest or largest value: there the plateau is not located. Else ''."""
    grid = sorted(grid)
    w = nearest(w, grid)
    return "smallest" if w == grid[0] else "largest" if w == grid[-1] else ""


def plateau(xs, E, seed: int = 0) -> dict:
    est, lo, hi = hinge_plateau_ci(xs, E, N_BOOT, LEVEL, seed)
    return {"w_star": est, "w_lo": lo, "w_hi": hi, "edge": edge(est, xs), "w_star_grid": round_up(est, xs),
            "w_star_nearest": nearest(est, xs), "w_noise": plateau_by_noise(xs, E), "n_seeds": E.shape[1]}


def plateaus(rows: list[dict], axis: str = "width") -> list[dict]:
    """One row per series and D: the plateau width w*(D), or along depth the saturating depth."""
    other = "depth" if axis == "width" else "width"
    out = []
    for (task, model, param, fixed, lr), by_D in sorted(series(rows, axis).items()):
        for D, (xs, seeds, E) in sorted(by_D.items()):
            steps = " ".join(sorted({str(r["steps"]) for r in rows if r["task"] == task and r["model"] == model
                                     and r["param"] == param and int(r[other]) == fixed and int(r["D"]) == D}))
            out.append({"task": task, "model": model, "param": param, other: fixed, "lr": lr, "D": D,
                        "steps": steps, **plateau(xs, E)})
    return out


def p1_slope(by_D: dict, seed: int = 0) -> dict:
    """Slope of log w*(D) against log D over the D whose w* is not at an edge of the width grid,
    with a bootstrap interval: seeds resampled at each width and D."""
    Ds = sorted(by_D)
    w = {D: hinge_plateau(by_D[D][0], by_D[D][2].mean(1)) for D in Ds}
    edges = {D: edge(w[D], by_D[D][0]) for D in Ds}
    kept = [D for D in Ds if not edges[D]]
    out = {"D_used": kept, "D_at_edge": {D: e for D, e in edges.items() if e}, "w_star": w,
           "w_star_nearest": {D: nearest(w[D], by_D[D][0]) for D in Ds},
           "slope": float("nan"), "slope_lo": float("nan"), "slope_hi": float("nan")}
    if len(kept) < 2:
        return out
    rng = np.random.default_rng(seed)
    boots = np.stack([hinge_plateau_boot(by_D[D][0], by_D[D][2], N_BOOT, rng) for D in kept], 1)
    x = np.log(np.asarray(kept, dtype=float))
    slopes = np.polyfit(x, np.log(boots).T, 1)[0]
    lo, hi = np.quantile(slopes, [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])
    out.update(slope=loglog_slope(kept, [w[D] for D in kept]), slope_lo=float(lo), slope_hi=float(hi))
    return out


def p1_table(rows: list[dict], predictions: dict, lr0: float) -> list[dict]:
    """P1 as frozen: for each width series of the standard parametrisation at the default learning
    rate, the slope against the band from half to twice the slope of log r*(D) from the data."""
    p1 = predictions["predictions"]["P1"]
    out = []
    for (task, model, param, depth, lr), by_D in sorted(width_series(rows).items()):
        if param != "sp" or lr != lr0 or task not in p1["per_task"]:
            continue
        info = p1["per_task"][task]
        s = p1_slope(by_D)
        lo, hi = info["pass_band"]
        tested = info["slope_test"] and model in p1["tested_models"]
        same = len(s["D_used"]) >= 2 and len({s["w_star_nearest"][D] for D in s["D_used"]}) == 1
        if len(s["D_used"]) < 2:
            verdict = "not measurable: fewer than 2 D with w* inside the width grid"
        elif not tested:
            verdict = "reported only"
        elif same:
            verdict = "P1 FAILS: w* is the same at every D"
        elif lo <= s["slope"] <= hi:
            verdict = "P1 holds: slope inside the band"
        else:
            verdict = "P1 FAILS: slope outside the band"
        out.append({"task": task, "model": model, "depth": depth, "slope": s["slope"], "slope_lo": s["slope_lo"],
                    "slope_hi": s["slope_hi"], "band_lo": lo, "band_hi": hi,
                    "r_star_slope": info["slope_from_data"], "theory_slope": info["slope_from_theory"],
                    "D_used": " ".join(map(str, s["D_used"])),
                    "D_at_edge": " ".join(f"{D}:{e}" for D, e in s["D_at_edge"].items()),
                    "w_star_by_D": " ".join(f"{D}:{s['w_star'][D]:.0f}" for D in sorted(s["w_star"])),
                    "verdict": verdict})
    return out


def _steps_by_width(rows, task, model, param, depth, D) -> dict:
    out: dict = {}
    for r in rows:
        if (r["task"], r["model"], r["param"], int(r["depth"]), int(r["D"])) == (task, model, param, depth, D):
            out.setdefault(int(r["width"]), set()).add(int(r["steps"]))
    return out


def _steps_text(by_w: dict) -> str:
    sets = {w: "/".join(map(str, sorted(v))) for w, v in sorted(by_w.items())}
    if len(set(sets.values())) == 1:
        return next(iter(sets.values()))
    return " ".join(f"w{w}:{v}" for w, v in sets.items())


def p7_table(rows: list[dict], lr0: float) -> list[dict]:
    """The plateau shift under muP, for each task, model and D with a width series under both
    parametrisations: in width steps of the grid (each a factor of 2), between w* rounded to the
    nearest grid width, and as log2 of the ratio of the fitted w*. matched_steps says whether both
    series ran with the same steps; where only one of them was doubled, the 'before' stage is the
    comparison at matched step counts."""
    s = width_series(rows)
    out = []
    for (task, model, param, depth, lr), by_D in sorted(s.items()):
        if param != "mup" or lr != lr0:
            continue
        sp_keys = [k for k in s if k[:2] == (task, model) and k[2] == "sp" and k[4] == lr0]
        if len(sp_keys) != 1:
            continue
        for D, (xs, _, E) in sorted(by_D.items()):
            if D not in s[sp_keys[0]]:
                continue
            xs0, _, E0 = s[sp_keys[0]][D]
            mup, sp = plateau(xs, E), plateau(xs0, E0)
            st_mup = _steps_by_width(rows, task, model, "mup", depth, D)
            st_sp = _steps_by_width(rows, task, model, "sp", sp_keys[0][3], D)
            shift = int(round(np.log2(mup["w_star_nearest"] / sp["w_star_nearest"])))
            if mup["edge"] == "largest" and sp["edge"] != "largest":
                reading = "muP: no plateau inside the width grid"
            elif abs(shift) <= 1:
                reading = "moves by at most one width step"
            else:
                reading = "moves by more than one width step"
            out.append({"task": task, "model": model, "D": D, "w_star_sp": sp["w_star"], "w_star_mup": mup["w_star"],
                        "edge_sp": sp["edge"], "edge_mup": mup["edge"], "shift_width_steps": shift,
                        "shift_log2": float(np.log2(mup["w_star"] / sp["w_star"])), "steps_sp": _steps_text(st_sp),
                        "steps_mup": _steps_text(st_mup), "matched_steps": st_sp == st_mup, "reading": reading})
    return out


def steps_check(rows: list[dict]) -> list[dict]:
    """The training-length check: at each point a steps_check block ran, the median validation
    error over seeds with twice the steps against the main runs' at the same point."""
    main: dict = {}
    check: dict = {}
    for r in rows:
        if "main" in r["roles"]:
            main.setdefault(point(r), []).append(r)
        if "steps_check" in r["roles"]:
            check.setdefault(point(r), []).append(r)
    out = []
    for pt, rs in sorted(check.items()):
        base = main.get(pt, [])
        task, model, param, width, depth, D, lr = pt
        row = {"task": task, "model": model, "param": param, "width": width, "depth": depth, "D": D, "lr": lr,
               "check_block": rs[0]["check_block"], "from_block": rs[0]["check_from"],
               "axis": rs[0].get("check_axis", "width"), "steps_check": int(rs[0]["steps"]),
               "n_check": len(rs), "n_base": len(base)}
        if not base:
            out.append({**row, "decision": "waiting: no main runs at this point yet"})
            continue
        before = statistics.median(float(r["val_err"]) for r in base)
        after = statistics.median(float(r["val_err"]) for r in rs)
        gain = 1 - after / before
        row.update(steps_base=int(base[0]["steps"]), val_base=before, val_check=after, improvement=gain,
                   decision="double" if gain >= STEPS_THRESHOLD else "no doubling")
        if int(rs[0]["steps"]) != STEPS_FACTOR * int(base[0]["steps"]):
            row["decision"] = f"error: the check has {rs[0]['steps']} steps, the main runs {base[0]['steps']}"
        out.append(row)
    return out


def doubling_plan(rows: list[dict], checks: list[dict]) -> list[dict]:
    """For each check that says double: at every D of that model's series along the check's axis,
    the grid values from the plateau up: from w*(D) (or the saturating depth), fitted to the
    5,000-step runs and rounded up to the grid; every value when it is at the smallest edge."""
    before = stage(rows, "before")
    plan = []
    for c in checks:
        if c["decision"] != "double":
            continue
        axis = c["axis"]
        fixed = c["depth"] if axis == "width" else c["width"]
        by_D = series(before, axis).get((c["task"], c["model"], c["param"], fixed, c["lr"]), {})
        per_D = {}
        for D, (xs, _, E) in sorted(by_D.items()):
            w = hinge_plateau(xs, E.mean(1))
            start = xs[0] if edge(w, xs) == "smallest" else round_up(w, xs)
            per_D[D] = {"x_star": w, "edge": edge(w, xs), "values": [x for x in xs if x >= start]}
        plan.append({**c, "per_D": per_D})
    return plan


def depth_widths(rows: list[dict], tasks: dict, models, lr0: float) -> list[dict]:
    """The depth-block width of each task and model: w* at the task's largest D, from the hinge fit
    to the standard-parametrisation width series (after any width doubling), rounded up to the
    grid. tasks maps each task name to its largest D."""
    s = width_series(stage(rows, "after", "width"))
    out = []
    for task, D_max in sorted(tasks.items()):
        for model in models:
            keys = [k for k in s if k[0] == task and k[1] == model and k[2] == "sp" and k[4] == lr0]
            row = {"task": task, "model": model, "D": D_max}
            if len(keys) != 1 or D_max not in s[keys[0]]:
                out.append({**row, "note": "no complete width series at the largest D yet" if len(keys) <= 1
                            else f"{len(keys)} width series: cannot tell which is the width block"})
                continue
            widths, _, E = s[keys[0]][D_max]
            p = plateau(widths, E)
            note = {"largest": "w* at the largest width: no plateau inside the grid, the largest width is used",
                    "smallest": "w* at the smallest width"}.get(p["edge"], "")
            out.append({**row, "depth_in_width_block": keys[0][3], **p, "width": p["w_star_grid"], "note": note})
    return out
