"""The rules frozen in predictions_2026-12-30_minimum_v2.json: training-length check, P1 slope
reading, P7 at matched steps, depth-block width."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyse  # noqa: E402
import predict  # noqa: E402
import sweep  # noqa: E402
from nwidth import analysis  # noqa: E402
from nwidth.config import load_yaml  # noqa: E402
from nwidth.diagnostics import hinge_plateau  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WIDTHS = [16, 32, 64, 128, 256, 512, 1024]
DS = [64, 256, 1024, 4096, 16384]
DEPTHS = [2, 4, 8, 16, 32]


def curve(w_star, w, level=0.01, slope=1.0):
    return level * max(w_star / w, 1.0) ** slope


def runs(model="fno", task="step_adv1d", param="sp", depth=4, w_star=lambda D: 32 * (D / 64) ** 0.3,
         steps=5000, roles=("main",), widths=WIDTHS, Ds=DS, seeds=(0, 1, 2), scale=1.0, noise=0.02,
         axis="width", width=None, depths=None):
    """Fake runs along width (w_star is the plateau width) or, with axis="depth", along depth at
    one width (w_star is then the saturating depth)."""
    rng = np.random.default_rng(zlib.crc32(repr((model, task, param, steps, axis)).encode()))
    out = []
    for D in Ds:
        for x in (widths if axis == "width" else depths or DEPTHS):
            for s in seeds:
                w, d = (x, depth) if axis == "width" else (width, x)
                out.append({"task": task, "model": model, "param": param, "width": w, "depth": d, "D": D,
                            "lr": 1e-3, "seed": s, "steps": steps, "roles": set(roles),
                            "check_block": "steps_check" if "steps_check" in roles else None,
                            "check_from": axis if "steps_check" in roles else None,
                            "check_axis": axis if "steps_check" in roles else None,
                            "doubled_axes": {axis} if "doubled" in roles else set(),
                            "val_err": scale * curve(w_star(D), x) * np.exp(rng.normal(0, noise))})
    return out


def test_hinge_tie_in_the_first_interval_is_flagged_as_the_smallest_width():
    e = np.array([0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])  # only the smallest width is on the falling line
    w = hinge_plateau(WIDTHS, e)
    assert 16 < w < 17 and analysis.edge(w, WIDTHS) == "smallest"
    assert analysis.edge(90, WIDTHS) == "" and analysis.edge(800, WIDTHS) == "largest"
    assert analysis.round_up(90, WIDTHS) == 128 and analysis.round_up(128.0000001, WIDTHS) == 128


def test_check_blocks_differ_from_the_width_block_only_in_steps():
    spec = load_yaml(REPO / "configs/sweeps/minimum.yaml")
    by_block: dict = {}
    for cfg, seed, block, _ in sweep.expand(spec, dedup=False):
        by_block.setdefault(block, {})[(cfg["task"]["name"], cfg["model"]["name"], cfg["train"]["param"],
                                        cfg["model"]["width"], cfg["model"]["depth"], cfg["data"]["D"], seed)] = cfg
    for check, source in (("steps_check", "width"), ("steps_check_mup", "mup"), ("steps_check_depth", "depth")):
        assert len(by_block[check]) == {"steps_check": 18, "steps_check_mup": 6, "steps_check_depth": 12}[check]
        for key, cfg in by_block[check].items():
            assert (key[4] == 32 if check == "steps_check_depth" else key[3] == 1024) and key[5] == 16384
            base = by_block[source][key]
            assert cfg["train"]["steps"] == 2 * base["train"]["steps"] == 10000
            same = json.loads(json.dumps(cfg))
            same["train"]["steps"] = base["train"]["steps"]
            assert same == json.loads(json.dumps(base))


def test_grid_lists_and_task_model_overrides():
    spec = {"name": "t", "blocks": [
        {"name": "a", "tasks": ["heat1d", "step_adv1d"], "models": ["fno"], "grid": {"model.width": [16]},
         "seeds": [0]},
        {"name": "b", "from": "a", "task_model_overrides": {"heat1d": {"fno": {"model.depth": 7}}},
         "grid": [{"model.width": [32], "data.D": [64]}, {"model.width": [64, 128], "data.D": "largest_from_task"}]}]}
    got = [(c["task"]["name"], c["model"]["width"], c["model"]["depth"], c["data"]["D"], b)
           for c, _, b, _ in sweep.expand(spec)]
    b = [g for g in got if g[-1] == "b"]
    assert len(b) == 2 * 3
    assert {g[2] for g in b if g[0] == "heat1d"} == {7} and {g[2] for g in b if g[0] == "step_adv1d"} == {4}
    assert {g[3] for g in b if g[1] in (64, 128)} == {16384}
    with pytest.raises(ValueError):
        list(sweep.expand({"name": "t", "blocks": [{"name": "b", "from": "nope", "grid": {}}]}))


def test_stage_before_and_after():
    main = runs()
    check = runs(Ds=[16384], widths=[1024], steps=10000, roles=("steps_check", "doubled"), scale=0.5)
    doubled = runs(Ds=[64], widths=[512, 1024], steps=10000, roles=("doubled",), scale=0.5)
    rows = main + check + doubled
    assert analysis.stage(rows, "before") == main
    after = analysis.stage(rows, "after")
    assert len(after) == len(main)
    assert {r["steps"] for r in after if r["D"] == 64 and r["width"] >= 512} == {10000}
    assert {r["steps"] for r in after if r["D"] == 64 and r["width"] < 512} == {5000}
    assert {r["steps"] for r in after if r["D"] == 16384 and r["width"] == 1024} == {10000}


def test_steps_check_and_doubling_plan():
    q = 0.005  # seed noise; at 2% and 3 seeds a true 3% gain passes 5% about one time in four
    rows = runs(noise=q) + runs(model="deeponet", depth=3, noise=q)
    rows += runs(Ds=[16384], widths=[1024], steps=10000, roles=("steps_check",), scale=0.97, noise=q)  # 3% better
    rows += runs(model="deeponet", depth=3, Ds=[16384], widths=[1024], steps=10000, roles=("steps_check",),
                 scale=0.8, noise=q)  # 20% better
    checks = {c["model"]: c for c in analysis.steps_check(rows)}
    assert checks["fno"]["decision"] == "no doubling" and checks["deeponet"]["decision"] == "double"
    assert abs(checks["deeponet"]["improvement"] - 0.2) < 0.05
    plan = analysis.doubling_plan(rows, list(checks.values()))
    assert [p["model"] for p in plan] == ["deeponet"]
    assert plan[0]["values"] == WIDTHS and plan[0]["Ds"] == DS  # every width at every D
    # The doubled blocks the plan writes are valid sweep blocks with twice the steps.
    spec = load_yaml(REPO / "configs/sweeps/minimum.yaml")
    spec["blocks"] = [b for b in spec["blocks"] if b.get("role") != "doubled"]  # added once the checks have run
    text, names = analyse.doubled_yaml(plan, {b["name"]: b for b in sweep.resolve_blocks(spec)})
    import yaml
    new = {**spec, "blocks": spec["blocks"] + yaml.safe_load("blocks:\n" + text)["blocks"]}
    got = [(c["model"]["name"], c["train"]["steps"], c["model"]["width"], c["data"]["D"])
           for c, _, b, _ in sweep.expand(new, dedup=False) if b == names[0]]
    assert names == ["doubled_width_step_adv1d_deeponet"] and {g[:2] for g in got} == {("deeponet", 10000)}
    assert {(g[2], g[3]) for g in got} == {(w, D) for w in WIDTHS for D in DS} and len(got) == 7 * 5 * 3


def test_seeds_added_later_do_not_change_a_training_length_decision():
    rows = runs(noise=0.0) + runs(Ds=[16384], widths=[1024], steps=10000, roles=("steps_check",), scale=0.9, noise=0.0)
    late = runs(seeds=(3, 4), scale=0.5, noise=0.0)
    a, b = analysis.steps_check(rows)[0], analysis.steps_check(rows + late)[0]
    assert a["decision"] == b["decision"] == "double" and a["improvement"] == b["improvement"] and b["n_base"] == 3
    assert {r["n_seeds"] for r in analysis.plateaus(analysis.stage(rows + late, "before"))} == {5}


def test_doubling_pcanet_keeps_its_ridge_per_D():
    import yaml
    spec = load_yaml(REPO / "configs/sweeps/minimum.yaml")
    spec["blocks"] = [b for b in spec["blocks"] if not b["name"].startswith("doubled_width_pcanet")]
    blocks = {b["name"]: b for b in sweep.resolve_blocks(spec)}
    plan = [{"task": "step_adv1d", "model": "pcanet", "param": "sp", "from_block": "width_pcanet_step_adv1d",
             "axis": "width", "width": 1024, "depth": 3, "D": 16384, "improvement": 0.2, "steps_check": 10000,
             "values": WIDTHS, "Ds": DS}]
    text, names = analyse.doubled_yaml(plan, blocks)
    new = {**spec, "blocks": spec["blocks"] + yaml.safe_load("blocks:\n" + text)["blocks"]}
    ridge: dict = {}
    for c, seed, b, _ in sweep.expand(new, dedup=False):
        if b in (names[0], "width_pcanet_step_adv1d"):
            ridge.setdefault(b, {})[(c["model"]["width"], c["data"]["D"], seed)] = float(c["model"]["ridge"])
            assert c["train"]["steps"] == (10000 if b == names[0] else 5000)
    assert ridge[names[0]] == ridge["width_pcanet_step_adv1d"] and len(ridge[names[0]]) == 7 * 5 * 3


def test_pcanet_ridge_is_one_value_per_task_and_D():
    import pcanet_ridge
    err = {0.0: {16: 0.1, 1024: 0.9}, 1e-5: {16: 0.2, 1024: 0.2}}  # width 16 alone would pick 0
    rs = [{"task": "heat1d", "D": 64, "width": w, "ridge": r, "err": e} for r, by in err.items() for w, e in by.items()]
    got = pcanet_ridge.choose(rs, [16, 1024], [0.0, 1e-5])
    assert len(got) == 1 and got[0]["ridge"] == 1e-5
    with pytest.raises(SystemExit):
        pcanet_ridge.choose(rs[:-1], [16, 1024], [0.0, 1e-5])


def test_w_star_is_the_smallest_width_within_seed_noise_of_the_best():
    # The error falls to width 64 and rises again, as at small D: the hinge fit is far off, the definition is not.
    mean = np.array([0.4, 0.2, 0.1, 0.101, 0.3, 1.0, 3.0])
    E = mean[:, None] * np.array([0.98, 1.0, 1.02])
    p = analysis.plateau(WIDTHS, E)
    assert p["w_star"] == p["best"] == 64 and p["edge"] == "" and p["hinge_grid"] != 64
    E[1] = [0.1, 0.101, 0.102]  # width 32 is now within one standard deviation (0.002) of the best
    assert analysis.plateau(WIDTHS, E)["w_star"] == 32
    # Every reading uses it: here the depth-block width.
    rows = [{**r, "val_err": mean[WIDTHS.index(r["width"])] * (0.98 + 0.02 * r["seed"])} for r in runs()]
    got = analysis.depth_widths(rows, {"step_adv1d": 16384}, ["fno"], 1e-3)[0]
    assert got["width"] == 64 and got["width_hinge"] != 64


def test_after_a_doubling_each_curve_has_one_step_count():
    rows = runs() + runs(steps=10000, roles=("doubled",), scale=0.8)
    assert {r["steps"] for r in analysis.plateaus(analysis.stage(rows, "after"))} == {"10000"}
    assert {r["steps"] for r in analysis.plateaus(analysis.stage(rows, "before"))} == {"5000"}


def test_depth_check_doubles_every_depth_and_after_is_per_axis():
    # No noise: with 3 seeds the definition of w* overshoots a flat plateau in part of the noisy draws.
    width = runs(noise=0.0)  # the width block, FNO at depth 4
    depth = runs(axis="depth", width=128, w_star=lambda D: 8.0, noise=0.0)  # saturates at depth 8; shares depth 4, w128
    depth = [r for r in depth if r["depth"] != 4]
    check = runs(axis="depth", width=128, depths=[32], Ds=[16384], steps=10000, roles=("steps_check",), scale=0.8,
                 w_star=lambda D: 8.0)
    rows = width + depth + check
    c = analysis.steps_check(rows)
    assert len(c) == 1 and c[0]["axis"] == "depth" and c[0]["decision"] == "double"
    plan = analysis.doubling_plan(rows, c)
    assert plan[0]["Ds"] == DS and plan[0]["values"] == DEPTHS  # with depth 4, shared with the width block
    sat = {r["D"]: r for r in analysis.plateaus(analysis.stage(rows, "before", "depth"), "depth")}
    assert set(sat) == set(DS) and all(2 <= r["w_star"] <= 12 for r in sat.values())
    assert sat[16384]["edge"] == "" and 4 < sat[16384]["w_star"] <= 8  # the width curve is not flat at w128 there
    # A width doubling that covers w128 must not enter the depth series, nor a depth doubling the width series.
    wd = runs(Ds=[64], widths=[128, 256, 512, 1024], steps=10000, roles=("doubled",), scale=0.5)
    dd = runs(axis="depth", width=128, depths=[4, 8, 16, 32], Ds=[64], steps=10000, roles=("doubled",), scale=0.5)
    rows += wd + dd
    along_w = analysis.stage(rows, "after", "width")
    along_d = analysis.stage(rows, "after", "depth")
    pick = lambda rs, w, d: {r["steps"] for r in rs if r["D"] == 64 and r["width"] == w and r["depth"] == d}  # noqa: E731
    assert pick(along_w, 128, 4) == {10000} and pick(along_w, 128, 8) == {5000}
    assert pick(along_d, 128, 4) == {10000} and pick(along_d, 128, 8) == {10000} and pick(along_d, 256, 4) == {5000}
    assert pick(analysis.stage(width + depth + check + dd, "after", "width"), 128, 4) == {5000}


def test_p7_reports_shift_and_matched_steps():
    sp = runs(w_star=lambda D: 64.0, noise=0.0)
    mup = runs(param="mup", w_star=lambda D: 128.0, noise=0.0)
    mup_doubled = runs(param="mup", widths=[128, 256, 512, 1024], steps=10000, roles=("doubled",),
                       w_star=lambda D: 128.0, scale=0.9)
    rows = sp + mup + mup_doubled
    after = {r["D"]: r for r in analysis.p7_table(analysis.stage(rows, "after"), 1e-3)}
    before = {r["D"]: r for r in analysis.p7_table(analysis.stage(rows, "before"), 1e-3)}
    assert set(after) == set(before) == set(DS)
    for r in before.values():
        assert r["shift_width_steps"] == 1 and r["matched_steps"] and r["reading"] == "moves by at most one width step"
        assert r["steps_sp"] == r["steps_mup"] == "5000"
    assert not any(r["matched_steps"] for r in after.values())
    assert after[64]["steps_mup"] == "w16:5000 w32:5000 w64:5000 w128:10000 w256:10000 w512:10000 w1024:10000"
    far = runs(param="mup", w_star=lambda D: 5000.0)
    r = analysis.p7_table(sp + far, 1e-3)[0]
    assert r["edge_mup"] == "largest" and r["reading"] == "muP: no plateau inside the width grid"


def test_p1_slope_band_edges_and_interval():
    pred = predict.from_frozen(REPO / "predictions/predictions_2026-12-28_minimum.json")
    p1 = pred["predictions"]["P1"]["per_task"]
    assert abs(p1["step_adv1d"]["pass_band"][0] - 0.142) < 0.001 and abs(p1["step_adv1d"]["pass_band"][1] - 0.568) < 0.001
    assert p1["step_adv1d"]["slope_test"] and not p1["heat1d"]["slope_test"]
    # Plateau at 48 (D/64)^0.3, except at the largest D, where it is beyond the grid.
    rows = runs(w_star=lambda D: 5000 if D == 16384 else 48 * (D / 64) ** 0.3, noise=0.0)
    rows += runs(model="transformer", depth=6, w_star=lambda D: 64.0, noise=0.0)  # the same at every D
    rows += runs(task="heat1d", w_star=lambda D: 64.0)
    got = {(r["task"], r["model"]): r for r in analysis.p1_table(rows, pred, 1e-3)}
    fno = got[("step_adv1d", "fno")]
    assert fno["D_at_edge"] == "16384:largest" and fno["D_used"] == "64 256 1024 4096"
    assert abs(fno["slope"] - 0.3) < 0.08 and fno["slope_lo"] <= fno["slope"] <= fno["slope_hi"]
    assert fno["verdict"] == "P1 holds: slope inside the band"
    assert got[("step_adv1d", "transformer")]["verdict"] == "P1 FAILS: w* is the same at every D"
    assert got[("heat1d", "fno")]["verdict"] == "reported only"


def test_depth_width_at_the_largest_D():
    rows = runs(w_star=lambda D: 32 * (D / 64) ** 0.3) + runs(model="transformer", depth=6, w_star=lambda D: 5000)
    got = {r["model"]: r for r in analysis.depth_widths(rows, {"step_adv1d": 16384}, ["fno", "transformer"], 1e-3)}
    assert got["fno"]["width"] == analysis.round_up(got["fno"]["w_star"], WIDTHS) == 256  # 32 * 256^0.3 = 168
    assert got["transformer"]["width"] == 1024 and "no plateau" in got["transformer"]["note"]


def test_new_predictions_file_from_the_frozen_one(tmp_path):
    src = REPO / "predictions/predictions_2026-12-28_minimum.json"
    old = predict.read_frozen(src)
    out = predict.main(["--from", str(src), "--tag", "fromtest", "--force"])
    new = predict.read_frozen(out)
    assert new["results_from"] == {"file": src.name, "sha256": old["sha256"], "created": old["created"]}
    assert new["tasks"] == old["tasks"] and new["baseline_change"] == old["baseline_change"]
    assert new["predictions"]["P2"] == old["predictions"]["P2"]
    assert new["training_length"] == predict.TRAINING_LENGTH and new["depth_width"] == predict.DEPTH_WIDTH
    assert new["predictions"]["P1"]["reading"] == predict.P1_READING
    bad = tmp_path / "changed.json"
    bad.write_text(src.read_text(encoding="utf-8").replace('"r_star": 16', '"r_star": 15', 1), encoding="utf-8")
    with pytest.raises(SystemExit):
        predict.read_frozen(bad)
