import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import predict  # noqa: E402
import summarize  # noqa: E402
import sweep  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_smoke_sweep_expands(capsys):
    lines = sweep.main([str(REPO / "configs/sweeps/smoke.yaml"), "--dry-run"])
    assert len(lines) == 2 * 4 * 2 * 2
    assert all(line.startswith("python -m nwidth.train --config") for line in lines)
    assert "GPU-hours" in capsys.readouterr().err


def test_core_and_minimum_sweeps_expand():
    for name in ("core", "minimum"):
        lines = sweep.main([str(REPO / f"configs/sweeps/{name}.yaml"), "--dry-run"])
        assert len(lines) > 100
        # P2 is claimed for both linear-decoder models, so both are in the width blocks.
        assert any("pcanet" in line for line in lines) and any("deeponet" in line for line in lines)


def test_sweep_blocks_split_the_manifest(tmp_path):
    import yaml
    spec = yaml.safe_load((REPO / "configs/sweeps/minimum.yaml").read_text(encoding="utf-8"))
    spec["blocks"] = [b for b in spec["blocks"] if b.get("role") != "doubled"]  # added once the checks have run
    path = str(tmp_path / "minimum.yaml")
    Path(path).write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    every = sweep.main([path, "--dry-run"])
    stage1 = sweep.main([path, "--dry-run", "--blocks", "width,mup,steps_check,steps_check_mup"])
    names = [f"{b}_{t}" for b in ("width_pcanet", "steps_check_pcanet") for t in ("heat1d", "step_adv1d")]
    pcanet = sweep.main([path, "--dry-run", "--blocks", ",".join(names)])
    assert len(pcanet) == 210 + 6 and all("_pcanet_" in line for line in pcanet)
    seeds = sweep.main([path, "--dry-run", "--blocks", "width_seeds"])
    assert len(seeds) == 2 * 7 * 5 * 2 and all(line.endswith(("--seed 3", "--seed 4")) for line in seeds)
    stage2 = sweep.main([path, "--dry-run", "--blocks", "depth,steps_check_depth,depth_seeds"]) + seeds + pcanet
    assert len(stage1) == 630 + 210 + 18 + 6 and sorted(stage1 + stage2) == sorted(every)
    with pytest.raises(SystemExit):
        sweep.main([path, "--dry-run", "--blocks", "nosuchblock"])


def test_sweep_configs_reproduce_run_ids(tmp_path):
    from nwidth.config import load_yaml, resolve, run_id

    lines = sweep.main([str(REPO / "configs/sweeps/smoke.yaml")])
    path = lines[0].split('"')[1]
    assert Path(path).stem == run_id(resolve(load_yaml(path)), 0)


def test_predictions_are_written_once(tmp_path):
    sw = tmp_path / "tiny.yaml"
    sw.write_text(json.dumps({
        "name": "tiny", "task_params": {"*": {"n_x": 64, "pool": 256, "n_val": 32, "n_test": 32},
                                        "heat1d": {"n_modes": 16}},
        "blocks": [{"name": "b", "tasks": ["heat1d", "step_adv1d"], "models": ["fno"],
                    "grid": {"data.D": [32, 128]}}]}))
    out = predict.main(["--sweep", str(sw), "--tag", "test", "--mlp-steps", "200"])
    body = json.loads(out.read_text())
    assert set(body["tasks"]) == {"heat1d", "step_adv1d"}
    rows = body["tasks"]["heat1d"]["per_D"]
    assert [r["D"] for r in rows] == [32, 128]
    assert all(r["regressor"] in ("knn", "ridge", "ridge_prod", "mlp")
               and set(r["r_star_by_tol"]) == {"0.01", "0.02", "0.05"} for r in rows)
    assert "ridge_prod" in rows[0]["min_e_reg_other_regressors_report_only"]  # heat has a scalar input
    assert body["r_star_tolerance"] == 0.02 and "P1" in body["predictions"] and body["sha256"]
    assert body["baseline_change"]["changed_on"] == "2026-12-28" and body["baseline_change"]["evidence"] is None
    assert len(body["tasks"]["heat1d"]["data_sha256"]) == 64
    p2 = body["predictions"]["P2"]
    assert p2["restated_on"] == "2026-12-23" and p2["linear_decoder_models"] == ["deeponet", "pcanet"]
    assert set(p2["reference_e_reg_at_r_star"]["heat1d"]) == {"32", "128"}
    assert predict.verify(out)  # the same data are rebuilt from the sweep's task settings
    with pytest.raises(SystemExit):
        predict.main(["--sweep", str(sw), "--tag", "test"])


def test_p2_check():
    pred = {"created": "x", "predictions": {"P2": {
        **predict.P2_RESTATED,
        "reference_e_reg_at_r_star": {"heat1d": {"64": 0.01}, "step_adv1d": {"64": 0.1}}}}}

    def run(task, model, width, depth, val, seed=0):
        return {"task": task, "model": model, "param": "sp", "lr": 1e-3, "D": 64, "width": width,
                "depth": depth, "seed": seed, "val_err": val}

    rows = [run("step_adv1d", "fno", 16, 4, 0.2), run("step_adv1d", "fno", 64, 4, 0.01),
            run("step_adv1d", "fno", 64, 4, 0.03, seed=1), run("step_adv1d", "fno", 64, 8, 1e-4),
            run("step_adv1d", "deeponet", 64, 3, 0.12), run("heat1d", "deeponet", 64, 3, 0.001),
            run("heat1d", "fno", 64, 4, 0.008), run("step_adv1d", "pcanet", 64, 2, 0.055)]
    got = {(r["task"], r["model"]): r for r in summarize.p2_table(rows, pred)}
    fno = got[("step_adv1d", "fno")]
    assert fno["width"] == 64 and fno["depth"] == 4 and fno["n_seeds"] == 2 and abs(fno["val_err"] - 0.02) < 1e-12
    assert "nonlinear reconstruction" in fno["verdict"]
    assert got[("step_adv1d", "deeponet")]["verdict"] == "P2 holds: within 1.5x"
    heat = got[("heat1d", "deeponet")]["verdict"]
    assert "control violated" in heat and "P2 FAILS" in heat
    assert got[("heat1d", "fno")]["verdict"] == "does not beat the baseline by more than 2x"
    assert got[("step_adv1d", "pcanet")]["verdict"].startswith("P2 not met: beats the baseline by 1.5-2x")


def test_summary_leaves_out_stale_runs():
    from nwidth import paths

    lines = sweep.main([str(REPO / "configs/sweeps/smoke.yaml"), "--dry-run"])
    current = Path(lines[0].split('"')[1]).stem
    for name in (current, "run_from_an_older_smoke_yaml"):
        d = paths.runs_dir() / "smoke" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "final.json").write_text(json.dumps({"task": "heat1d", "model": "fno", "param": "sp", "width": 16,
                                                  "depth": 4, "D": 64, "lr": 1e-3, "seed": 0, "val_err": 0.1}))
    assert len(summarize.collect("smoke")) == 1
