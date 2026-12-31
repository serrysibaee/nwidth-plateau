import csv
import json

import numpy as np
import pytest
import yaml

from nwidth import train
from nwidth.config import component
from nwidth.datasets import load_task
from nwidth.svd import spectrum
from tests.conftest import TINY


def write_cfg(tmp_path, model, **train_over):
    cfg = {"sweep": "test", "task": {"name": "heat1d", **TINY, "n_modes": 16}, "model": model,
           "data": {"D": 64},
           "train": {"steps": 20, "batch_size": 16, "eval_every": 5, "ckpt_every": 5, **train_over}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def read_metrics(run_dir):
    with open(run_dir / "metrics.csv", newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("model", [
    {"name": "fno", "width": 8, "depth": 2, "modes": 8},
    {"name": "transformer", "width": 16, "depth": 1, "patch": 8, "head_dim": 8},
    {"name": "deeponet", "width": 8, "depth": 2, "hidden": 16},
    {"name": "nomad", "width": 16, "depth": 2, "latent": 4},
])
def test_run_writes_everything_and_skips_when_done(tmp_path, model):
    cfg = write_cfg(tmp_path, model)
    rd = tmp_path / "run"
    assert train.main(["--config", str(cfg), "--seed", "0", "--run-dir", str(rd)]) == "done"
    for f in ("config.yaml", "meta.json", "metrics.csv", "final.json", "model.pt", "DONE"):
        assert (rd / f).exists(), f
    assert not (rd / "ckpt.pt").exists()
    final = json.loads((rd / "final.json").read_text())
    assert np.isfinite(final["val_err"]) and final["train_err"] >= 0
    assert [int(r["step"]) for r in read_metrics(rd)] == [5, 10, 15, 20]
    assert train.main(["--config", str(cfg), "--seed", "0", "--run-dir", str(rd)]) == "skipped"


def test_inner_split_uses_only_the_training_cases_of_the_run(tmp_path, monkeypatch):
    cfg = write_cfg(tmp_path, {"name": "pcanet", "width": 8, "depth": 2, "r_out": 4})
    raw = yaml.safe_load(cfg.read_text())
    raw["data"]["inner_split"] = True
    cfg.write_text(yaml.safe_dump(raw))
    real = train.load_task

    def no_validation(task):
        d = dict(real(task))
        for k in ("val_a", "val_u", "test_a", "test_u"):
            d[k] = np.full_like(d[k], np.nan)  # any use would make the error NaN
        return d

    monkeypatch.setattr(train, "load_task", no_validation)
    rd = tmp_path / "inner"
    assert train.main(["--config", str(cfg), "--seed", "0", "--run-dir", str(rd)]) == "done"
    final = json.loads((rd / "final.json").read_text())
    assert np.isfinite(final["val_err"]) and final["D"] == 64


def test_killed_run_resumes_to_the_same_result(tmp_path):
    cfg = write_cfg(tmp_path, {"name": "fno", "width": 8, "depth": 2, "modes": 8}, ckpt_every=10)
    a, b = tmp_path / "straight", tmp_path / "killed"
    train.main(["--config", str(cfg), "--run-dir", str(a)])
    assert train.main(["--config", str(cfg), "--run-dir", str(b), "--stop-after", "7"]) == "stopped"
    assert (b / "ckpt.pt").exists() and not (b / "DONE").exists()
    assert train.main(["--config", str(cfg), "--run-dir", str(b)]) == "done"
    fa, fb = (json.loads((d / "final.json").read_text()) for d in (a, b))
    assert fb["val_err"] == pytest.approx(fa["val_err"], rel=1e-5)
    assert [r["step"] for r in read_metrics(b)] == [r["step"] for r in read_metrics(a)]


def test_mup_run(tmp_path):
    cfg = write_cfg(tmp_path, {"name": "transformer", "width": 32, "depth": 2, "patch": 8, "head_dim": 8},
                    param="mup", base_width=16)
    assert train.main(["--config", str(cfg), "--run-dir", str(tmp_path / "r")]) == "done"


def test_pcanet_respects_result_1_bound(tmp_path):
    """No rank-r linear reconstruction beats the best rank-(r+1) subspace of the validation set."""
    r = 4
    cfg = write_cfg(tmp_path, {"name": "pcanet", "width": 32, "depth": 2, "r_in": 8, "r_out": r}, steps=200)
    rd = tmp_path / "pca"
    train.main(["--config", str(cfg), "--run-dir", str(rd)])
    final = json.loads((rd / "final.json").read_text())
    val_u = load_task(component("tasks", {"name": "heat1d", **TINY, "n_modes": 16}))["val_u"]
    _, tail = spectrum(val_u)
    # Outputs are mean + span(r basis vectors) in raw units: at most an (r+1)-dim linear space.
    assert final["val_err"] >= tail[r + 1] - 1e-9
    assert final["val_err"] >= final["pcanet_val_floor"] - 1e-9
