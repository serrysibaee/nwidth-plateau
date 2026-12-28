"""Every path comes from one environment variable, NW_ROOT.

Colab, a laptop and the server differ only in its value. Under it:
  data/         cached task arrays (.npz)
  pdebench/     the downloaded PDEBench HDF5 files
  runs/         one folder per run, grouped by sweep
  sweeps/       resolved run configs and summaries, one folder per sweep
  predictions/  the frozen prediction files
  logs/         launcher logs
"""
from __future__ import annotations

import os
from pathlib import Path

ENV = "NW_ROOT"


def root() -> Path:
    value = os.environ.get(ENV)
    if not value:
        raise SystemExit(
            f"{ENV} is not set. Point it at the folder for data, runs and predictions, "
            f"for example: export {ENV}=/data/nwidth")
    p = Path(value).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _sub(name: str) -> Path:
    p = root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir() -> Path:
    return _sub("data")


def pdebench_dir() -> Path:
    return _sub("pdebench")


def runs_dir() -> Path:
    return _sub("runs")


def sweeps_dir() -> Path:
    return _sub("sweeps")


def predictions_dir() -> Path:
    return _sub("predictions")


def logs_dir() -> Path:
    return _sub("logs")
