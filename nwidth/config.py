"""Load, merge and resolve run configs.

A run config names a task and a model, either by file name (configs/tasks/<name>.yaml,
configs/models/<name>.yaml) or as a dict with a `name` key plus overrides. It also
sets the data size and the training settings, and configs/defaults.yaml fills in the
rest. `resolve` returns the complete config, which is written into every run folder,
so any run can be repeated from that file alone.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"

_FLOAT = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$")
# Settings that change how a run executes but not what it computes. They are left
# out of the run id, so moving a run between machines keeps its folder.
_EXEC_ONLY = {"device", "compile", "ckpt_every"}


def _coerce(x):
    """PyYAML reads 1e-3 as a string (YAML 1.1 wants 1.0e-3); read it as a float."""
    if isinstance(x, dict):
        return {k: _coerce(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_coerce(v) for v in x]
    if isinstance(x, str) and _FLOAT.match(x):
        return float(x)
    return x


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return _coerce(yaml.safe_load(f) or {})


def parse_value(text: str):
    """Parse a command-line value such as 64, 1e-3, true or [1, 2]."""
    return _coerce(yaml.safe_load(text))


def deep_merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, key: str, value) -> None:
    """set_dotted(cfg, "model.width", 64). A component given as a name becomes {name: ...}."""
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        cur = d.get(p)
        if isinstance(cur, str):
            cur = {"name": cur}
        elif not isinstance(cur, dict):
            cur = {}
        d[p] = cur
        d = cur
    d[parts[-1]] = value


def component(kind: str, spec) -> dict:
    """Load configs/<kind>/<name>.yaml and apply the overrides in spec."""
    if isinstance(spec, str):
        spec = {"name": spec}
    path = CONFIGS / kind / f"{spec['name']}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in (CONFIGS / kind).glob("*.yaml"))
        raise ValueError(f"unknown {kind[:-1]} {spec['name']!r}; known: {known}")
    return deep_merge(load_yaml(path), spec)


def resolve(cfg: dict) -> dict:
    out = deep_merge(load_yaml(CONFIGS / "defaults.yaml"), cfg)
    out["task"] = component("tasks", out["task"])
    out["model"] = component("models", out["model"])
    return out


def run_id(cfg: dict, seed: int) -> str:
    """A readable name plus a hash of everything that changes the result."""
    t, m, tr = cfg["task"], cfg["model"], cfg["train"]
    key = {k: v for k, v in cfg.items() if k not in ("seed", "sweep")}
    key["train"] = {k: v for k, v in tr.items() if k not in _EXEC_ONLY}
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:8]
    return (f"{t['name']}_{m['name']}_w{m['width']}_L{m['depth']}_D{cfg['data']['D']}"
            f"_lr{tr['lr']:g}_{tr['param']}_s{seed}_{h}")
