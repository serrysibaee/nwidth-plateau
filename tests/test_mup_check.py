"""The muP coordinate check: flat under muP, growing with width under the standard parametrisation."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import mup_check  # noqa: E402


def test_layer_outputs_are_flat_under_mup_and_grow_under_sp():
    torch.manual_seed(0)
    A, U = torch.randn(6, 8, 2, 32), torch.randn(6, 8, 1, 32)
    rows = mup_check.check("step_adv1d", ["fno", "transformer"], [32, 64, 128, 256], A, U, steps=5, seeds=1)
    s = {(r["model"], r["param"], r["layer"]): r["change_slope"] for r in mup_check.slopes(rows)}
    # The transformer's output slope is about -0.28 on this toy problem (4 tokens, random targets); it is
    # 0.03 on step_adv1d itself (scripts/mup_check.py), so the bound here is loose.
    assert all(abs(s[(m, "mup", "model output")]) < 0.4 for m in ("fno", "transformer"))
    for layer in (("fno", "spec.0"), ("transformer", "blocks.0.fc2")):
        model, name = layer
        assert abs(s[(model, "mup", name)]) < 0.25 < 0.4 < s[(model, "sp", name)]
