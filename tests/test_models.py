import pytest
import torch

from nwidth.models import build_model
from nwidth.param import mup_roles, param_groups

CASES = [
    ("fno", {"width": 8, "depth": 2, "modes": 4, "proj_hidden": 16}),
    ("transformer", {"width": 16, "depth": 2, "patch": 4, "head_dim": 8}),
    ("deeponet", {"width": 8, "depth": 2, "hidden": 16}),
    ("pcanet", {"width": 16, "depth": 2, "r_in": 4, "r_out": 4}),
    ("pcanet", {"width": 16, "depth": 2, "r_out": 4}),  # every input direction
    ("nomad", {"width": 16, "depth": 2, "latent": 3}),
]


def test_pcanet_every_input_direction_and_ridge():
    torch.manual_seed(0)
    a, u = torch.randn(6, 2, 32), torch.randn(6, 1, 32)
    m = build_model({"name": "pcanet", "width": 16, "depth": 2, "r_out": 4, "ridge": 1e-3}, 2, 1, (32,))
    assert m.r_in == 64  # c_in x points, below r_in_max
    m.setup(a, u)
    assert int(m.in_rank_used) == 5  # the rank of 6 centred cases
    expected = 1e-3 * sum((p ** 2).sum() for p in m.mlp.parameters() if p.ndim >= 2)
    torch.testing.assert_close(m.penalty(), expected)
    m0 = build_model({"name": "pcanet", "width": 16, "depth": 2, "r_out": 4, "ridge": 0.0}, 2, 1, (32,))
    assert m0.penalty() is None


@pytest.mark.parametrize("grid", [(32,), (16, 16)])
@pytest.mark.parametrize("name,kw", CASES)
def test_forward_backward_features(name, kw, grid):
    torch.manual_seed(0)
    a = torch.randn(6, 2, *grid)
    u = torch.randn(6, 1, *grid)
    m = build_model({"name": name, **kw}, 2, 1, grid)
    if hasattr(m, "setup"):
        m.setup(a, u)
    out, feats = m(a, return_features=True)
    assert out.shape == u.shape
    assert feats.ndim == 3 and feats.shape[0] == 6
    torch.nn.functional.mse_loss(out, u).backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("grid", [(32,), (16, 16)])
def test_patchify_roundtrip(grid):
    m = build_model({"name": "transformer", "width": 16, "depth": 1, "patch": 4, "head_dim": 8}, 3, 3, grid)
    x = torch.randn(2, 3, *grid)
    torch.testing.assert_close(m.unpatchify(m.patchify(x), 3), x)


def test_fno_matches_spectral_truncation():
    """With the pointwise path off, a Fourier layer acts only on the kept modes."""
    m = build_model({"name": "fno", "width": 4, "depth": 1, "modes": 3}, 1, 1, (32,))
    x = torch.randn(2, 4, 32)
    y = m.spec[0](x)
    yf = torch.fft.rfft(y)
    assert torch.allclose(yf[..., 3:], torch.zeros_like(yf[..., 3:]), atol=1e-5)


@pytest.mark.parametrize("shape", [(64, 2, 256), (32, 2, 32, 32)])
def test_fno_is_the_same_on_cpu_and_gpu(shape):
    """cuFFT's inverse transform differs from the CPU's on large inputs unless the zero frequency is real."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    torch.manual_seed(0)
    cpu = build_model({"name": "fno", "width": 128, "depth": 2, "modes": 8}, 2, 1, shape[2:])
    gpu = build_model({"name": "fno", "width": 128, "depth": 2, "modes": 8}, 2, 1, shape[2:])
    gpu.load_state_dict(cpu.state_dict())
    gpu.cuda()
    x = torch.randn(shape)
    y, z = cpu(x), gpu(x.cuda())
    torch.testing.assert_close(z.cpu(), y, rtol=1e-3, atol=1e-5)
    y.pow(2).mean().backward()
    z.pow(2).mean().backward()
    for p, q in zip(cpu.parameters(), gpu.parameters()):
        torch.testing.assert_close(q.grad.cpu(), p.grad, rtol=1e-2, atol=1e-5)


@pytest.mark.parametrize("n", [15, 16])
def test_irfft_ignores_the_imaginary_zero_and_nyquist_frequencies(n):
    from nwidth.models.fno import _irfft
    x = torch.randn(3, n // 2 + 1, dtype=torch.complex64)
    torch.testing.assert_close(_irfft(x, n), torch.fft.irfft(x, n=n))
    x2 = torch.randn(3, 8, n // 2 + 1, dtype=torch.complex64)
    torch.testing.assert_close(_irfft(torch.fft.ifft(x2, dim=-2), n), torch.fft.irfft2(x2, s=(8, n)))


def test_mup_roles_and_groups():
    def build(**over):
        return build_model({"name": "fno", "width": 64, "depth": 2, "modes": 4, **over}, 2, 1, (32,))

    m = build()
    with torch.device("meta"):
        probe = build(width=32)
    roles = mup_roles(m, probe)
    assert roles["lift.weight"] == "input" and roles["lift.bias"] == "input"
    assert roles["spec.0.weight"] == "hidden" and roles["pw.1.weight"] == "hidden"
    assert roles["proj1.weight"] == "output" and roles["proj2.weight"] == "finite"

    tcfg = {"lr": 1e-3, "param": "mup", "base_width": 32, "base_depth": 2, "depth_mup": False}
    groups = param_groups(m, tcfg, {"name": "fno", "width": 64, "depth": 2}, build)
    scales = {g["role"]: g["lr_scale"] for g in groups}
    assert scales["hidden"] == 0.5 and scales["output"] == 0.5 and scales["input"] == 1.0
    assert torch.count_nonzero(m.proj1.weight) == 0  # zero readout init

    def tbuild(**over):
        return build_model({"name": "transformer", "width": 64, "depth": 2, "patch": 4, "head_dim": 16, **over},
                           2, 1, (32,))

    t = tbuild()
    with torch.device("meta"):
        roles = mup_roles(t, tbuild(width=32))
    assert roles["head.weight"] == "output" and roles["pos"] == "input"
    assert roles["blocks.0.qkv.weight"] == "hidden" and roles["embed.weight"] == "input"
