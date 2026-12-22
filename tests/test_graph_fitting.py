"""Graph-fitting dispatch implementations preserve generic MLP semantics."""

import pytest
import torch
import torch.nn.functional as F

from deepmd_musa_replay import register_deepmd_ops
from deepmd_musa_replay.graph_fitting import (
    graph_fitting,
    graph_fitting_backward,
    graph_fitting_energy_gradient,
)
from deepmd_musa_replay import graph_fitting_triton


def _assert_max_relative(actual, expected):
    diff = (actual - expected).abs().to(torch.float32)
    scale = expected.abs().to(torch.float32).max().clamp_min(1e-12)
    max_abs = diff.max().item() if diff.numel() else 0.0
    max_rel = (diff.max() / scale).item() if diff.numel() else 0.0
    assert max_rel < 1e-5, f"max_rel={max_rel:.3e} max_abs={max_abs:.3e}"


@pytest.mark.parametrize("act", [0, 1])
def test_forward_backward_and_tiled_energy_gradient(act):
    torch.manual_seed(17 + act)
    x = torch.randn(7, 4)
    ws = [torch.randn(4, 8), torch.randn(8, 8)]
    bs = [torch.randn(8), torch.empty(0)]
    residuals = [0, 1]
    head, head_bias = torch.randn(8), torch.randn(1)
    atom_bias, atype = torch.randn(3, dtype=torch.float64), torch.randint(3, (7,))
    seed = torch.randn(7, dtype=torch.float64)

    ref_x = x.clone().requires_grad_()
    h = ref_x
    for w, b, residual in zip(ws, bs, residuals):
        z = h @ w
        if b.numel():
            z = z + b
        y = z.tanh() if act == 0 else F.silu(z)
        h = y + h if residual and y.shape == h.shape else y
    ref_e = (h @ head[:, None] + head_bias).double() + atom_bias[atype, None]
    ref_dx, = torch.autograd.grad((ref_e[:, 0] * seed).sum(), ref_x)

    energy, saved = graph_fitting(x, atype, ws, bs, residuals, head, head_bias,
                                  atom_bias, act)
    dx = graph_fitting_backward(seed, saved, ws, bs, residuals, head, act)
    _assert_max_relative(energy, ref_e)
    _assert_max_relative(dx, ref_dx)

    inplace = x.clone()
    tiled = graph_fitting_energy_gradient(
        inplace, atype, ws, bs, residuals, head, head_bias, atom_bias, act, seed, 3
    )
    _assert_max_relative(tiled, ref_e)
    _assert_max_relative(inplace, ref_dx)


def test_noncontiguous_fp64_inputs_are_normalized_and_saved_is_fp32():
    torch.manual_seed(29)
    x = torch.randn(5, 8, dtype=torch.float64)[:, ::2]
    ws = [torch.randn(4, 6, dtype=torch.float64).t().contiguous().t()]
    bs = [torch.randn(6, dtype=torch.float64)]
    head = torch.randn(6, dtype=torch.float64)
    atom_bias = torch.randn(2, dtype=torch.float64)
    atype = torch.randint(2, (10,))[::2]
    seed = torch.randn(10, dtype=torch.float64)[::2]

    energy, saved = graph_fitting(x, atype, ws, bs, [0], head,
                                  torch.empty(0, dtype=torch.float64), atom_bias, 0)
    dx = graph_fitting_backward(seed, saved, ws, bs, [0], head, 0)
    assert saved.dtype == torch.float32
    assert dx.dtype == torch.float32
    assert energy.dtype == torch.float64
    assert energy.shape == (5, 1)

    inplace = x.clone()
    result = graph_fitting_energy_gradient(
        inplace, atype, ws, bs, [0], head, torch.empty(0, dtype=torch.float64),
        atom_bias, 0, seed, 2,
    )
    assert result.shape == (5, 1)
    assert inplace.dtype == torch.float64
    assert torch.isfinite(inplace).all()


def test_triton_atom_count_is_runtime_argument():
    # Inspect annotations in source because Triton is optional on CPU hosts.
    from pathlib import Path
    code = Path(graph_fitting_triton.__file__).read_text()
    signatures = [
        line for line in code.splitlines()
        if "def _forward(" in line or "def _backward(" in line
    ]
    assert len(signatures) == 2
    assert all("N: int" in line and "N: tl.constexpr" not in line for line in signatures)


@pytest.mark.parametrize("act", [0, 1])
def test_musa_triton_mlp_matches_eager(act):
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("MUSA device unavailable")
    device = torch.device("musa")
    torch.manual_seed(31 + act)
    x = torch.randn(257, 144, device=device)
    ws = [torch.randn(144, 192, device=device), torch.randn(192, 192, device=device)]
    bs = [torch.empty(0, device=device), torch.randn(192, device=device)]
    residuals = [0, 1]
    head = torch.randn(192, device=device)
    head_bias = (
        torch.empty(0, device=device) if act == 0 else torch.randn(1, device=device)
    )
    atom_bias = torch.randn(2, dtype=torch.float64, device=device)
    atype = torch.randint(2, (257,), device=device)
    seed = torch.randn(257, dtype=torch.float64, device=device)

    ref_x = x.clone().requires_grad_()
    h = ref_x
    for w, b, residual in zip(ws, bs, residuals):
        z = h @ w
        if b.numel():
            z = z + b
        y = z.tanh() if act == 0 else F.silu(z)
        h = y + h if residual and y.shape == h.shape else y
    ref_e = h @ head[:, None]
    if head_bias.numel():
        ref_e = ref_e + head_bias
    ref_e = ref_e.double() + atom_bias[atype, None]
    ref_dx, = torch.autograd.grad(ref_e[:, 0], ref_x, seed)

    implementations = register_deepmd_ops()
    assert {
        "graph_fitting", "graph_fitting_backward", "graph_fitting_energy_gradient"
    } <= implementations.keys()
    energy, saved = implementations["graph_fitting"](
        x, atype, ws, bs, residuals, head, head_bias, atom_bias, act
    )
    dx = implementations["graph_fitting_backward"](
        seed, saved, ws, bs, residuals, head, act
    )
    _assert_max_relative(energy, ref_e)
    _assert_max_relative(dx, ref_dx)

    for dtype in (torch.float32, torch.float64):
        cpu_x = x.detach().cpu().to(dtype).requires_grad_()
        cpu_ws = [w.detach().cpu().to(dtype) for w in ws]
        cpu_bs = [b.detach().cpu().to(dtype) for b in bs]
        cpu_h = cpu_x
        for w, b, residual in zip(cpu_ws, cpu_bs, residuals):
            z = cpu_h @ w
            if b.numel():
                z = z + b
            y = z.tanh() if act == 0 else F.silu(z)
            cpu_h = y + cpu_h if residual and y.shape == cpu_h.shape else y
        cpu_energy = cpu_h @ head.detach().cpu().to(dtype)[:, None]
        if head_bias.numel():
            cpu_energy = cpu_energy + head_bias.detach().cpu().to(dtype)
        cpu_energy = cpu_energy.double()
        cpu_energy = cpu_energy + atom_bias.detach().cpu()[atype.cpu(), None]
        cpu_dx, = torch.autograd.grad(cpu_energy[:, 0], cpu_x, seed.cpu())
        _assert_max_relative(energy.cpu(), cpu_energy)
        _assert_max_relative(dx.cpu(), cpu_dx)

    inplace = x.clone()
    tiled = implementations["graph_fitting_energy_gradient"](
        inplace, atype, ws, bs, residuals, head, head_bias, atom_bias, act, seed, 64
    )
    _assert_max_relative(tiled, ref_e)
    _assert_max_relative(inplace, ref_dx)
