import ast
import inspect

import torch

from deepmd_musa_replay.hybridmuon_fused import (
    _GRAM_COEFFICIENTS,
    _GRAM_UNMODIFIED,
    _NS_EPS,
    _NS_FAST,
    _NS_POLISH,
    fused_hybridmuon_step_,
    reference_hybridmuon_orthogonalize,
    reference_hybridmuon_orthogonalize_fp64,
    reference_hybridmuon_step_,
)


def _independent_reference(update):
    if update.shape[0] == update.shape[1]:
        x = update.to(torch.float64).unsqueeze(0)
        norm = x.norm(dim=(-2, -1), keepdim=True).clamp(min=_NS_EPS)
        x = x / norm
        for count, coefficients in ((8, _NS_FAST), (2, _NS_POLISH)):
            a, b, c = coefficients
            for _ in range(count):
                gram = torch.bmm(x, x.transpose(-2, -1))
                poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                x = torch.baddbmm(x, poly, x, beta=a, alpha=1.0)
        return x[0]

    coefficients = tuple(
        (a / 1.05, b / 1.05**3, c / 1.05**5)
        for a, b, c in _GRAM_UNMODIFIED
    )
    assert coefficients == _GRAM_COEFFICIENTS
    x = update.double().unsqueeze(0)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + _NS_EPS)
    gram = torch.bmm(x, x.transpose(-2, -1))
    identity = torch.eye(x.shape[-2], dtype=x.dtype).unsqueeze(0)
    transform = None
    for idx, (a, b, c) in enumerate(coefficients):
        if idx == 2:
            x = torch.bmm(transform, x)
            gram = torch.bmm(x, x.transpose(-2, -1))
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        if idx in (0, 2):
            transform = poly + a * identity
        else:
            transform = torch.baddbmm(transform, transform, poly, beta=a, alpha=1.0)
        if idx < 4 and idx + 1 != 2:
            gram_poly = torch.baddbmm(gram, gram, poly, beta=a, alpha=1.0)
            gram = torch.baddbmm(gram_poly, poly, gram_poly, beta=a, alpha=1.0)
    return torch.bmm(transform, x)[0]


def test_cpu_fp64_reference_matches_independent_fp64_math_for_all_ten_shapes():
    torch.manual_seed(20261218)
    shapes = [(70, 96)] * 6 + [(96, 96)] * 4
    max_errors = []
    for shape in shapes:
        update = torch.randn(shape, dtype=torch.float32)
        actual = reference_hybridmuon_orthogonalize_fp64(update)
        expected = _independent_reference(update)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        assert actual.shape == shape and torch.isfinite(actual).all()
        max_errors.append((actual - expected).abs().max().item())
    assert max(max_errors) < 1.0e-12


def test_fp32_reference_remains_finite_and_close_to_fp64_for_all_shapes():
    torch.manual_seed(771)
    shapes = [(70, 96)] * 6 + [(96, 96)] * 4
    relative_errors = []
    for shape in shapes:
        update = torch.randn(shape, dtype=torch.float32)
        actual = reference_hybridmuon_orthogonalize(update).double()
        expected = reference_hybridmuon_orthogonalize_fp64(update)
        denominator = expected.abs().max().clamp_min(1.0e-30)
        relative_errors.append((actual - expected).abs().max() / denominator)
    assert max(float(error) for error in relative_errors) < 2.0e-5


def test_cpu_parameter_update_uses_native_per_shape_scaling():
    torch.manual_seed(43)
    shapes = [(70, 96)] * 6 + [(96, 96)] * 4
    parameters = [torch.randn(shape) for shape in shapes]
    updates = [torch.randn(shape) for shape in shapes]
    expected = [p.clone() for p in parameters]
    rate = 3.0e-4
    for parameter, update in zip(expected, updates):
        orthogonal = _independent_reference(update)
        scale = 0.18 * max(parameter.shape) ** 0.5
        parameter.add_(orthogonal.float(), alpha=-rate * scale)
    reference_hybridmuon_step_(parameters, updates, learning_rate=rate)
    for actual, target in zip(parameters, expected):
        torch.testing.assert_close(actual, target, atol=1e-6, rtol=1e-6)


def test_cpu_reference_does_not_mutate_nesterov_updates():
    torch.manual_seed(311)
    updates = [torch.randn(shape) for shape in ([(70, 96)] * 6 + [(96, 96)] * 4)]
    snapshots = [update.clone() for update in updates]
    parameters = [torch.zeros_like(update) for update in updates]
    reference_hybridmuon_step_(parameters, updates, learning_rate=3.0e-4)
    for update, snapshot in zip(updates, snapshots):
        assert torch.equal(update, snapshot)


def test_fused_dispatch_source_keeps_direct_parameter_storage():
    tree = ast.parse(inspect.getsource(fused_hybridmuon_step_))
    forbidden = {"clone", "cat", "stack", "flatten", "contiguous"}
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert not (calls & forbidden), calls & forbidden
