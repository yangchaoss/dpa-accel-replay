# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU contract for the ``deepmd::`` dispatcher registration."""

import math

import torch

import musa_ops
from deepmd_musa_replay import dpa_ops

_NS_A, _NS_B, _NS_C = 3.4445, -4.7750, 2.0315


def ns5_reference(update: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    value = update.to(dtype=dtype).unsqueeze(0)
    value = value / torch.linalg.vector_norm(value).clamp(min=1.0e-7)
    for _ in range(5):
        gram = torch.bmm(value, value.transpose(1, 2))
        polynomial = _NS_B * gram + _NS_C * torch.bmm(gram, gram)
        value = _NS_A * value + torch.bmm(polynomial, value)
    return value[0]


def relative_inf(actual: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = (actual.double() - reference.double()).abs().max()
    denominator = reference.double().abs().max().clamp_min(1.0e-30)
    return float(numerator / denominator)


def synthetic_graph_inputs():
    xyz = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]])
    types = torch.tensor([[0, 1, 0, 0]], dtype=torch.int64)
    owner = torch.tensor([[0, 1, 2, 0]], dtype=torch.int64)
    return xyz, types, owner, 3, 1.0


def synthetic_csr_inputs():
    dst = torch.tensor([0, 1, 1, 2, 2], dtype=torch.int64)
    mask = torch.tensor([1, 1, 0, 1, 1], dtype=torch.bool)
    keys = torch.where(mask, dst, torch.full_like(dst, 3))
    order = torch.argsort(keys, stable=True)
    ptr = torch.searchsorted(keys.index_select(0, order), torch.arange(4, dtype=torch.int64))
    data = torch.randn(5, 7)
    return data, dst, order, ptr, mask


def test_required_deepmd_operators_are_registered():
    for name in ("hybridmuon_ns5_step", "v22_build_graph", "segment_reduce_csr"):
        assert hasattr(torch.ops.deepmd, name), name
    target = dpa_ops.musa_dispatch_target()
    assert target is None or target[1] == "PrivateUse1"


def test_dispatched_ns5_matches_the_reference_and_scales_past_sixteen():
    torch.manual_seed(5)
    shapes = [(96, 128), (128, 128), (256, 256), (256, 512), (512, 512)] * 4  # 20 matrices
    updates = [torch.randn(shape) for shape in shapes]
    parameters = [torch.zeros(shape) for shape in shapes]
    lr, coeff = 3.0e-4, 0.18
    dpa_ops.hybridmuon_ns5_step(updates, parameters, learning_rate=lr, lr_adjust_coeff=coeff)
    for update, parameter, shape in zip(updates, parameters, shapes):
        scale = lr * coeff * math.sqrt(float(max(shape)))
        assert relative_inf(parameter, -scale * ns5_reference(update, torch.float32)) < 1.0e-5


def test_dispatched_adam_matches_the_reference():
    torch.manual_seed(9)
    shapes = [(119, 8), (1, 16), (96,), (96, 1), (1,)]
    grads = [torch.randn(s) for s in shapes]
    params = [torch.randn(s) for s in shapes]
    means = [torch.zeros(s) for s in shapes]
    squares = [torch.zeros(s) for s in shapes]
    beta1, beta2, eps, lr = 0.9, 0.999, 1.0e-20, 1.0e-4
    step_sizes = [lr / (1.0 - beta1 ** (k + 1)) for k in range(len(shapes))]
    bias2 = [1.0 - beta2 ** (k + 1) for k in range(len(shapes))]
    expected = []
    for grad, param, mean, square, ss, b2 in zip(grads, params, means, squares, step_sizes, bias2):
        mean = beta1 * mean + (1.0 - beta1) * grad
        square = beta2 * square + (1.0 - beta2) * grad * grad
        expected.append(param - ss * mean / (square / b2).sqrt().add(eps))
    dpa_ops.hybridmuon_adam_step(
        grads, means, squares, params, step_sizes, bias2, beta1=beta1, beta2=beta2, eps=eps
    )
    for param, reference in zip(params, expected):
        assert relative_inf(param, reference) < 1.0e-6


def test_dispatched_v22_graph_matches_musa_ops_and_carries_all_fields():
    xyz, types, owner, nloc, cutoff = synthetic_graph_inputs()
    graph = dpa_ops.build_v22_graph(xyz, types, owner, nloc, cutoff)
    reference = musa_ops.build_v22_graph(xyz, types, owner, nloc, cutoff)
    for name in ("n_node", "edge_index", "edge_mask", "destination_order",
                 "destination_row_ptr", "source_order", "source_row_ptr"):
        assert torch.equal(getattr(graph, name), getattr(reference, name)), name
    assert torch.allclose(graph.edge_vec, reference.edge_vec)


def test_dispatched_csr_reduce_matches_musa_ops_and_is_differentiable():
    data, dst, order, ptr, mask = synthetic_csr_inputs()
    actual = dpa_ops.segment_reduce_csr(data, dst, order, ptr, mask)
    reference = musa_ops.segment_reduce_csr(data, dst, order, ptr, mask)
    assert torch.allclose(actual, reference)

    data_grad = data.clone().requires_grad_(True)
    dpa_ops.segment_reduce_csr(data_grad, dst, order, ptr, mask).sum().backward()
    assert data_grad.grad is not None
    assert torch.all(data_grad.grad[~mask] == 0.0)


def test_opcheck_passes_for_every_dispatched_operator():
    xyz, types, owner, nloc, cutoff = synthetic_graph_inputs()
    data, dst, order, ptr, mask = synthetic_csr_inputs()
    updates = [torch.randn(256, 512) for _ in range(3)]
    parameters = [torch.zeros(256, 512) for _ in range(3)]
    buffers = [torch.zeros(256, 512) for _ in range(3)]
    scores = [torch.full((1,), 0.5) for _ in range(3)]
    grads = [torch.randn(96, 1)]
    means, squares, params = [torch.zeros(96, 1)], [torch.zeros(96, 1)], [torch.zeros(96, 1)]
    checks = {
        "hybridmuon_ns5_step": torch.library.opcheck(
            torch.ops.deepmd.hybridmuon_ns5_step,
            (
                updates,
                parameters,
                buffers,
                scores,
                [1.0] * 3,
                [1.0] * 3,
                [1.0] * 3,
                0.9,
                True,
                True,
            ),
            raise_exception=False,
        ),
        "hybridmuon_adam_step": torch.library.opcheck(
            torch.ops.deepmd.hybridmuon_adam_step,
            (grads, means, squares, params, [1.0], [1.0], [1.0], 0.9, 0.999, 1.0e-20),
            raise_exception=False,
        ),
        "v22_build_graph": torch.library.opcheck(
            torch.ops.deepmd.v22_build_graph,
            (xyz, types, owner, nloc, cutoff),
            raise_exception=False,
        ),
        "segment_reduce_csr": torch.library.opcheck(
            torch.ops.deepmd.segment_reduce_csr,
            (data, dst, order, ptr, mask),
            raise_exception=False,
        ),
    }
    assert all(value == "SUCCESS" for row in checks.values() for value in row.values()), checks
