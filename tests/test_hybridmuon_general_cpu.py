# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU contract for the full-size HybridMuon NS5 and Adam paths."""

import math

import pytest
import torch

import deepmd_musa_replay.hybridmuon_general as hg

# Covers Nano, Mini, Air, Plus and DPA4 matrix sizes plus awkward shapes.
SHAPES = [
    (70, 96), (96, 96), (96, 128), (128, 128), (128, 256), (256, 256),
    (256, 512), (512, 512), (37, 213), (4, 4), (4, 2), (128, 64),
]

_NS_A, _NS_B, _NS_C = 3.4445, -4.7750, 2.0315


def ns5_reference(update: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Independent NS5 factor for one matrix or a ``[B, M, N]`` batch."""
    batched = update.ndim == 3
    value = update.to(dtype=dtype)
    if not batched:
        value = value.unsqueeze(0)
    flat = value.reshape(value.shape[0], -1)
    norm = torch.linalg.vector_norm(flat, dim=1).clamp(min=1.0e-7)
    value = value / norm.view(-1, 1, 1)
    for _ in range(5):
        gram = torch.bmm(value, value.transpose(1, 2))
        gram_square = torch.bmm(gram, gram)
        polynomial = _NS_B * gram + _NS_C * gram_square
        value = _NS_A * value + torch.bmm(polynomial, value)
    return value if batched else value[0]


def relative_inf(actual: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = (actual.double() - reference.double()).abs().max()
    denominator = reference.double().abs().max().clamp_min(1.0e-30)
    return float(numerator / denominator)


def test_all_shapes_beat_the_error_gate_against_cpu_fp32_and_fp64():
    torch.manual_seed(20261218)
    lr, coeff = 3.0e-4, 0.18
    errors32, errors64 = [], []
    for shape in SHAPES:
        update = torch.randn(shape)
        parameter = torch.zeros(shape)
        hg.apply_step([update], [parameter], learning_rate=lr, lr_adjust_coeff=coeff)
        scale = lr * coeff * math.sqrt(float(max(shape)))
        errors32.append(relative_inf(parameter, -scale * ns5_reference(update, torch.float32)))
        errors64.append(relative_inf(parameter, -scale * ns5_reference(update, torch.float64)))
    assert max(errors32) < 1.0e-5, errors32
    assert max(errors64) < 1.0e-5, errors64


def test_group_length_is_not_bounded_by_the_native_sixteen_slot_limit():
    torch.manual_seed(7)
    shapes = SHAPES * 4  # 48 matrices, well past the native ``16`` bound.
    updates = [torch.randn(shape) for shape in shapes]
    parameters = [torch.zeros(shape) for shape in shapes]
    lr, coeff = 1.0e-4, 0.18
    hg.apply_step(updates, parameters, learning_rate=lr, lr_adjust_coeff=coeff)
    for update, parameter, shape in zip(updates, parameters, shapes):
        scale = lr * coeff * math.sqrt(float(max(shape)))
        reference = -scale * ns5_reference(update, torch.float32)
        assert relative_inf(parameter, reference) < 1.0e-5


def test_momentum_magma_decay_and_damping_arithmetic_matches_the_kernel():
    torch.manual_seed(11)
    shapes = [(96, 96), (128, 128), (256, 512), (4, 4)]
    updates = [torch.randn(shape) for shape in shapes]
    parameters = [torch.randn(shape) for shape in shapes]
    buffers = [torch.randn(shape) * 0.5 for shape in shapes]
    scores = [torch.full((1,), 0.4) for _ in shapes]
    lr, coeff, momentum, weight_decay = 1.0e-4, 0.18, 0.95, 0.01

    expected_params, expected_buffers, expected_scores = [], [], []
    for update, parameter, buffer, score in zip(updates, parameters, buffers, scores):
        buffer = momentum * buffer + (1.0 - momentum) * update
        value = update + momentum * (buffer - update)
        orth = ns5_reference(value, torch.float32)
        dot = float(torch.sum(buffer * update))
        norm_product = float(torch.linalg.vector_norm(buffer)) * float(
            torch.linalg.vector_norm(update)
        )
        denom = max(norm_product, 1.0e-12)
        cosine = min(max(dot / denom, -1.0), 1.0)
        gated = float(torch.sigmoid(torch.tensor(cosine * 0.5)))
        raw = (gated - hg.MAGMA_SMIN) / (hg.MAGMA_SMAX - hg.MAGMA_SMIN)
        raw = min(max(raw, 0.0), 1.0)
        score = hg.MAGMA_EMA * float(score) + (1.0 - hg.MAGMA_EMA) * raw
        damp = hg.MAGMA_MIN + (1.0 - hg.MAGMA_MIN) * score
        scale = lr * coeff * math.sqrt(float(max(parameter.shape))) * damp
        expected_buffers.append(buffer)
        expected_scores.append(score)
        expected_params.append(parameter * (1.0 - lr * weight_decay) - scale * orth)

    hg.apply_step(
        updates, parameters, learning_rate=lr, lr_adjust_coeff=coeff,
        momentum=momentum, momentum_buffers=buffers, magma_scores=scores,
        weight_decay=weight_decay,
    )
    for parameter, reference in zip(parameters, expected_params):
        assert relative_inf(parameter, reference) < 1.0e-5
    for score, reference in zip(scores, expected_scores):
        assert abs(float(score) - reference) < 1.0e-6
    for buffer, reference in zip(buffers, expected_buffers):
        assert relative_inf(buffer, reference) < 1.0e-6


def test_adam_step_matches_bias_corrected_reference():
    torch.manual_seed(3)
    shapes = [(119, 8), (1, 16), (96,), (96, 1), (1,), (512,)]
    grads = [torch.randn(shape) for shape in shapes]
    params = [torch.randn(shape) for shape in shapes]
    means = [torch.zeros(shape) for shape in shapes]
    squares = [torch.zeros(shape) for shape in shapes]
    beta1, beta2, eps, lr = 0.9, 0.999, 1.0e-20, 1.0e-4
    step_sizes = [lr / (1.0 - beta1 ** (k + 1)) for k in range(len(shapes))]
    bias2 = [1.0 - beta2 ** (k + 1) for k in range(len(shapes))]

    expected = []
    for grad, param, mean, square, ss, b2 in zip(grads, params, means, squares, step_sizes, bias2):
        mean = beta1 * mean + (1.0 - beta1) * grad
        square = beta2 * square + (1.0 - beta2) * grad * grad
        denom = (square / b2).sqrt().add(eps)
        expected.append(param - ss * mean / denom)

    hg.apply_adam(
        grads, means, squares, params, step_sizes, bias2, beta1=beta1, beta2=beta2, eps=eps
    )
    for param, reference in zip(params, expected):
        assert relative_inf(param, reference) < 1.0e-6


def test_validation_rejects_bad_groups_and_magma_without_momentum():
    update, parameter = torch.randn(128, 256), torch.zeros(128, 256)
    with pytest.raises(ValueError):
        hg.apply_step([update], [parameter, parameter], learning_rate=1.0e-4)
    with pytest.raises(ValueError):
        hg.apply_step([update.float().double()], [parameter], learning_rate=1.0e-4)
    with pytest.raises(ValueError):
        hg.apply_step([update], [parameter], learning_rate=1.0e-4, magma_scores=[torch.zeros(1)])
    with pytest.raises(ValueError):
        hg.apply_step([update], [parameter], learning_rate=1.0e-4, momentum=0.9)
    with pytest.raises(ValueError):
        hg.apply_adam([update], [parameter], [parameter], [], [0.1], [1.0])


def test_non_contiguous_inputs_are_canonicalized():
    base_update = torch.randn(256, 128)
    update = base_update.t().contiguous().t()  # non-contiguous (256, 128) view
    parameter = torch.zeros(256, 128)
    hg.apply_step([update], [parameter], learning_rate=1.0e-4)
    scale = 1.0e-4 * 0.18 * math.sqrt(256.0)
    assert relative_inf(parameter, -scale * ns5_reference(update, torch.float32)) < 1.0e-5


def test_native_eligibility_and_routing_default_to_the_general_path():
    updates = [torch.randn(96, 96) for _ in range(4)]
    parameters = [torch.zeros(96, 96) for _ in range(4)]
    assert hg.native_eligible(updates, parameters) is False  # CPU device
    assert hg.route_step(None, updates, parameters, learning_rate=1.0e-4) == "general"
    wide = [torch.randn(256, 512) for _ in range(17)]
    assert hg.native_eligible(wide, [torch.zeros(256, 512) for _ in range(17)]) is False


def test_batched_buckets_and_any_weight_decay_beat_the_error_gate():
    torch.manual_seed(20261221)
    coeff = 0.18
    for batch in (1, 3):
        for rows, cols in ((70, 128), (128, 70), (64, 64), (33, 200)):
            updates = torch.randn(batch, rows, cols)
            reference = ns5_reference(updates, torch.float64)
            scale = coeff * math.sqrt(float(max(rows, cols)))
            for decay in (0.0, 0.001, 0.01):
                # A zero stand-in and unit scale leave exactly ``-orth`` behind,
                # so the orthogonal factor itself is what gets compared.
                parameter = torch.zeros(batch, rows, cols)
                hg.apply_matrix_group(
                    (updates,), (parameter,), None, None,
                    (1.0,), (0.0,), (1.0,), 0.0, False, False,
                )
                assert relative_inf(-parameter, reference) < 1.0e-5
                # A nonzero weight decay is arithmetic, not an admission gate:
                # ``p <- p*decay - coeff*sqrt(max)*orth`` for every sample.
                start = torch.randn(batch, rows, cols)
                parameter = start.clone()
                hg.apply_matrix_group(
                    (updates,), (parameter,), None, None,
                    (coeff * math.sqrt(float(max(rows, cols))),), (1.0 - decay,),
                    (1.0,), 0.0, False, False,
                )
                expected = start.double() * (1.0 - decay) - scale * reference
                assert relative_inf(parameter, expected) < 1.0e-5


def test_nesterov_and_plain_momentum_follow_the_host_recurrence():
    torch.manual_seed(20261222)
    factor = 0.85
    for rows, cols in ((70, 128), (128, 70)):
        for batch in (1, 2):
            updates = torch.randn(batch, rows, cols)
            start = torch.randn(batch, rows, cols) * 0.1
            momentum = start.double() * factor + (1.0 - factor) * updates.double()
            for nesterov in (True, False):
                buffer = start.clone()
                parameter = torch.zeros(batch, rows, cols)
                hg.apply_matrix_group(
                    (updates,), (parameter,), (buffer,), None, (1.0,), (0.0,),
                    (1.0,), factor, True, False, (nesterov,),
                )
                assert relative_inf(buffer, momentum) < 1.0e-5
                value = momentum
                if nesterov:
                    value = updates.double() + factor * (momentum - updates.double())
                expected = ns5_reference(value, torch.float64)
                assert relative_inf(-parameter, expected) < 1.0e-5
