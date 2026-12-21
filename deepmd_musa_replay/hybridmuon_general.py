# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-size HybridMuon NS5 for arbitrary matrix shapes and tensor counts.

The native single-block kernel (:class:`~deepmd_musa_replay.hybridmuon_native.
NativeHybridMuonNS5`) folds the FP32 Gram / five-step Newton-Schulz recurrence,
Nesterov momentum, Magma damping and weight decay into one 256-thread block per
matrix, but only for ``min(rows, cols) <= 96``, ``max(rows, cols) <= 128`` and at
most ``16`` matrices.  This module keeps that fast path untouched and adds a
general path for the larger ``Mini`` / ``Air`` / ``Plus`` / ``DPA4`` shapes
(``128 / 256 / 512 +``) and for optimizer groups of any length:

* matrices are canonicalized to their wide orientation ``(min, max)`` and
  bucketed by shape;
* every bucket runs the same five-step recurrence as batched GEMMs
  (``torch.bmm`` -> muBLAS on MUSA) so the orthogonalization is a small number
  of device launches regardless of the group length;
* the Nesterov momentum update, the Magma-lite damping score, the weight decay
  and the in-place parameter update are all device-side PyTorch ops;
* the non-matrix Adam parameters are updated by :func:`apply_adam`, also
  entirely on device.

The recurrence and the update arithmetic are identical to
:func:`tests.hybridmuon_ns5_bench.cpu_reference` and to the native kernel; the
only difference is the GEMM blocking, which keeps the relative error against a
CPU FP32/FP64 reference below ``1e-5``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

NS_EPS = 1.0e-7
NS_STEPS = 5
# x <- A * x + B * q + C * r for the quintic Newton-Schulz polynomial.
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315

MAGMA_EMA = 0.9
MAGMA_MIN = 0.1
MAGMA_EPS = 1.0e-12
MAGMA_SMIN = 0.3775406687981454
MAGMA_SMAX = 0.6224593312018546

# The native single-block kernel keeps its own ``16``-slot struct bound; this
# general path has no intrinsic group limit.
NATIVE_LOCAL_LIMIT = 96
NATIVE_WIDE_LIMIT = 128
NATIVE_MAX_MATRICES = 16


def _wide_view(matrix: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return ``(wide_matrix, transposed)`` with the small side as rows.

    A batched ``[B, M, N]`` entry keeps its batch axis and is transposed over
    the two matrix axes only.
    """
    rows, cols = matrix.shape[-2:]
    if rows <= cols:
        return matrix, False
    if matrix.ndim == 3:
        return matrix.transpose(-2, -1), True
    return matrix.transpose(0, 1), True


def tensor_shape(tensor: torch.Tensor) -> tuple[int, int]:
    """Return the matrix shape of a 2-D entry or a ``[B, M, N]`` batch."""
    if tensor.ndim == 3:
        return int(tensor.shape[1]), int(tensor.shape[2])
    return int(tensor.shape[-2]), int(tensor.shape[-1])


def _orthogonalize_wide(matrices: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Run the five-step NS recurrence on same-shape wide matrices as GEMMs."""
    stacked = torch.stack(list(matrices), dim=0)  # [B, wrows, wcols]
    flat = stacked.reshape(stacked.shape[0], -1)
    norm = torch.linalg.vector_norm(flat, dim=1).clamp_min(NS_EPS)
    value = stacked / norm.view(-1, 1, 1)
    for _ in range(NS_STEPS):
        gram = torch.bmm(value, value.transpose(1, 2))  # [B, wrows, wrows]
        cross = torch.bmm(gram, value)  # [B, wrows, wcols]
        square = torch.bmm(gram, cross)
        value = _NS_A * value + _NS_B * cross + _NS_C * square
    return list(value.unbind(dim=0))


def _magma_damp(
    momentum_buffer: torch.Tensor,
    grad: torch.Tensor,
    score: torch.Tensor,
) -> torch.Tensor:
    """Return the Magma-lite damping, updating ``score``.

    A 2-D matrix reduces over every element; a batched ``[B, M, N]`` entry
    reduces over ``M * N`` per sample, so ``score`` holds one value per sample
    and the returned damping broadcasts as ``[B, 1, 1]``.
    """
    if grad.ndim == 3:
        axes = (1, 2)
    else:
        axes = tuple(range(grad.ndim))
    dot = torch.sum(momentum_buffer * grad, dim=axes)
    norm_m = torch.sqrt(torch.sum(momentum_buffer * momentum_buffer, dim=axes))
    norm_g = torch.sqrt(torch.sum(grad * grad, dim=axes))
    denom = torch.clamp(norm_m * norm_g, min=MAGMA_EPS)
    cosine = torch.clamp(dot / denom, -1.0, 1.0)
    raw = torch.clamp(
        (torch.sigmoid(cosine * 0.5) - MAGMA_SMIN) / (MAGMA_SMAX - MAGMA_SMIN),
        0.0,
        1.0,
    )
    updated = MAGMA_EMA * score + (1.0 - MAGMA_EMA) * raw
    score.copy_(updated)
    damping = MAGMA_MIN + (1.0 - MAGMA_MIN) * updated
    return damping.view(-1, 1, 1) if grad.ndim == 3 else damping


def _validate_pair(update: torch.Tensor, parameter: torch.Tensor, index: int) -> None:
    if not isinstance(update, torch.Tensor) or not isinstance(parameter, torch.Tensor):
        raise TypeError(f"matrix {index} must be a pair of torch.Tensor")
    if update.device != parameter.device:
        raise ValueError("updates and parameters must share a device")
    if update.dtype != torch.float32 or parameter.dtype != torch.float32:
        raise ValueError(f"matrix {index} must be FP32")
    if update.shape != parameter.shape or update.ndim not in (2, 3):
        raise ValueError(f"matrix {index} must be a 2D or batched 3D update/parameter pair")
    if update.ndim == 3 and update.shape[0] < 1:
        raise ValueError(f"matrix {index} must hold at least one matrix in its batch")


@torch.no_grad()
def apply_matrix_group(
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    momentum_buffers: Sequence[torch.Tensor] | None,
    magma_scores: Sequence[torch.Tensor] | None,
    lr_scales: Sequence[float],
    decays: Sequence[float],
    dampings: Sequence[float],
    momentum_factor: float,
    use_momentum: bool,
    use_magma: bool,
    nesterovs: Sequence[bool] | None = None,
) -> None:
    """Device-side primitive: per-matrix ``lr_scale`` / ``decay`` / ``damping``.

    This is the exact arithmetic the native ``r3_hybridmuon_step`` kernel runs,
    executed with batched GEMM (muBLAS) on the matrices' device for any shape or
    group length.  Scales are per-matrix so the op layer can forward its list
    arguments without a host sync.

    Every entry may be a 2-D matrix or a ``[B, M, N]`` group of ``B >= 1``
    matrices; a 3-D entry is orthogonalized as one batched GEMM, and its
    momentum buffer and Magma score carry one value per sample.  ``nesterovs``
    selects the host momentum recurrence per matrix: ``m <- mu*m + (1-mu)*g``
    then ``g + mu*(m - g)`` when true, plain ``m`` when false.  ``None`` keeps
    the Nesterov form.
    """
    if len(updates) != len(parameters):
        raise ValueError("updates and parameters must have equal length")
    count = len(updates)
    if count < 1:
        raise ValueError("at least one matrix is required")
    for label, group in (("lr_scales", lr_scales), ("decays", decays), ("dampings", dampings)):
        if len(group) != count:
            raise ValueError(f"{label} must match the matrix count")
    if use_momentum and (momentum_buffers is None or len(momentum_buffers) != count):
        raise ValueError("momentum_buffers must match the matrix count")
    if use_magma and (magma_scores is None or len(magma_scores) != count):
        raise ValueError("magma_scores must match the matrix count")
    if use_magma and not use_momentum:
        raise ValueError("magma damping requires momentum buffers")
    if nesterovs is None:
        nesterovs = [True] * count
    elif len(nesterovs) != count:
        raise ValueError("nesterovs must match the matrix count")

    device = parameters[0].device
    canonical: list[torch.Tensor] = []
    transposed: list[bool] = []
    damps: list[torch.Tensor] = []
    for index, (update, parameter) in enumerate(zip(updates, parameters)):
        _validate_pair(update, parameter, index)
        if update.device != device:
            raise ValueError("all matrices must share one device")
        value = update
        if use_momentum:
            buffer = momentum_buffers[index]
            if buffer.shape != update.shape or buffer.device != device:
                raise ValueError(f"momentum[{index}] shape/device mismatch")
            buffer.mul_(float(momentum_factor)).add_(update, alpha=1.0 - float(momentum_factor))
            if nesterovs[index]:
                value = update + float(momentum_factor) * (buffer - update)
            else:
                value = buffer
        if value.ndim == 3:
            # Orthogonalize each sample of a batch as an independent matrix.
            for sample in range(value.shape[0]):
                wide, flipped = _wide_view(value[sample].contiguous())
                canonical.append(wide)
                transposed.append(flipped)
        else:
            wide, flipped = _wide_view(value.contiguous())
            canonical.append(wide)
            transposed.append(flipped)
        if use_magma:
            score = magma_scores[index]
            expected = update.shape[0] if update.ndim == 3 else 1
            if score.numel() != expected:
                raise ValueError(f"magma_score[{index}] must hold {expected} float(s)")
            damps.append(_magma_damp(momentum_buffers[index], update, score))
        else:
            dampings_t = torch.as_tensor(float(dampings[index]), device=device)
            damps.append(dampings_t)

    # The wide orientation of both a 2-D matrix and a ``[B, M, N]`` sample is
    # 2-D, so one flat list covers either input layout and stacks per shape.
    owners: list[tuple[int, int]] = []
    for index, matrix in enumerate(parameters):
        samples = matrix.shape[0] if matrix.ndim == 3 else 1
        owners.extend((index, sample) for sample in range(samples))

    buckets: dict[tuple[int, int], list[int]] = {}
    for slot, matrix in enumerate(canonical):
        buckets.setdefault(tuple(matrix.shape), []).append(slot)

    for slots in buckets.values():
        group = _orthogonalize_wide([canonical[slot] for slot in slots])
        for slot, matrix in zip(slots, group):
            index, sample = owners[slot]
            orth = matrix.transpose(0, 1) if transposed[slot] else matrix
            scaled = orth * (float(lr_scales[index]) * damps[index])
            parameter = parameters[index]
            target = parameter[sample] if parameter.ndim == 3 else parameter
            target.mul_(float(decays[index])).sub_(scaled)


@torch.no_grad()
def apply_step(
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    *,
    learning_rate: float,
    lr_adjust_coeff: float = 0.18,
    momentum: float | None = None,
    momentum_buffers: Sequence[torch.Tensor] | None = None,
    weight_decay: float = 0.0,
    magma_scores: Sequence[torch.Tensor] | None = None,
    damping: Sequence[float] | None = None,
    nesterov: bool | Sequence[bool] = True,
) -> None:
    """Apply the full-size HybridMuon NS5 update to any matrix group.

    ``updates``/``parameters`` may hold any 2-D FP32 matrix shapes or batched
    ``[B, M, N]`` groups with ``B >= 1``, and any number of pairs; each matrix
    is orthogonalized with five batched FP32 Gram/Newton-Schulz steps and then
    written back in place as ``parameter <- parameter * decay
    - lr_scale * damp * orth``.  ``weight_decay`` may take any finite value,
    including the defaults of the ``Mini`` / ``DPA4`` presets.  ``nesterov``
    selects the momentum recurrence for every pair, or per pair when a sequence
    is given.
    """
    if len(updates) != len(parameters):
        raise ValueError("updates and parameters must have equal length")
    count = len(updates)
    if count < 1:
        raise ValueError("at least one matrix is required")
    if not math.isfinite(learning_rate) or not math.isfinite(lr_adjust_coeff):
        raise ValueError("learning_rate and lr_adjust_coeff must be finite")
    if not math.isfinite(float(weight_decay)):
        raise ValueError("weight_decay must be finite")
    if momentum is not None and (momentum_buffers is None or len(momentum_buffers) != count):
        raise ValueError("momentum_buffers must match the matrix count")
    if momentum is None and momentum_buffers is not None:
        raise ValueError("momentum_buffers require a momentum value")
    if magma_scores is not None and len(magma_scores) != count:
        raise ValueError("magma_scores must match the matrix count")
    if damping is not None and len(damping) != count:
        raise ValueError("damping must match the matrix count")
    nesterovs = [bool(nesterov)] * count if isinstance(nesterov, (bool, int)) else list(nesterov)
    if len(nesterovs) != count:
        raise ValueError("nesterov must match the matrix count")

    lr_scales = []
    dampings = []
    for index, parameter in enumerate(parameters):
        rows, cols = tensor_shape(parameter)
        lr_scales.append(learning_rate * lr_adjust_coeff * math.sqrt(float(max(rows, cols))))
        dampings.append(1.0 if damping is None else float(damping[index]))
    decay = 1.0 - learning_rate * float(weight_decay)
    apply_matrix_group(
        updates,
        parameters,
        momentum_buffers,
        magma_scores,
        lr_scales,
        [decay] * count,
        dampings,
        0.0 if momentum is None else float(momentum),
        momentum is not None,
        magma_scores is not None,
        nesterovs,
    )


@torch.no_grad()
def apply_adam(
    gradients: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    step_sizes: Sequence[float],
    bias_corr2s: Sequence[float],
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-20,
    decay: float = 1.0,
) -> None:
    """Bias-corrected Adam update for a group of non-matrix parameters."""
    count = len(parameters)
    if count < 1:
        raise ValueError("at least one parameter is required")
    for label, group in (
        ("gradients", gradients),
        ("exp_avgs", exp_avgs),
        ("exp_avg_sqs", exp_avg_sqs),
        ("step_sizes", step_sizes),
        ("bias_corr2s", bias_corr2s),
    ):
        if len(group) != count:
            raise ValueError(f"{label} must match the parameter count")
    for index, parameter in enumerate(parameters):
        grad = gradients[index]
        mean = exp_avgs[index]
        square = exp_avg_sqs[index]
        shapes = (mean.shape, square.shape, grad.shape)
        if any(shape != parameter.shape for shape in shapes):
            raise ValueError(f"Adam[{index}] shape mismatch")
        mean.mul_(float(beta1)).add_(grad, alpha=1.0 - float(beta1))
        square.mul_(float(beta2)).addcmul_(grad, grad, value=1.0 - float(beta2))
        denom = (square / float(bias_corr2s[index])).sqrt().add_(float(eps))
        parameter.mul_(float(decay))
        parameter.addcdiv_(mean, denom, value=-float(step_sizes[index]))


# --- native single-block fast-path routing ------------------------------------


def _native_eligible(
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    momentum_buffers: Sequence[torch.Tensor] | None,
) -> bool:
    if not parameters or len(parameters) > NATIVE_MAX_MATRICES:
        return False
    device = parameters[0].device
    if device.type != "musa":
        return False
    for index, (update, parameter) in enumerate(zip(updates, parameters)):
        if update.device != device or update.dtype != torch.float32:
            return False
        if update.ndim != 2 or parameter.ndim != 2:
            return False
        if not update.is_contiguous() or update.data_ptr() % 16:
            return False
        if not parameter.is_contiguous() or parameter.data_ptr() % 16:
            return False
        rows, cols = parameter.shape
        if min(rows, cols) > NATIVE_LOCAL_LIMIT or max(rows, cols) > NATIVE_WIDE_LIMIT:
            return False
        if momentum_buffers is not None:
            buffer = momentum_buffers[index]
            if buffer.shape != parameter.shape or buffer.device != device:
                return False
    return True


def native_eligible(
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    *,
    momentum_buffers: Sequence[torch.Tensor] | None = None,
) -> bool:
    """Return whether the native single-block fast path can serve this group."""
    try:
        return _native_eligible(updates, parameters, momentum_buffers)
    except (IndexError, AttributeError):
        return False


def route_step(
    native,
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    **kwargs,
) -> str:
    """Dispatch to the native fast path when eligible, else the general path.

    Returns ``"native"`` or ``"general"`` so callers can assert which path ran.
    """
    if native is not None and native_eligible(
        updates, parameters, momentum_buffers=kwargs.get("momentum_buffers")
    ):
        native.apply_step(updates, parameters, **kwargs)
        return "native"
    apply_step(updates, parameters, **kwargs)
    return "general"
