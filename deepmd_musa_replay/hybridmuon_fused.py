# SPDX-License-Identifier: LGPL-3.0-or-later
"""Single-launch Triton Muon matrix updates for the DPA4C small-matrix set.

The caller supplies the already-computed Nesterov update and its original
parameter storage. Each matrix is read directly and updated in place. The
rectangular path follows the native five-step Gram/Polar-Express recurrence;
the square path follows native 8-fast + 2-polish Newton-Schulz.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Sequence

import torch


_GRAM_UNMODIFIED = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
_GRAM_COEFFICIENTS = tuple(
    (a / 1.05, b / 1.05**3, c / 1.05**5) for a, b, c in _GRAM_UNMODIFIED
)
_NS_FAST = (3.4445, -4.7750, 2.0315)
_NS_POLISH = (2.0, -1.5, 0.5)
_NS_EPS = 1.0e-7


def _gram_reference(
    update: torch.Tensor, dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    x = update.to(device=device, dtype=dtype).unsqueeze(0)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + _NS_EPS)
    gram = torch.bmm(x, x.transpose(-2, -1))
    identity = torch.eye(gram.shape[-1], dtype=dtype).unsqueeze(0)
    transform = None
    for idx, (a, b, c) in enumerate(_GRAM_COEFFICIENTS):
        if idx == 2:
            x = torch.bmm(transform, x)
            gram = torch.bmm(x, x.transpose(-2, -1))
            transform = None
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        if idx in (0, 2):
            transform = poly + a * identity
        else:
            transform = torch.baddbmm(transform, transform, poly, beta=a, alpha=1.0)
        if idx < len(_GRAM_COEFFICIENTS) - 1 and idx + 1 != 2:
            gram_poly = torch.baddbmm(gram, gram, poly, beta=a, alpha=1.0)
            gram = torch.baddbmm(gram_poly, poly, gram_poly, beta=a, alpha=1.0)
    result = torch.bmm(transform, x)
    if transposed:
        result = result.transpose(-2, -1)
    return result[0]


def _square_reference(
    update: torch.Tensor, dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    x = update.to(device=device, dtype=dtype).unsqueeze(0)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=_NS_EPS)
    for steps, (a, b, c) in ((8, _NS_FAST), (2, _NS_POLISH)):
        for _ in range(steps):
            gram = torch.bmm(x, x.transpose(-2, -1))
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, poly, x, beta=a, alpha=1.0)
    if transposed:
        x = x.transpose(-2, -1)
    return x[0]


def reference_hybridmuon_orthogonalize(update: torch.Tensor) -> torch.Tensor:
    """FP32 PyTorch reference that stays on the input device for timing."""
    if update.ndim != 2 or not update.is_floating_point():
        raise ValueError("Muon update must be a floating-point matrix")
    rows, cols = update.shape
    reference = _square_reference if rows == cols else _gram_reference
    return reference(update, torch.float32, update.device)


def reference_hybridmuon_orthogonalize_fp64(update: torch.Tensor) -> torch.Tensor:
    """Independent CPU FP64 oracle for the DPA4C matrix recurrences."""
    if update.ndim != 2 or not update.is_floating_point():
        raise ValueError("Muon update must be a floating-point matrix")
    rows, cols = update.shape
    reference = _square_reference if rows == cols else _gram_reference
    return reference(update, torch.float64, torch.device("cpu"))


def reference_hybridmuon_step_(
    parameters: Sequence[torch.Tensor],
    updates: Sequence[torch.Tensor],
    *,
    learning_rate: float,
    coefficient: float = 0.18,
    damping: Optional[Sequence[float]] = None,
) -> None:
    """Apply the CPU/PyTorch reference update to direct parameter tensors."""
    if len(parameters) != len(updates):
        raise ValueError("parameter and update counts must match")
    if damping is None:
        damping = [1.0] * len(parameters)
    if len(damping) != len(parameters):
        raise ValueError("one damping scale is required per matrix")
    with torch.no_grad():
        for parameter, update, damp in zip(parameters, updates, damping):
            orthogonal = reference_hybridmuon_orthogonalize(update)
            scale = coefficient * math.sqrt(max(parameter.shape))
            parameter.add_(orthogonal, alpha=-learning_rate * scale * damp)


@lru_cache(maxsize=1)
def _get_triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _dot_fp32(a, b):
        a_hi = a.to(tl.float16)
        b_hi = b.to(tl.float16)
        a_lo = (a - a_hi.to(tl.float32)).to(tl.float16)
        b_lo = (b - b_hi.to(tl.float32)).to(tl.float16)
        high = tl.dot(a_hi, b_hi).to(tl.float32)
        cross_left = tl.dot(a_hi, b_lo).to(tl.float32)
        cross_right = tl.dot(a_lo, b_hi).to(tl.float32)
        return high + cross_left + cross_right

    @triton.jit
    def gram_ns5_update(
        update_ptr,
        parameter_ptr,
        update_s0,
        update_s1,
        parameter_s0,
        parameter_s1,
        LR,
        SCALE,
        DAMPING,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
        BLOCK: tl.constexpr,
        COEFFICIENTS: tl.constexpr,
    ):
        row = tl.arange(0, BLOCK)
        col = tl.arange(0, BLOCK)
        offsets = row[:, None] * update_s0 + col[None, :] * update_s1
        valid = (row[:, None] < ROWS) & (col[None, :] < COLS)
        x32 = tl.load(update_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(tl.sum(x32 * x32, axis=1), axis=0))
        x = x32 / (norm + 1.0e-7)
        identity = (row[:, None] == col[None, :]).to(tl.float32)
        gram = _dot_fp32(x, tl.permute(x, (1, 0)))
        transform = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        for idx in range(5):
            if idx == 2:
                x = _dot_fp32(transform, x)
                gram = _dot_fp32(x, tl.permute(x, (1, 0)))
            if idx == 0:
                a, b, c = COEFFICIENTS[0]
            elif idx == 1:
                a, b, c = COEFFICIENTS[1]
            elif idx == 2:
                a, b, c = COEFFICIENTS[2]
            elif idx == 3:
                a, b, c = COEFFICIENTS[3]
            else:
                a, b, c = COEFFICIENTS[4]
            gram_square = _dot_fp32(gram, gram)
            poly = b * gram + c * gram_square
            if idx == 0 or idx == 2:
                transform = poly + a * identity
            else:
                transform = a * transform + _dot_fp32(transform, poly)
            if idx < 4 and idx + 1 != 2:
                gram_poly = a * gram + _dot_fp32(gram, poly)
                gram = a * gram_poly + _dot_fp32(poly, gram_poly)
        orthogonal = _dot_fp32(transform, x)
        orthogonal = orthogonal * SCALE * DAMPING
        parameter_offsets = row[:, None] * parameter_s0 + col[None, :] * parameter_s1
        parameter = tl.load(parameter_ptr + parameter_offsets, mask=valid, other=0.0).to(tl.float32)
        updated = parameter - LR * orthogonal
        tl.store(parameter_ptr + parameter_offsets, updated, mask=valid)

    @triton.jit
    def square_ns10_update(
        update_ptr,
        parameter_ptr,
        update_s0,
        update_s1,
        parameter_s0,
        parameter_s1,
        LR,
        SCALE,
        DAMPING,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.arange(0, BLOCK)
        col = tl.arange(0, BLOCK)
        offsets = row[:, None] * update_s0 + col[None, :] * update_s1
        valid = (row[:, None] < ROWS) & (col[None, :] < COLS)
        x32 = tl.load(update_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(tl.sum(x32 * x32, axis=1), axis=0))
        denominator = tl.maximum(norm, 1.0e-7)
        x = x32 / denominator
        for idx in range(10):
            gram = _dot_fp32(x, tl.permute(x, (1, 0)))
            gram_square = _dot_fp32(gram, gram)
            if idx < 8:
                a = 3.4445
                b = -4.7750
                c = 2.0315
            else:
                a = 2.0
                b = -1.5
                c = 0.5
            poly = b * gram + c * gram_square
            x = a * x + _dot_fp32(poly, x)
        orthogonal = x * SCALE * DAMPING
        parameter_offsets = row[:, None] * parameter_s0 + col[None, :] * parameter_s1
        parameter = tl.load(parameter_ptr + parameter_offsets, mask=valid, other=0.0).to(tl.float32)
        updated = parameter - LR * orthogonal
        tl.store(parameter_ptr + parameter_offsets, updated, mask=valid)

    @triton.jit
    def gram_ns5_batch_update(
        update0, update1, update2, update3, update4, update5,
        parameter0, parameter1, parameter2, parameter3, parameter4, parameter5,
        LR,
        SCALE,
        DAMPING0,
        DAMPING1,
        DAMPING2,
        DAMPING3,
        DAMPING4,
        DAMPING5,
        BLOCK: tl.constexpr,
        COEFFICIENTS: tl.constexpr,
    ):
        matrix = tl.program_id(0)
        update_ptr = update0
        parameter_ptr = parameter0
        damping = DAMPING0
        if matrix == 1:
            update_ptr = update1
            parameter_ptr = parameter1
            damping = DAMPING1
        elif matrix == 2:
            update_ptr = update2
            parameter_ptr = parameter2
            damping = DAMPING2
        elif matrix == 3:
            update_ptr = update3
            parameter_ptr = parameter3
            damping = DAMPING3
        elif matrix == 4:
            update_ptr = update4
            parameter_ptr = parameter4
            damping = DAMPING4
        elif matrix == 5:
            update_ptr = update5
            parameter_ptr = parameter5
            damping = DAMPING5
        gram_ns5_update(
            update_ptr, parameter_ptr, 96, 1, 96, 1, LR, SCALE, damping,
            70, 96, BLOCK, COEFFICIENTS,
        )

    @triton.jit
    def square_ns10_batch_update(
        update0, update1, update2, update3,
        parameter0, parameter1, parameter2, parameter3,
        LR,
        SCALE,
        DAMPING0,
        DAMPING1,
        DAMPING2,
        DAMPING3,
        BLOCK: tl.constexpr,
    ):
        matrix = tl.program_id(0)
        update_ptr = update0
        parameter_ptr = parameter0
        damping = DAMPING0
        if matrix == 1:
            update_ptr = update1
            parameter_ptr = parameter1
            damping = DAMPING1
        elif matrix == 2:
            update_ptr = update2
            parameter_ptr = parameter2
            damping = DAMPING2
        elif matrix == 3:
            update_ptr = update3
            parameter_ptr = parameter3
            damping = DAMPING3
        square_ns10_update(
            update_ptr, parameter_ptr, 96, 1, 96, 1, LR, SCALE, damping,
            96, 96, BLOCK,
        )

    @triton.jit
    def hybridmuon_persistent_batch_update(
        update0, update1, update2, update3, update4,
        update5, update6, update7, update8, update9,
        parameter0, parameter1, parameter2, parameter3, parameter4,
        parameter5, parameter6, parameter7, parameter8, parameter9,
        LR,
        SCALE_RECT,
        SCALE_SQUARE,
        DAMPING0, DAMPING1, DAMPING2, DAMPING3, DAMPING4,
        DAMPING5, DAMPING6, DAMPING7, DAMPING8, DAMPING9,
        BLOCK: tl.constexpr,
        COEFFICIENTS: tl.constexpr,
    ):
        matrix = tl.program_id(0)
        if matrix < 6:
            update_ptr = update0
            parameter_ptr = parameter0
            damping = DAMPING0
            if matrix == 1:
                update_ptr = update1
                parameter_ptr = parameter1
                damping = DAMPING1
            elif matrix == 2:
                update_ptr = update2
                parameter_ptr = parameter2
                damping = DAMPING2
            elif matrix == 3:
                update_ptr = update3
                parameter_ptr = parameter3
                damping = DAMPING3
            elif matrix == 4:
                update_ptr = update4
                parameter_ptr = parameter4
                damping = DAMPING4
            elif matrix == 5:
                update_ptr = update5
                parameter_ptr = parameter5
                damping = DAMPING5
            gram_ns5_update(
                update_ptr, parameter_ptr, 96, 1, 96, 1,
                LR, SCALE_RECT, damping, 70, 96, BLOCK, COEFFICIENTS,
            )
        else:
            update_ptr = update6
            parameter_ptr = parameter6
            damping = DAMPING6
            if matrix == 7:
                update_ptr = update7
                parameter_ptr = parameter7
                damping = DAMPING7
            elif matrix == 8:
                update_ptr = update8
                parameter_ptr = parameter8
                damping = DAMPING8
            elif matrix == 9:
                update_ptr = update9
                parameter_ptr = parameter9
                damping = DAMPING9
            square_ns10_update(
                update_ptr, parameter_ptr, 96, 1, 96, 1,
                LR, SCALE_SQUARE, damping, 96, 96, BLOCK,
            )

    return (
        triton,
        gram_ns5_update,
        square_ns10_update,
        gram_ns5_batch_update,
        square_ns10_batch_update,
        hybridmuon_persistent_batch_update,
    )


@torch.no_grad()
def fused_hybridmuon_update_(
    parameter: torch.Tensor,
    nesterov_update: torch.Tensor,
    *,
    learning_rate: float,
    matrix_scale: Optional[float] = None,
    damping: float = 1.0,
    coefficient: float = 0.18,
) -> None:
    """Fuse one native Gram-5 or square-NS10 update into one Triton launch.

    This operation never clones, concatenates or packs tensor payloads. The
    caller supplies the Nesterov update and any already-computed Magma damping.
    """
    if parameter.device.type != "musa" or nesterov_update.device != parameter.device:
        raise RuntimeError("the fused HybridMuon kernel requires same-device MUSA tensors")
    if parameter.ndim != 2 or parameter.shape != nesterov_update.shape:
        raise ValueError("parameter and Nesterov update must be equally shaped matrices")
    if nesterov_update.dtype != torch.float32 or not parameter.is_floating_point():
        raise ValueError("the fused HybridMuon kernel expects FP32 Nesterov updates")
    rows, cols = parameter.shape
    if rows > 128 or cols > 128 or rows > cols:
        raise ValueError("the fused kernel supports wide matrices up to 128x128")
    if rows == cols and (rows, cols) != (96, 96):
        raise ValueError("the square DPA4C fused path is specialized for 96x96")
    if rows != cols and (rows, cols) != (70, 96):
        raise ValueError("the rectangular DPA4C fused path is specialized for 70x96")
    if parameter.untyped_storage()._cdata == nesterov_update.untyped_storage()._cdata:
        raise ValueError("parameter and Nesterov update must not alias storage")
    if not math.isfinite(learning_rate) or not math.isfinite(damping) or damping < 0:
        raise ValueError("learning rate and damping must be finite; damping must be nonnegative")
    scale = coefficient * math.sqrt(max(rows, cols)) if matrix_scale is None else float(matrix_scale)
    if not math.isfinite(scale):
        raise ValueError("matrix scale must be finite")
    triton, gram_kernel, square_kernel, _, _, _ = _get_triton_kernels()
    block = triton.next_power_of_2(max(rows, cols))
    args = (
        nesterov_update,
        parameter,
        nesterov_update.stride(0),
        nesterov_update.stride(1),
        parameter.stride(0),
        parameter.stride(1),
        float(learning_rate),
        float(scale),
        float(damping),
        rows,
        cols,
        block,
    )
    if rows == cols:
        square_kernel[(1,)](*args, num_warps=4, num_stages=1, enable_fp_fusion=False)
    else:
        gram_kernel[(1,)](
            *args,
            _GRAM_COEFFICIENTS,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )


@torch.no_grad()
def fused_hybridmuon_step_(
    parameters: Sequence[torch.Tensor],
    nesterov_updates: Sequence[torch.Tensor],
    *,
    learning_rate: float,
    coefficient: float = 0.18,
    damping: Optional[Sequence[float]] = None,
    matrix_scales: Optional[Sequence[float]] = None,
) -> None:
    """Update ten direct matrix views in one persistent device launch."""
    if len(parameters) != 10 or len(nesterov_updates) != 10:
        raise ValueError("DPA4C HybridMuon fused step expects six 70x96 and four 96x96 matrices")
    if damping is None:
        damping = [1.0] * 10
    if len(damping) != 10:
        raise ValueError("one damping scale is required for each matrix")
    if matrix_scales is not None and len(matrix_scales) != 10:
        raise ValueError("one explicit matrix scale is required for each matrix")
    expected = [(70, 96)] * 6 + [(96, 96)] * 4
    if [tuple(t.shape) for t in parameters] != expected:
        raise ValueError("matrix order must be six 70x96 followed by four 96x96 tensors")
    if not math.isfinite(learning_rate) or not math.isfinite(coefficient):
        raise ValueError("learning rate and coefficient must be finite")
    scales = [
        coefficient * math.sqrt(96) if matrix_scales is None else float(value)
        for value in ([None] * 10 if matrix_scales is None else matrix_scales)
    ]
    damping = [float(value) for value in damping]
    device = parameters[0].device
    if any(t.device != device for t in (*parameters, *nesterov_updates)):
        raise ValueError("all HybridMuon tensors must share one MUSA device")
    for parameter, update, damp, scale in zip(parameters, nesterov_updates, damping, scales):
        if parameter.shape != update.shape or parameter.ndim != 2:
            raise ValueError("parameter and Nesterov update shapes must match")
        if parameter.device.type != "musa" or update.device != parameter.device:
            raise RuntimeError("the fused HybridMuon kernel requires same-device MUSA tensors")
        if update.dtype != torch.float32 or not parameter.is_floating_point():
            raise ValueError("the fused HybridMuon kernel expects FP32 Nesterov updates")
        if not math.isfinite(damp) or damp < 0 or not math.isfinite(scale):
            raise ValueError("damping and matrix scale must be finite; damping must be nonnegative")
        if parameter.untyped_storage()._cdata == update.untyped_storage()._cdata:
            raise ValueError("parameter and Nesterov update must not alias storage")

    contiguous = all(t.is_contiguous() for t in (*parameters, *nesterov_updates))
    scale_groups = (len(set(scales[:6])) == 1, len(set(scales[6:])) == 1)
    uniform_parameters = len({tensor.dtype for tensor in parameters}) == 1
    if contiguous and all(scale_groups) and uniform_parameters:
        triton, _, _, _, _, persistent_batch = _get_triton_kernels()
        args = (
            *nesterov_updates,
            *parameters,
            float(learning_rate),
            scales[0],
            scales[6],
            *damping,
            128,
            _GRAM_COEFFICIENTS,
        )
        persistent_batch[(10,)](*args, num_warps=4, num_stages=1, enable_fp_fusion=False)
        return

    for idx, (parameter, update, damp, scale) in enumerate(zip(parameters, nesterov_updates, damping, scales)):
        fused_hybridmuon_update_(
            parameter,
            update,
            learning_rate=learning_rate,
            matrix_scale=scale,
            damping=damp,
            coefficient=coefficient,
        )
