# SPDX-License-Identifier: LGPL-3.0-or-later
"""Broadcasting MUSA where that bypasses the MUDNN TernaryCall route."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import torch


@lru_cache(maxsize=1)
def _get_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _where_kernel(
        condition_ptr,
        left_ptr,
        right_ptr,
        output_ptr,
        NUMEL: tl.constexpr,
        OUTPUT_SHAPE: tl.constexpr,
        OUTPUT_STRIDES: tl.constexpr,
        CONDITION_STRIDES: tl.constexpr,
        LEFT_STRIDES: tl.constexpr,
        RIGHT_STRIDES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = linear < NUMEL
        remainder = linear
        condition_offset = tl.full((BLOCK,), 0, tl.int32)
        left_offset = tl.full((BLOCK,), 0, tl.int32)
        right_offset = tl.full((BLOCK,), 0, tl.int32)
        for dim in tl.static_range(len(OUTPUT_SHAPE)):
            coordinate = remainder // OUTPUT_STRIDES[dim]
            remainder = remainder % OUTPUT_STRIDES[dim]
            condition_offset += coordinate * CONDITION_STRIDES[dim]
            left_offset += coordinate * LEFT_STRIDES[dim]
            right_offset += coordinate * RIGHT_STRIDES[dim]
        choose_left = tl.load(condition_ptr + condition_offset, mask=valid, other=0)
        left = tl.load(left_ptr + left_offset, mask=valid, other=0)
        right = tl.load(right_ptr + right_offset, mask=valid, other=0)
        output = tl.where(choose_left, left, right)
        tl.store(output_ptr + linear, output, mask=valid)

    return triton, _where_kernel


def _aligned_strides(tensor: torch.Tensor, output_ndim: int) -> tuple[int, ...]:
    leading = output_ndim - tensor.ndim
    sizes = (1,) * leading + tuple(tensor.shape)
    strides = (0,) * leading + tuple(tensor.stride())
    return tuple(0 if size == 1 else stride for size, stride in zip(sizes, strides))


def _where_impl(
    condition: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    if condition.device.type != "musa" or left.device != condition.device or right.device != condition.device:
        raise RuntimeError("musa_where_safe requires all inputs on one MUSA device")
    if condition.dtype != torch.bool:
        raise TypeError("where condition must have bool dtype")
    output_dtype = torch.promote_types(left.dtype, right.dtype)
    left_values = left if left.dtype == output_dtype else left.to(dtype=output_dtype)
    right_values = right if right.dtype == output_dtype else right.to(dtype=output_dtype)
    output_shape = tuple(torch.broadcast_shapes(condition.shape, left.shape, right.shape))
    output = torch.empty(output_shape, dtype=output_dtype, device=left.device)
    numel = output.numel()
    if numel == 0:
        return output
    ndim = len(output_shape)
    output_strides = tuple(
        max(1, _product(output_shape[dim + 1 :])) for dim in range(ndim)
    )
    condition_strides = _aligned_strides(condition, ndim)
    left_strides = _aligned_strides(left, ndim)
    right_strides = _aligned_strides(right, ndim)
    triton, kernel = _get_kernel()
    block = 256
    kernel[(triton.cdiv(numel, block),)](
        condition,
        left_values,
        right_values,
        output,
        numel,
        output_shape,
        output_strides,
        condition_strides,
        left_strides,
        right_strides,
        block,
        num_warps=4,
    )
    return output


def _product(values: Sequence[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


class _MusaWhere(torch.autograd.Function):
    @staticmethod
    def forward(ctx, condition, left, right):
        ctx.save_for_backward(condition)
        ctx.left_shape = tuple(left.shape)
        ctx.right_shape = tuple(right.shape)
        ctx.left_dtype = left.dtype
        ctx.right_dtype = right.dtype
        ctx.left_requires_grad = left.requires_grad
        ctx.right_requires_grad = right.requires_grad
        return _where_impl(condition, left, right)

    @staticmethod
    def backward(ctx, grad_output):
        (condition,) = ctx.saved_tensors
        zero = torch.zeros_like(grad_output)
        grad_left = _where_impl(condition, grad_output, zero) if ctx.left_requires_grad else None
        grad_right = _where_impl(condition, zero, grad_output) if ctx.right_requires_grad else None
        if grad_left is not None:
            grad_left = grad_left.sum_to_size(ctx.left_shape).to(dtype=ctx.left_dtype)
        if grad_right is not None:
            grad_right = grad_right.sum_to_size(ctx.right_shape).to(dtype=ctx.right_dtype)
        return None, grad_left, grad_right


def musa_where_safe(
    condition: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """MUSA equivalent of ``torch.where`` for broadcastable values.

    The Triton kernel emits a typed select over tensor strides directly, so FP64
    payloads never enter the MUDNN ``TernaryCall`` implementation. Autograd
    applies the same select to the incoming gradient and reduces broadcast axes.
    """
    return _MusaWhere.apply(condition, left, right)
