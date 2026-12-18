# SPDX-License-Identifier: LGPL-3.0-or-later
"""Find the smallest MUSA torch.where input that reaches MUDNN TernaryCall."""

import json

import torch
import torch_musa  # noqa: F401

from deepmd_musa_replay.where_compat import musa_where_safe


DEVICE = torch.device("musa:0")


def record(name, condition, left, right):
    meta = {
        "name": name,
        "condition_shape": list(condition.shape),
        "condition_stride": list(condition.stride()),
        "left_dtype": str(left.dtype),
        "left_shape": list(left.shape),
        "left_stride": list(left.stride()),
        "right_dtype": str(right.dtype),
        "right_shape": list(right.shape),
        "right_stride": list(right.stride()),
    }
    try:
        result = torch.where(condition, left, right)
        torch.musa.synchronize(DEVICE)
        meta.update(status="PASS", output_dtype=str(result.dtype), output_shape=list(result.shape))
    except Exception as exc:  # record exact dispatcher/backend failures per case
        meta.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        try:
            torch.musa.synchronize(DEVICE)
        except Exception as sync_exc:
            meta["sync_error"] = f"{type(sync_exc).__name__}: {sync_exc}"
    print("MUSA_WHERE_CASE " + json.dumps(meta), flush=True)


def safe_record(name, condition, left, right):
    expected = torch.where(condition.cpu(), left.cpu(), right.cpu())
    actual = musa_where_safe(condition, left, right)
    torch.musa.synchronize(DEVICE)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.0, atol=0.0)
    print(
        "MUSA_WHERE_SAFE "
        + json.dumps({"name": name, "status": "PASS", "output_dtype": str(actual.dtype)}),
        flush=True,
    )


for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
    name = str(dtype).split(".")[-1]
    record(
        f"scalar_{name}",
        torch.tensor(True, device=DEVICE),
        torch.tensor(1.25, dtype=dtype, device=DEVICE),
        torch.tensor(-0.75, dtype=dtype, device=DEVICE),
    )
    record(
        f"contiguous_2x3_{name}",
        torch.tensor([[True, False, True], [False, True, False]], device=DEVICE),
        torch.arange(6, dtype=dtype, device=DEVICE).reshape(2, 3),
        torch.ones((2, 3), dtype=dtype, device=DEVICE),
    )

record(
    "fp64_broadcast_row",
    torch.tensor([[True, False, True]], device=DEVICE),
    torch.arange(6, dtype=torch.float64, device=DEVICE).reshape(2, 3),
    torch.ones((1, 3), dtype=torch.float64, device=DEVICE),
)
record(
    "fp64_broadcast_scalar",
    torch.tensor([[True, False, True], [False, True, False]], device=DEVICE),
    torch.arange(6, dtype=torch.float64, device=DEVICE).reshape(2, 3),
    torch.tensor(0.5, dtype=torch.float64, device=DEVICE),
)
record(
    "fp64_noncontiguous",
    torch.tensor([[True, False, True], [False, True, False]], device=DEVICE),
    torch.arange(12, dtype=torch.float64, device=DEVICE).reshape(2, 6)[:, ::2],
    torch.ones((2, 3), dtype=torch.float64, device=DEVICE),
)
record(
    "mixed_fp64_fp32",
    torch.tensor([[True, False, True], [False, True, False]], device=DEVICE),
    torch.arange(6, dtype=torch.float64, device=DEVICE).reshape(2, 3),
    torch.ones((2, 3), dtype=torch.float32, device=DEVICE),
)

safe_record(
    "fp64_scalar",
    torch.tensor(True, device=DEVICE),
    torch.tensor(1.25, dtype=torch.float64, device=DEVICE),
    torch.tensor(-0.75, dtype=torch.float64, device=DEVICE),
)
safe_record(
    "fp64_broadcast_noncontiguous",
    torch.tensor([[True, False, True]], device=DEVICE),
    torch.arange(12, dtype=torch.float64, device=DEVICE).reshape(2, 6)[:, ::2],
    torch.ones((1, 3), dtype=torch.float64, device=DEVICE),
)
safe_record(
    "mixed_fp64_fp32",
    torch.tensor([[True, False, True], [False, True, False]], device=DEVICE),
    torch.arange(6, dtype=torch.float64, device=DEVICE).reshape(2, 3),
    torch.ones((2, 3), dtype=torch.float32, device=DEVICE),
)

left_base = torch.arange(6, dtype=torch.float64, device=DEVICE, requires_grad=True)
left = left_base.view(2, 3)
right = torch.ones((1, 3), dtype=torch.float32, device=DEVICE, requires_grad=True)
condition = torch.tensor([[True, False, True], [False, True, False]], device=DEVICE)
musa_where_safe(condition, left, right).sum().backward()
torch.testing.assert_close(left_base.grad, condition.reshape(-1).to(torch.float64))
torch.testing.assert_close(
    right.grad,
    condition.logical_not().sum(dim=0, keepdim=True).to(torch.float32),
)
print("MUSA_WHERE_SAFE_AUTOGRAD PASS", flush=True)
