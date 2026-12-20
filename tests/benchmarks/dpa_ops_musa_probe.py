#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""S5000 probe for the ``deepmd::`` dispatcher surface.

A fresh-process MTT S5000 probe that:

* reports the ``torch_musa`` device type and the dispatch key resolved by the
  registered ``deepmd::`` kernels, and asserts that key has a kernel for each
  required operator;
* sweeps the Nano / Mini / Air / Plus / DPA4 HybridMuon NS5 matrix groups
  (including a ``>16``-tensor group) through ``deepmd::hybridmuon_ns5_step``,
  checks the written update against CPU FP32 / FP64 five-step references and
  times the dispatched path against the equivalent eager PyTorch expression;
* runs ``torch.library.opcheck`` for the required operators on MUSA;
* with ``--build-dir`` re-runs a momentum + Magma group through the native
  single-block kernel to show the Nano fast path is unchanged.
"""

from __future__ import annotations

import argparse
import json
import math

import torch
import torch_musa  # noqa: F401

from deepmd_musa_replay import dpa_ops

NS_A, NS_B, NS_C = 3.4445, -4.7750, 2.0315
REQUIRED_OPS = ("hybridmuon_ns5_step", "v22_build_graph", "segment_reduce_csr")
SWEEPS = {
    "nano": [(70, 96)] * 6 + [(96, 96)] * 4,
    "mini": [(128, 128)] * 8,
    "air_plus": [(256, 256)] * 6 + [(256, 512)] * 3 + [(512, 512)] * 2,
    "dpa4": [(512, 512)] * 4 + [(768, 256)] * 2,
    "wide_group_20": [(256, 256)] * 20,
}


def ns5_reference(update: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    value = update.to(dtype=dtype).unsqueeze(0)
    value = value / torch.linalg.vector_norm(value).clamp(min=1.0e-7)
    for _ in range(5):
        gram = torch.bmm(value, value.transpose(1, 2))
        value = NS_A * value + torch.bmm(NS_B * gram + NS_C * torch.bmm(gram, gram), value)
    return value[0]


def relative_inf(actual: torch.Tensor, reference: torch.Tensor) -> float:
    actual = actual.detach().cpu()
    reference = reference.detach().cpu()
    numerator = (actual.double() - reference.double()).abs().max()
    denominator = reference.double().abs().max().clamp_min(1.0e-30)
    return float(numerator / denominator)


def eager_step(updates, parameters, lr, coeff, weight_decay) -> None:
    decay = 1.0 - lr * weight_decay
    for update, parameter in zip(updates, parameters):
        scale = lr * coeff * math.sqrt(float(max(parameter.shape)))
        parameter.mul_(decay).sub_(scale * ns5_reference(update, torch.float32))


def time_ms(fn, iterations: int, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    torch.musa.synchronize()
    return float(start.elapsed_time(end) / iterations)


def csr_fixtures(device):
    dst = torch.tensor([0, 1, 1, 2, 2], dtype=torch.int64, device=device)
    mask = torch.tensor([1, 1, 0, 1, 1], dtype=torch.bool, device=device)
    keys = torch.where(mask, dst, torch.full_like(dst, 3))
    order = torch.argsort(keys, stable=True)
    positions = torch.arange(4, dtype=torch.int64, device=device)
    ptr = torch.searchsorted(keys.index_select(0, order), positions)
    data = torch.randn(5, 7, device=device)
    return data, dst, order, ptr, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--build-dir", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.musa.set_device(device)
    torch.manual_seed(20261218)

    target = dpa_ops.musa_dispatch_target()
    key = None if target is None else target[1]
    op_names = REQUIRED_OPS + ("hybridmuon_adam_step",)
    dispatch = {
        "device_type": None if target is None else target[0],
        "dispatch_key": key,
        "kernels": {
            op: bool(key) and torch._C._dispatch_has_kernel_for_dispatch_key(f"deepmd::{op}", key)
            for op in op_names
        },
    }
    assert target is not None and all(dispatch["kernels"].values()), dispatch

    lr, coeff = 3.0e-4, 0.18
    sweep_results = {}
    for name, shapes in SWEEPS.items():
        updates = [torch.randn(shape, device=device) for shape in shapes]
        parameters = [torch.zeros(shape, device=device) for shape in shapes]
        dpa_ops.hybridmuon_ns5_step(updates, parameters, learning_rate=lr, lr_adjust_coeff=coeff)
        torch.musa.synchronize()
        errors32, errors64 = [], []
        for update, parameter, shape in zip(updates, parameters, shapes):
            cpu = update.cpu()
            scale = lr * coeff * math.sqrt(float(max(shape)))
            ref32 = ns5_reference(cpu, torch.float32)
            ref64 = ns5_reference(cpu, torch.float64)
            errors32.append(relative_inf(parameter.cpu(), -scale * ref32))
            errors64.append(relative_inf(parameter.cpu(), -scale * ref64))

        timed_params = [torch.zeros(shape, device=device) for shape in shapes]
        dispatched_ms = time_ms(
            lambda: dpa_ops.hybridmuon_ns5_step(
                updates, timed_params, learning_rate=lr, lr_adjust_coeff=coeff
            ),
            args.iterations,
        )
        eager_params = [torch.zeros(shape, device=device) for shape in shapes]
        eager_ms = time_ms(
            lambda: eager_step(updates, eager_params, lr, coeff, 0.0), args.iterations
        )
        sweep_results[name] = {
            "matrices": len(shapes),
            "max_side": max(max(shape) for shape in shapes),
            "dispatched_ms": dispatched_ms,
            "eager_ms": eager_ms,
            "speedup": eager_ms / dispatched_ms,
            "max_rel_err_vs_cpu_fp32": max(errors32),
            "max_rel_err_vs_cpu_fp64": max(errors64),
        }
        assert max(errors32) < 1.0e-5 and max(errors64) < 1.0e-5, (name, errors32, errors64)

    # Momentum + Magma + weight decay on a mixed Nano/DPA4 group.
    mixed = SWEEPS["nano"] + SWEEPS["dpa4"]
    momentum, weight_decay = 0.95, 0.01
    updates = [torch.randn(shape, device=device) for shape in mixed]
    parameters = [torch.randn(shape, device=device) for shape in mixed]
    buffers = [torch.zeros(shape, device=device) for shape in mixed]
    scores = [torch.full((1,), 0.5, device=device) for _ in mixed]
    full_ms = time_ms(
        lambda: dpa_ops.hybridmuon_ns5_step(
            updates,
            parameters,
            learning_rate=lr,
            lr_adjust_coeff=coeff,
            momentum=momentum,
            momentum_buffers=buffers,
            magma_scores=scores,
            weight_decay=weight_decay,
        ),
        args.iterations,
    )
    assert all(bool(torch.isfinite(p).all()) for p in parameters)

    data, dst, order, ptr, mask = csr_fixtures(device)
    xyz = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]],
        device=device,
    )
    types = torch.tensor([[0, 1, 0, 0]], dtype=torch.int64, device=device)
    owner = torch.tensor([[0, 1, 2, 0]], dtype=torch.int64, device=device)
    checks = {
        "hybridmuon_ns5_step": torch.library.opcheck(
            torch.ops.deepmd.hybridmuon_ns5_step,
            (
                [torch.randn(128, 256, device=device) for _ in range(3)],
                [torch.zeros(128, 256, device=device) for _ in range(3)],
                [torch.zeros(128, 256, device=device) for _ in range(3)],
                [torch.full((1,), 0.5, device=device) for _ in range(3)],
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 0.95, True, True,
            ),
            raise_exception=False,
        ),
        "v22_build_graph": torch.library.opcheck(
            torch.ops.deepmd.v22_build_graph, (xyz, types, owner, 3, 1.0), raise_exception=False
        ),
        "segment_reduce_csr": torch.library.opcheck(
            torch.ops.deepmd.segment_reduce_csr,
            (data, dst, order, ptr, mask),
            raise_exception=False,
        ),
    }
    assert all(value == "SUCCESS" for row in checks.values() for value in row.values()), checks

    native = None
    if args.build_dir is not None:
        from deepmd_musa_replay.hybridmuon_native import NativeHybridMuonNS5

        nano_updates = [torch.randn(shape, device=device) for shape in SWEEPS["nano"]]
        init_params = [torch.randn(shape, device=device) for shape in SWEEPS["nano"]]

        native_params = [t.clone() for t in init_params]
        native_buffers = [torch.zeros(shape, device=device) for shape in SWEEPS["nano"]]
        native_scores = [torch.full((1,), 0.5, device=device) for _ in SWEEPS["nano"]]
        general_params = [t.clone() for t in init_params]
        general_buffers = [torch.zeros(shape, device=device) for shape in SWEEPS["nano"]]
        general_scores = [torch.full((1,), 0.5, device=device) for _ in SWEEPS["nano"]]

        module = NativeHybridMuonNS5(args.build_dir)
        module.apply_step(
            nano_updates, native_params, learning_rate=lr, lr_adjust_coeff=coeff,
            momentum=momentum, momentum_buffers=native_buffers, magma_scores=native_scores,
            weight_decay=weight_decay,
        )
        dpa_ops.hybridmuon_ns5_step(
            nano_updates, general_params, learning_rate=lr, lr_adjust_coeff=coeff,
            momentum=momentum, momentum_buffers=general_buffers, magma_scores=general_scores,
            weight_decay=weight_decay,
        )
        torch.musa.synchronize()
        agreement = max(
            relative_inf(n, g) for n, g in zip(native_params, general_params)
        )
        timed_params = [t.clone() for t in init_params]
        timed_buffers = [torch.zeros(shape, device=device) for shape in SWEEPS["nano"]]
        timed_scores = [torch.full((1,), 0.5, device=device) for _ in SWEEPS["nano"]]
        native_ms = time_ms(
            lambda: module.apply_step(
                nano_updates, timed_params, learning_rate=lr, lr_adjust_coeff=coeff,
                momentum=momentum, momentum_buffers=timed_buffers, magma_scores=timed_scores,
                weight_decay=weight_decay,
            ),
            args.iterations,
        )
        module.close()
        native = {
            "matrices": len(SWEEPS["nano"]),
            "native_ms": native_ms,
            "max_rel_diff_native_vs_dispatched": agreement,
        }

    result = {
        "gpu": torch.musa.get_device_name(device),
        "torch": torch.__version__,
        "torch_musa": torch_musa.__version__,
        "dispatch": dispatch,
        "sweeps": sweep_results,
        "full_group_momentum_magma": {"matrices": len(mixed), "ms": full_ms},
        "opcheck": checks,
        "native": native,
    }
    torch.musa.synchronize(device)
    print("DPA_OPS_MUSA " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
