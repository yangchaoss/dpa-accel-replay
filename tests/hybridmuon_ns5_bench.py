#!/usr/bin/env python3
"""Benchmark the generalized native HybridMuon path on a S5000 image.

Two arms are recorded:

* ``legacy``  — the ten 70x96 / 96x96 matrices, orthogonalize-only, one launch.
* ``full_group`` — the ten real Muon matrices (momentum + Magma enabled) plus
  the seven real Adam parameters, captured in a single MUSAGraph.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from deepmd_musa_replay.hybridmuon_native import NativeHybridMuonNS5


LEGACY_SHAPES = [(70, 96)] * 6 + [(96, 96)] * 4
MUON_SHAPES = [(16, 48), (24, 8), (16, 96), (48, 16), (4, 4), (4, 4), (4, 2),
               (70, 96), (96, 96), (96, 96)]
ADAM_SHAPES = [(119, 8), (1, 16), (96,), (96,), (96,), (96, 1), (1,)]


def cpu_reference(update: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    value = update.to(dtype=dtype).unsqueeze(0)
    norm = torch.linalg.vector_norm(value)
    value = value / norm.clamp(min=1.0e-7)
    for _ in range(5):
        gram = torch.bmm(value, value.transpose(1, 2))
        gram_square = torch.bmm(gram, gram)
        polynomial = -4.7750 * gram + 2.0315 * gram_square
        value = 3.4445 * value + torch.bmm(polynomial, value)
    return value[0]


def relative_inf(actual: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = (actual.double() - reference.double()).abs().max()
    denominator = reference.double().abs().max().clamp_min(1.0e-30)
    return float(numerator / denominator)


def graph_latency(graph, iterations: int) -> float:
    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) / iterations)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--cpu-reference-only", action="store_true")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--four-step-iterations", type=int, default=50)
    parser.add_argument("--group-iterations", type=int, default=100)
    args = parser.parse_args()

    if args.cpu_reference_only:
        torch.manual_seed(20261219)
        errors32 = []
        errors64 = []
        for shape in LEGACY_SHAPES:
            update = torch.randn(shape, dtype=torch.float32)
            errors32.append(relative_inf(cpu_reference(update, torch.float32),
                                         cpu_reference(update, torch.float64)))
            errors64.append(0.0)
        print(
            "HYBRIDMUON_NS5_CPU_REFERENCE "
            + json.dumps(
                {
                    "algorithm": "FP32 Gram + 5-step Newton-Schulz",
                    "seed": 20261219,
                    "shapes": {"70x96": 6, "96x96": 4},
                    "max_relative_inf_error_fp32_vs_fp64": max(errors32),
                    "per_matrix_relative_inf_error_fp32_vs_fp64": errors32,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return

    if args.build_dir is None:
        parser.error("--build-dir is required unless --cpu-reference-only is set")

    import torch_musa  # noqa: F401

    device = torch.device("musa:0")
    torch.musa.set_device(device)
    torch.manual_seed(20261219)

    # --- legacy orthogonalize-only arm -------------------------------------
    updates_cpu = [torch.randn(shape, dtype=torch.float32) for shape in LEGACY_SHAPES]
    updates = [tensor.to(device) for tensor in updates_cpu]
    parameters = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in LEGACY_SHAPES]
    native = NativeHybridMuonNS5(args.build_dir)
    learning_rate = 3.0e-4
    scale = 0.18 * math.sqrt(96.0)
    native.apply_(updates, parameters, learning_rate=learning_rate)
    torch.musa.synchronize(device)

    fp32_errors = []
    fp64_errors = []
    for update_cpu, parameter in zip(updates_cpu, parameters):
        actual = parameter.cpu()
        reference32 = -learning_rate * scale * cpu_reference(update_cpu, torch.float32)
        reference64 = -learning_rate * scale * cpu_reference(update_cpu, torch.float64)
        fp32_errors.append(relative_inf(actual, reference32))
        fp64_errors.append(relative_inf(actual, reference64))

    one_step = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in LEGACY_SHAPES]
    single_graph = torch.musa.MUSAGraph()
    with torch.no_grad(), torch.musa.graph(single_graph):
        native.apply_(updates, one_step, learning_rate=learning_rate)
    torch.musa.synchronize(device)
    for _ in range(10):
        single_graph.replay()
    torch.musa.synchronize(device)
    single_ms = graph_latency(single_graph, args.iterations)

    # --- full real-group arm ----------------------------------------------
    lr = 1.0e-4
    muon_grads = [torch.randn(shape, dtype=torch.float32, device=device) for shape in MUON_SHAPES]
    muon_params = [torch.randn(shape, dtype=torch.float32, device=device) for shape in MUON_SHAPES]
    muon_bufs = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in MUON_SHAPES]
    muon_scores = [torch.full((1,), 0.5, dtype=torch.float32, device=device) for _ in MUON_SHAPES]
    adam_grads = [torch.randn(shape, dtype=torch.float32, device=device) for shape in ADAM_SHAPES]
    adam_params = [torch.randn(shape, dtype=torch.float32, device=device) for shape in ADAM_SHAPES]
    adam_ea = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in ADAM_SHAPES]
    adam_eas = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in ADAM_SHAPES]
    betas = (0.9, 0.999)
    step_sizes = [lr / (1.0 - betas[0] ** (k + 1)) for k in range(len(ADAM_SHAPES))]
    bias_corr2s = [1.0 - betas[1] ** (k + 1) for k in range(len(ADAM_SHAPES))]

    def full_step():
        native.apply_step(
            muon_grads, muon_params, learning_rate=lr, momentum=0.95,
            momentum_buffers=muon_bufs, magma_scores=muon_scores,
        )
        native.apply_adam(
            adam_grads, adam_ea, adam_eas, adam_params,
            step_sizes, bias_corr2s, beta1=betas[0], beta2=betas[1],
        )

    group_graph = torch.musa.MUSAGraph()
    with torch.no_grad(), torch.musa.graph(group_graph):
        full_step()
    torch.musa.synchronize(device)
    for _ in range(10):
        group_graph.replay()
    torch.musa.synchronize(device)
    group_ms = graph_latency(group_graph, args.group_iterations)

    native.close()
    result = {
        "gpu": torch.musa.get_device_name(device),
        "algorithm": "FP32 Gram + 5-step Newton-Schulz",
        "legacy": {
            "shapes": {"70x96": 6, "96x96": 4},
            "max_relative_inf_error_vs_cpu_fp32": max(fp32_errors),
            "max_relative_inf_error_vs_cpu_fp64": max(fp64_errors),
            "musagraph_single_step_ms": single_ms,
            "iterations": args.iterations,
        },
        "full_group": {
            "muon_matrices": len(MUON_SHAPES),
            "adam_params": len(ADAM_SHAPES),
            "musagraph_full_step_ms": group_ms,
            "iterations": args.group_iterations,
        },
    }
    print("HYBRIDMUON_NS5 " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
