#!/usr/bin/env python3
"""Check native MUSA FP32 HybridMuon NS5 correctness and MUSAGraph latency."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
from pathlib import Path

import torch


SHAPES = [(70, 96)] * 6 + [(96, 96)] * 4
WORKSPACE_FLOATS_PER_MATRIX = 4 * 96 * 96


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


def current_stream_handle() -> ctypes.c_void_p:
    stream = torch.musa.current_stream()
    handle = getattr(stream, "musa_stream", None)
    if callable(handle):
        handle = handle()
    if handle is None:
        handle = getattr(stream, "stream", None)
    if handle is None:
        raise RuntimeError(f"cannot read MUSA stream handle from {type(stream)!r}")
    if hasattr(handle, "value"):
        handle = handle.value
    return ctypes.c_void_p(int(handle))


def bind_bridge(path: Path):
    bridge = ctypes.CDLL(str(path))
    bridge.r3_musa_load_hybrid_module.argtypes = [ctypes.c_char_p]
    bridge.r3_musa_load_hybrid_module.restype = ctypes.c_int
    bridge.r3_musa_launch_hybridmuon_ns5.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    bridge.r3_musa_launch_hybridmuon_ns5.restype = ctypes.c_int
    bridge.r3_musa_unload_module.restype = ctypes.c_int
    return bridge


def launch(bridge, updates, parameters, workspace, learning_rate: float) -> None:
    update_ptrs = (ctypes.c_void_p * 10)(
        *(ctypes.c_void_p(t.data_ptr()) for t in updates)
    )
    parameter_ptrs = (ctypes.c_void_p * 10)(
        *(ctypes.c_void_p(t.data_ptr()) for t in parameters)
    )
    status = bridge.r3_musa_launch_hybridmuon_ns5(
        update_ptrs,
        parameter_ptrs,
        ctypes.c_void_p(workspace.data_ptr()),
        ctypes.c_float(learning_rate),
        current_stream_handle(),
    )
    if status:
        raise RuntimeError(f"muLaunchKernel(HybridMuon NS5) failed: {status}")


def graph_latency(graph, iterations: int, device) -> float:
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
    args = parser.parse_args()

    if args.cpu_reference_only:
        torch.manual_seed(20261219)
        errors = []
        for shape in SHAPES:
            update = torch.randn(shape, dtype=torch.float32)
            errors.append(
                relative_inf(
                    cpu_reference(update, torch.float32),
                    cpu_reference(update, torch.float64),
                )
            )
        print(
            "HYBRIDMUON_NS5_CPU_REFERENCE "
            + json.dumps(
                {
                    "algorithm": "FP32 Gram + 5-step Newton-Schulz",
                    "seed": 20261219,
                    "shapes": {"70x96": 6, "96x96": 4},
                    "max_relative_inf_error_fp32_vs_fp64": max(errors),
                    "per_matrix_relative_inf_error_fp32_vs_fp64": errors,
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
    updates_cpu = [torch.randn(shape, dtype=torch.float32) for shape in SHAPES]
    updates = [tensor.to(device) for tensor in updates_cpu]
    parameters = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in SHAPES]
    workspace = torch.empty(
        (10 * WORKSPACE_FLOATS_PER_MATRIX,), dtype=torch.float32, device=device
    )
    bridge = bind_bridge(args.build_dir / "libmusa_driver_bridge.so")
    status = bridge.r3_musa_load_hybrid_module(
        str(args.build_dir / "hybridmuon_ns5.mubin").encode()
    )
    if status:
        raise RuntimeError(f"muModuleLoad/muModuleGetFunction failed: {status}")

    learning_rate = 3.0e-4
    scale = 0.18 * math.sqrt(96.0)
    launch(bridge, updates, parameters, workspace, learning_rate)
    torch.musa.synchronize(device)

    fp32_errors = []
    fp64_errors = []
    for update_cpu, parameter in zip(updates_cpu, parameters):
        actual = parameter.cpu()
        reference32 = -learning_rate * scale * cpu_reference(update_cpu, torch.float32)
        reference64 = -learning_rate * scale * cpu_reference(update_cpu, torch.float64)
        fp32_errors.append(relative_inf(actual, reference32))
        fp64_errors.append(relative_inf(actual, reference64))

    one_step_parameters = [
        torch.zeros(shape, dtype=torch.float32, device=device) for shape in SHAPES
    ]
    single_graph = torch.musa.MUSAGraph()
    with torch.no_grad(), torch.musa.graph(single_graph):
        launch(bridge, updates, one_step_parameters, workspace, learning_rate)
    torch.musa.synchronize(device)
    for _ in range(10):
        single_graph.replay()
    torch.musa.synchronize(device)
    single_ms = graph_latency(single_graph, args.iterations, device)

    four_step_parameters = [
        torch.zeros(shape, dtype=torch.float32, device=device) for shape in SHAPES
    ]
    four_step_graph = torch.musa.MUSAGraph()
    with torch.no_grad(), torch.musa.graph(four_step_graph):
        for _ in range(4):
            launch(bridge, updates, four_step_parameters, workspace, learning_rate)
    torch.musa.synchronize(device)
    for _ in range(5):
        four_step_graph.replay()
    torch.musa.synchronize(device)
    four_step_ms = graph_latency(four_step_graph, args.four_step_iterations, device)

    unload_status = bridge.r3_musa_unload_module()
    if unload_status:
        raise RuntimeError(f"muModuleUnload failed: {unload_status}")
    result = {
        "gpu": torch.musa.get_device_name(device),
        "algorithm": "FP32 Gram + 5-step Newton-Schulz",
        "shapes": {"70x96": 6, "96x96": 4},
        "max_relative_inf_error_vs_cpu_fp32": max(fp32_errors),
        "max_relative_inf_error_vs_cpu_fp64": max(fp64_errors),
        "per_matrix_relative_inf_error_vs_cpu_fp32": fp32_errors,
        "per_matrix_relative_inf_error_vs_cpu_fp64": fp64_errors,
        "musagraph_single_step_ms": single_ms,
        "musagraph_four_steps_ms": four_step_ms,
        "single_step_iterations": args.iterations,
        "four_step_iterations": args.four_step_iterations,
    }
    print("HYBRIDMUON_NS5 " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
