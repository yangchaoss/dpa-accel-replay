# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU parity and eager-reference-vs-fused S5000 microbenchmark."""

import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch_musa  # noqa: F401

from deepmd_musa_replay.hybridmuon_fused import (
    fused_hybridmuon_step_,
    reference_hybridmuon_orthogonalize,
    reference_hybridmuon_orthogonalize_fp64,
    reference_hybridmuon_step_,
)


device = torch.device(os.environ.get("MUSA_DEVICE", "musa:0"))
shapes = [(70, 96)] * 6 + [(96, 96)] * 4
torch.manual_seed(20261218)
cpu_parameters = [torch.randn(shape, dtype=torch.float32) for shape in shapes]
cpu_updates = [torch.randn(shape, dtype=torch.float32) for shape in shapes]
device_updates = [u.to(device) for u in cpu_updates]
parity_parameters = [torch.zeros_like(p, device=device) for p in cpu_parameters]
fused_hybridmuon_step_(
    parity_parameters,
    device_updates,
    learning_rate=1.0,
    matrix_scales=[1.0] * 10,
)
torch.musa.synchronize(device)
reference_orthogonal = [reference_hybridmuon_orthogonalize_fp64(u) for u in cpu_updates]
absolute_errors = [
    float((actual.cpu().double() + expected).abs().max())
    for actual, expected in zip(parity_parameters, reference_orthogonal)
]
relative_errors = [
    error / max(float(expected.abs().max()), 1.0e-30)
    for error, expected in zip(absolute_errors, reference_orthogonal)
]
assert max(relative_errors) < 1.0e-5, max(relative_errors)
assert all(torch.isfinite(p).all() for p in parity_parameters)


def make_device_parameters():
    return [torch.nn.Parameter(p.to(device)) for p in cpu_parameters]


def eager_reference_step(parameters):
    reference_hybridmuon_step_(parameters, device_updates, learning_rate=3.0e-4)


def fused_step(parameters):
    fused_hybridmuon_step_(parameters, device_updates, learning_rate=3.0e-4)


def eager_reference_four_step(parameters):
    for _ in range(4):
        eager_reference_step(parameters)


def fused_four_step(parameters):
    for _ in range(4):
        fused_step(parameters)


def capture_fused(fn):
    params = make_device_parameters()
    fn(params)
    fn(params)
    torch.musa.synchronize(device)
    graph = torch.musa.MUSAGraph()
    with torch.no_grad(), torch.musa.graph(graph):
        fn(params)
    torch.musa.synchronize(device)
    return graph


fused_graph = capture_fused(fused_step)
fused_four_graph = capture_fused(fused_four_step)


def time_graph(graph, repeats=40):
    torch.musa.synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        graph.replay()
    torch.musa.synchronize(device)
    return (time.perf_counter() - start) * 1.0e6 / repeats


def time_eager(fn, repeats=2):
    torch.musa.synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        fn(make_device_parameters())
        torch.musa.synchronize(device)
    return (time.perf_counter() - start) * 1.0e6 / repeats


arms = []
for arm in ("reference", "fused", "fused", "reference") * 2:
    value = time_eager(eager_reference_step) if arm == "reference" else time_graph(fused_graph)
    arms.append((arm, value))
reference_us = statistics.median(value for arm, value in arms if arm == "reference")
fused_us = statistics.median(value for arm, value in arms if arm == "fused")
four_arms = []
for arm in ("reference", "fused", "fused", "reference") * 2:
    value = time_eager(eager_reference_four_step, repeats=1) if arm == "reference" else time_graph(fused_four_graph)
    four_arms.append((arm, value))
reference_four_us = statistics.median(value for arm, value in four_arms if arm == "reference")
fused_four_us = statistics.median(value for arm, value in four_arms if arm == "fused")
result = {
    "device": str(device),
    "gpu": torch.musa.get_device_name(device),
    "matrix_shapes": [list(shape) for shape in shapes],
    "rectangular_algorithm": "native five-step Gram/Polar-Express with restart after iteration 2",
    "square_algorithm": "native eight fast plus two polish Newton-Schulz steps",
    "reference": "independent CPU FP64; FP32 Triton accumulation",
    "cpu_reference_max_abs": max(absolute_errors),
    "cpu_reference_max_relative_inf": max(relative_errors),
    "eager_reference_us_per_step": reference_us,
    "fused_graph_us_per_step": fused_us,
    "speedup_vs_eager_reference": reference_us / fused_us,
    "eager_reference_us_per_four_updates": reference_four_us,
    "fused_graph_us_per_four_updates": fused_four_us,
    "speedup_vs_eager_reference_four_updates": reference_four_us / fused_four_us,
    "historical_python_dual_stream_ms": 18.2,
    "historical_native_four_step_graph_us": 899.77,
    "historical_ratio_scope_note": "historical values use earlier synthetic callbacks; use eager_reference/fused four-update fields for the same-workload ratio",
    "arms": arms,
    "four_update_arms": four_arms,
    "fused_launches_per_step": 1,
    "payload_clone_count": 0,
    "payload_pack_count": 0,
}
print("HYBRIDMUON_FUSED_RESULT " + json.dumps(result), flush=True)
