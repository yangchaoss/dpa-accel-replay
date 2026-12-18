# SPDX-License-Identifier: LGPL-3.0-or-later
"""S5000 microbenchmark for direct HybridMuon-shaped dual-stream dispatch."""

import json
import statistics
import time

import torch
import torch_musa  # noqa: F401

from deepmd_musa_ext.device import bind_device
from deepmd_musa_replay.hybridmuon import DualStreamScheduler, direct_parameter_layout


device = bind_device(0)


def make_layout(seed):
    torch.manual_seed(seed)
    adam_p = [torch.nn.Parameter(torch.randn(96, device=device)) for _ in range(7)]
    adam_g = [torch.randn_like(p) for p in adam_p]
    adam_s = [[torch.zeros_like(p), torch.zeros_like(p)] for p in adam_p]
    shapes = [(70, 96)] * 6 + [(96, 96)] * 4
    muon_p = [torch.nn.Parameter(torch.randn(shape, device=device)) for shape in shapes]
    muon_g = [torch.randn_like(p) for p in muon_p]
    muon_s = [[torch.zeros_like(p)] for p in muon_p]
    return direct_parameter_layout(
        adam_p, adam_g, muon_p, muon_g, adam_state=adam_s, muon_state=muon_s
    )


def adam_step(views):
    with torch.no_grad():
        for view in views:
            p, g = view.parameter, view.gradient
            m, v = view.state
            m.mul_(0.9).add_(g, alpha=0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            p.addcdiv_(m, v.sqrt().add_(1e-8), value=-1e-3)


def muon_step(views):
    with torch.no_grad():
        for _ in range(4):
            for view in views:
                q = view.gradient
                q.div_(torch.linalg.vector_norm(q).clamp_min(1e-6))
                for _ in range(4):
                    gram = q @ q.transpose(-2, -1)
                    q.mul_(1.5).add_(gram @ q, alpha=-0.5)
                view.parameter.add_(q, alpha=-1e-3)


def serial_step(layout):
    adam_step(layout.adam)
    muon_step(layout.muon)


def compare_once():
    serial, parallel = make_layout(7654), make_layout(7654)
    scheduler = DualStreamScheduler(device)
    serial_step(serial)
    ticket = scheduler.step(parallel, adam_step, muon_step)
    ticket.synchronize()
    torch.musa.synchronize(device)
    diffs = [
        (a.parameter - b.parameter).abs().max().item()
        for left, right in ((serial.adam, parallel.adam), (serial.muon, parallel.muon))
        for a, b in zip(left, right)
    ]
    return max(diffs)


serial, parallel = make_layout(7654), make_layout(7654)
scheduler = DualStreamScheduler(device)
torch.musa.synchronize(device)
correctness_max_abs = compare_once()


def timed(arm, count=24):
    torch.musa.synchronize(device)
    tickets = []
    start = time.perf_counter()
    if arm == "serial":
        for _ in range(count):
            serial_step(serial)
    else:
        for _ in range(count):
            tickets.append(scheduler.step(parallel, adam_step, muon_step))
    torch.musa.synchronize(device)
    return (time.perf_counter() - start) * 1e6 / count


warmup_tickets = []
for _ in range(5):
    serial_step(serial)
    warmup_tickets.append(scheduler.step(parallel, adam_step, muon_step))
torch.musa.synchronize(device)
warmup_tickets.clear()
arms = [(arm, timed(arm)) for arm in ("serial", "parallel", "parallel", "serial") * 3]
serial_us = statistics.median(value for arm, value in arms if arm == "serial")
parallel_us = statistics.median(value for arm, value in arms if arm == "parallel")
result = {
    "gpu": torch.musa.get_device_name(0),
    "adam_parameters": len(serial.adam),
    "muon_matrices": len(serial.muon),
    "matrix_shapes": [list(v.parameter.shape) for v in serial.muon],
    "clone_count": serial.clone_count,
    "pack_count": serial.pack_count,
    "correctness_max_abs": correctness_max_abs,
    "serial_us_per_step": serial_us,
    "dual_stream_us_per_step": parallel_us,
    "reduction_percent": 100.0 * (serial_us - parallel_us) / serial_us,
    "ab_arms": arms,
    "optimizer_math": "standalone Adam and 4x Newton-Schulz-shaped matrix update; not native HybridMuon",
}
assert correctness_max_abs < 2e-4, result
print("HYBRIDMUON_RESULT " + json.dumps(result), flush=True)
