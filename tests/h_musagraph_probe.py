# SPDX-License-Identifier: LGPL-3.0-or-later
"""Synthetic S5000 graph replay for fixed n_node and E-only buckets."""

import json
import statistics
import time

import torch
import torch_musa  # noqa: F401

from deepmd_musa_replay.engine import ShapeBucketGraphEngine
from deepmd_musa_ext.device import bind_device


device = bind_device(0)
torch.manual_seed(20261218)
engine = ShapeBucketGraphEngine(
    device, {"cache_budget_bytes": 256 << 20}, buckets=(2048, 4096), slots=2, graph_bytes=32 << 20
)


def lower(a, n_node, local, edge, vec, mask, *unused):
    weighted = vec * mask.unsqueeze(1)
    value = weighted.square().sum() + n_node.float().sum() * 0.001
    value = value + local.float().sum() * 0.001 + a.float().sum() * 0.0001
    return {"loss": value}


def sample(frames, atoms_per_frame, edges):
    atoms = frames * atoms_per_frame
    n_node = torch.full((frames,), atoms_per_frame, dtype=torch.long, device=device)
    local = n_node
    a = torch.arange(atoms, dtype=torch.long, device=device) % 4
    i = torch.arange(edges, dtype=torch.long, device=device)
    edge = torch.stack((i % atoms, (i + 1) % atoms))
    vec = torch.stack((torch.sin(i.float()), torch.cos(i.float()), torch.ones_like(i.float())), dim=1)
    mask = (i % 7) != 0
    return (a, n_node, local, edge, vec, mask, *([None] * 8))


sequence = []
for step in range(40):
    if step % 2 == 0:
        sequence.append(sample(10, 108, 1200 + (step % 4) * 160))
    else:
        sequence.append(sample(15, 72, 1056 + (step % 4) * 192))

with torch.no_grad():
    errors = []
    for sample_args in sequence:
        replayed = engine.run(lower, *sample_args)
        assert replayed is not None, engine.last_capture_error or engine.count
        reference = lower(*sample_args)["loss"]
        torch.testing.assert_close(replayed["loss"], reference, atol=2e-4, rtol=2e-5)
        errors.append((replayed["loss"] - reference).abs().item())

assert engine.count["captures"] == 2, engine.count
capture_count = engine.count["captures"]
calls = len(sequence)
hit_rate = (calls - capture_count) / calls


def timed(replay):
    repeats = 5
    torch.musa.synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            for sample_args in sequence:
                if replay:
                    assert engine.run(lower, *sample_args) is not None
                else:
                    lower(*sample_args)
    torch.musa.synchronize(device)
    return (time.perf_counter() - start) * 1e6 / (calls * repeats)


arms = [(arm, timed(bool(arm))) for arm in (0, 1, 1, 0) * 3]
native_us = statistics.median(value for arm, value in arms if arm == 0)
replay_us = statistics.median(value for arm, value in arms if arm == 1)

failure_engine = ShapeBucketGraphEngine(
    device, {"cache_budget_bytes": 256 << 20}, buckets=(2048, 4096), slots=1, graph_bytes=32 << 20
)
failure_calls = [0]


def capture_fails_once(*args):
    failure_calls[0] += 1
    if failure_calls[0] == 1:
        raise RuntimeError("synthetic capture build fault")
    return lower(*args)


failure_args = sequence[0]
edges_before = failure_args[3].clone()
with torch.no_grad():
    assert failure_engine.run(capture_fails_once, *failure_args) is None
    native_fallback = capture_fails_once(*failure_args)
    torch.testing.assert_close(native_fallback["loss"], lower(*failure_args)["loss"])
assert torch.equal(edges_before, failure_args[3])
assert failure_engine.count["capture_failures"] == 1 and not failure_engine.cache

result = {
    "gpu": torch.musa.get_device_name(0),
    "workload": "40 simulated calls alternating n_node=[10x108,15x72]; E varies within 2048 bucket",
    "captures": capture_count,
    "hits": calls - capture_count,
    "hit_rate": hit_rate,
    "native_us_per_call": native_us,
    "replay_us_per_call": replay_us,
    "speedup": native_us / replay_us,
    "ab_arms": arms,
    "max_abs_error": float(max(errors)),
    "capture_failure_fallback": True,
    "capture_failure_count": failure_engine.count["capture_failures"],
    "capture_error": failure_engine.last_capture_error,
}
print("MUSAGRAPH_RESULT " + json.dumps(result), flush=True)
engine.clear()
failure_engine.clear()
