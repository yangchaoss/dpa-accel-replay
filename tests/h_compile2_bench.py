# SPDX-License-Identifier: LGPL-3.0-or-later
"""S5000 compile-cache probe on the 10x108 / 15x72 synthetic workload."""

import json
import statistics
import time

import torch
import torch_musa  # noqa: F401

from deepmd_musa_ext.device import bind_device
from deepmd_musa_replay.compile2_guard import (
    Compile2Cache,
    DynamicDim,
    ProductEquals,
    StrideEqualsExtent,
    SymbolicContract,
)


device = bind_device(0)
contract = SymbolicContract(
    dimensions=(
        DynamicDim(0, 0, "nframe", 1, 32),
        DynamicDim(0, 1, "nodes_per_frame", 1, 256),
        DynamicDim(1, 0, "payload_extent", 1, 64),
    ),
    products=(ProductEquals(((0, 0), (0, 1)), 1080),),
    strides=(StrideEqualsExtent(0, 0, 0, 1),),
)


def lower(x, payload):
    return (x.square().sum() + payload.square().sum())


inputs = []
for step in range(40):
    shape = (10, 108) if step % 2 == 0 else (15, 72)
    x = torch.arange(shape[0] * shape[1], dtype=torch.float32, device=device).reshape(shape)
    payload = torch.arange(step + 1, dtype=torch.float32, device=device)
    inputs.append((x, payload))

# Exact full metadata keys reproduce the observed zero-hit behavior when a
# per-step extent changes. This control is eager and bounded to the same 40 calls.
exact = Compile2Cache(max_entries=64)
with torch.no_grad():
    for x, payload in inputs:
        exact.call(lower, x, payload)

torch._dynamo.reset()
torch._dynamo.utils.counters.clear()
compile_builds = []


def compile_dynamic(fn, example_args, contract):
    compile_builds.append(tuple(tuple(x.shape) for x in example_args))
    return torch.compile(fn, backend="inductor", dynamic=True, fullgraph=True)


candidate = Compile2Cache(max_entries=8)
latencies_us = []
with torch.no_grad():
    for x, payload in inputs:
        start = time.perf_counter()
        got = candidate.call(lower, x, payload, contract=contract, compile_fn=compile_dynamic)
        torch.musa.synchronize(device)
        latencies_us.append((time.perf_counter() - start) * 1e6)
        torch.testing.assert_close(got, lower(x, payload), atol=1e-4, rtol=1e-5)

counters = {key: dict(value) for key, value in torch._dynamo.utils.counters.items()}
result = {
    "gpu": torch.musa.get_device_name(0),
    "workload": "40 calls, alternating 10x108 and 15x72; payload extent changes each call",
    "exact_key_control": exact.stats(),
    "guarded_bucket_cache": candidate.stats(),
    "compile_wrapper_builds": len(compile_builds),
    "compile_shapes": compile_builds,
    "dynamo_counters": counters,
    "first_call_us": latencies_us[0],
    "steady_median_us": statistics.median(latencies_us[5:]),
    "all_calls_us": latencies_us,
    "result": "PASS",
}
print("COMPILE2_RESULT " + json.dumps(result), flush=True)
