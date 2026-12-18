#!/usr/bin/env python3
"""Bounded S5000 check for one-warp high-accuracy fused HybridMuon."""

import json
import os

import torch
import torch_musa  # noqa: F401

from deepmd_musa_replay.hybridmuon_fused import (
    _GRAM_COEFFICIENTS,
    _get_triton_kernels,
    reference_hybridmuon_orthogonalize_fp64,
)


def main():
    device = torch.device("musa:0")
    warps = int(os.environ.get("WAVE4_WARPS", "1"))
    _, gram, _, _, _ = _get_triton_kernels()
    torch.manual_seed(20261218)
    update_cpu = torch.randn((70, 96), dtype=torch.float32)
    update = update_cpu.to(device)
    parameter = torch.zeros_like(update)
    args = (
        update, parameter, 96, 1, 96, 1, 1.0, 1.0, 1.0,
        70, 96, 128, _GRAM_COEFFICIENTS,
    )
    compiled = gram.warmup(
        *args, grid=(1,), num_warps=warps, num_stages=1,
        enable_fp_fusion=False,
    )
    metadata = getattr(compiled, "metadata", None)
    shared = getattr(metadata, "shared", None)
    result = {
        "gpu": torch.musa.get_device_name(device),
        "shape": [70, 96],
        "num_warps": warps,
        "shared_bytes": shared,
    }
    if shared is not None and shared > 65536:
        result["launch"] = "skipped: shared memory above 64 KiB gate"
        print("WAVE4_WARP_PROBE " + json.dumps(result), flush=True)
        return

    gram[(1,)](*args, num_warps=warps, num_stages=1, enable_fp_fusion=False)
    torch.musa.synchronize(device)
    reference = reference_hybridmuon_orthogonalize_fp64(update_cpu)
    relative_error = float((parameter.cpu().double() + reference).abs().max() /
                           reference.abs().max().clamp_min(1.0e-30))
    graph = torch.musa.MUSAGraph()
    with torch.no_grad(), torch.musa.graph(graph):
        gram[(1,)](*args, num_warps=warps, num_stages=1, enable_fp_fusion=False)
    torch.musa.synchronize(device)
    start_event = torch.musa.Event(enable_timing=True)
    end_event = torch.musa.Event(enable_timing=True)
    start_event.record()
    for _ in range(1000):
        graph.replay()
    end_event.record()
    end_event.synchronize()
    result.update({
        "launch": "PASS",
        "max_relative_inf_error": relative_error,
        "graph_event_us_per_matrix": start_event.elapsed_time(end_event),
    })
    print("WAVE4_WARP_PROBE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
