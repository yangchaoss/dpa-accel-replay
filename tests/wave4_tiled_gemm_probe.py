#!/usr/bin/env python3
"""Check small-tile FP32 MUSA GEMM resource use and graph replay latency."""

import json
import os
import time

import torch
import torch_musa  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def gemm_tile_fp32(
    a_ptr,
    b_ptr,
    c_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_block in range(tl.cdiv(K, BLOCK_K)):
        ks = k_block * BLOCK_K + k_offsets
        a = tl.load(a_ptr + rows[:, None] * K + ks[None, :],
                    (rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(b_ptr + ks[:, None] * N + cols[None, :],
                    (ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


def main():
    device = torch.device("musa:0")
    torch.manual_seed(20261218)
    m = n = k = 96
    a_cpu = torch.randn((m, k), dtype=torch.float32)
    b_cpu = torch.randn((k, n), dtype=torch.float32)
    a = a_cpu.to(device)
    b = b_cpu.to(device)
    c = torch.empty((m, n), dtype=torch.float32, device=device)
    tile = int(os.environ.get("WAVE4_TILE", "64"))
    grid = (triton.cdiv(m, tile), triton.cdiv(n, tile))
    compiled = gemm_tile_fp32.warmup(
        a, b, c, m, n, k, tile, tile, 32,
        grid=grid, num_warps=4, num_stages=1,
    )
    gemm_tile_fp32[grid](a, b, c, m, n, k, tile, tile, 32,
                         num_warps=4, num_stages=1)
    torch.musa.synchronize(device)
    reference = a_cpu.double() @ b_cpu.double()
    rel = float((c.cpu().double() - reference).abs().max() /
                reference.abs().max().clamp_min(1.0e-30))
    assert rel < 1.0e-5, rel

    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        gemm_tile_fp32[grid](a, b, c, m, n, k, tile, tile, 32,
                             num_warps=4, num_stages=1)
    torch.musa.synchronize(device)
    repeats = 1000
    start = time.perf_counter()
    for _ in range(repeats):
        graph.replay()
    torch.musa.synchronize(device)
    latency_us = (time.perf_counter() - start) * 1.0e6 / repeats
    start_event = torch.musa.Event(enable_timing=True)
    end_event = torch.musa.Event(enable_timing=True)
    start_event.record()
    for _ in range(repeats):
        graph.replay()
    end_event.record()
    end_event.synchronize()
    event_us = start_event.elapsed_time(end_event) * 1000.0 / repeats

    torch_graph = torch.musa.MUSAGraph()
    with torch.no_grad(), torch.musa.graph(torch_graph):
        torch_result = torch.mm(a, b)
    torch.musa.synchronize(device)
    start_event.record()
    for _ in range(repeats):
        torch_graph.replay()
    end_event.record()
    end_event.synchronize()
    torch_event_us = start_event.elapsed_time(end_event) * 1000.0 / repeats
    torch_rel = float((torch_result.cpu().double() - reference).abs().max() /
                      reference.abs().max().clamp_min(1.0e-30))
    metadata = getattr(compiled, "metadata", None)
    result = {
        "gpu": torch.musa.get_device_name(device),
        "shape": [m, n, k],
        "tile": [tile, tile, 32],
        "input_precision": "ieee_fp32",
        "shared_bytes": getattr(metadata, "shared", None),
        "registers": getattr(metadata, "n_regs", None),
        "max_relative_inf_error": rel,
        "graph_replay_us_per_gemm": latency_us,
        "graph_event_us_per_gemm": event_us,
        "torch_mm_graph_event_us": torch_event_us,
        "torch_mm_max_relative_inf_error": torch_rel,
    }
    print("WAVE4_TILED_GEMM " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
