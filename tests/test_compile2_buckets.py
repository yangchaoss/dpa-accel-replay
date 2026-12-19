# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU coverage for the compile2 symbolic-bucket reuse guard.

These mirror the S5000 ``tests/h_compile2_bench.py`` workload so the reuse and
non-reuse boundaries are exercised without a MUSA device.
"""

import torch

from deepmd_musa_replay.compile2_guard import (
    Compile2Cache,
    DynamicDim,
    ProductEquals,
    StrideEqualsExtent,
    SymbolicContract,
)

WORKLOAD_CONTRACT = SymbolicContract(
    dimensions=(
        DynamicDim(0, 0, "nframe", 1, 32),
        DynamicDim(0, 1, "nodes_per_frame", 1, 256),
        DynamicDim(1, 0, "payload_extent", 1, 64),
    ),
    products=(ProductEquals(((0, 0), (0, 1)), 1080),),
    strides=(StrideEqualsExtent(0, 0, 0, 1),),
)

FRAME_CONTRACT = SymbolicContract(
    dimensions=(DynamicDim(0, 0, "nframe", 1, 32), DynamicDim(0, 1, "nodes_per_frame", 1, 256)),
    products=(ProductEquals(((0, 0), (0, 1)), 1080),),
    strides=(StrideEqualsExtent(0, 0, 0, 1),),
)


def _inputs(step):
    shape = (10, 108) if step % 2 == 0 else (15, 72)
    x = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    payload = torch.arange(step + 1, dtype=torch.float32)
    return x, payload


def _lower(x, payload):
    return x.square().sum() + payload.square().sum()


def test_guarded_bucket_reuses_across_compatible_symbolic_extents():
    builds = []

    def compile_fn(fn, example_args, contract):
        builds.append(tuple(tuple(value.shape) for value in example_args))
        return fn

    cache = Compile2Cache(max_entries=8)
    for step in range(40):
        x, payload = _inputs(step)
        got = cache.call(_lower, x, payload, contract=WORKLOAD_CONTRACT, compile_fn=compile_fn)
        torch.testing.assert_close(got, _lower(x, payload))
    stats = cache.stats()
    assert stats["misses"] == 1
    assert stats["hits"] == 39
    assert stats["entries"] == 1
    assert len(builds) == 1


def test_exact_key_control_misses_on_the_same_40_call_workload():
    cache = Compile2Cache(max_entries=64)
    for step in range(40):
        x, payload = _inputs(step)
        cache.call(_lower, x, payload)
    stats = cache.stats()
    assert stats["misses"] == 40
    assert stats.get("hits", 0) == 0
    assert stats["entries"] == 40


def test_guarded_cache_never_reuses_across_incompatible_buckets():
    cache = Compile2Cache()
    fn = lambda x, payload: x.sum() + payload.sum()

    # A shape that breaks the declared product relation falls back before dispatch.
    cache.call(fn, torch.ones(10, 100), torch.ones(1), contract=FRAME_CONTRACT)
    assert cache.stats()["preguard_fallbacks"] == 1
    assert cache.stats()["entries"] == 0

    # A dynamic dimension outside its declared range also falls back eagerly.
    cache.call(fn, torch.ones(40, 27), torch.ones(1), contract=FRAME_CONTRACT)
    assert cache.stats()["preguard_fallbacks"] == 2
    assert cache.stats()["entries"] == 0

    # Two compatible symbolic buckets share one entry; a changed, non-symbolic
    # payload tensor must not silently reuse it.
    cache.call(fn, torch.ones(10, 108), torch.ones(3), contract=FRAME_CONTRACT)
    cache.call(fn, torch.ones(15, 72), torch.ones(3), contract=FRAME_CONTRACT)
    cache.call(fn, torch.ones(10, 108), torch.ones(4), contract=FRAME_CONTRACT)
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 2
    assert stats["entries"] == 2
