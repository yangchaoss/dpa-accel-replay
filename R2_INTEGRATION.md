# Route 2 integration: native HybridMuon and safe `where`

This source-only PR has no DeePMD model dependency at runtime. For combined
source-tree use with PR-3.2, put the PR-3.2 and PR-3.3 checkouts on
`PYTHONPATH` (either order); both extend `deepmd_musa_replay.__path__`, so the
modules remain importable from both independent branches. PR-3.4's `musa_ops`
package has its own import name. Production wheel builds should combine the
Python package sources and build one `deepmd-musa-replay` wheel. The native
kernel and driver bridge are built privately on the target image; no binary is
committed.

## Build on the S5000 image

Set `CXX`, `MUSA_DEVICE_TOOLKIT`, `MUSA_RUNTIME_DIR`, `MUSA_RTC_INCLUDE`,
`MUSA_DRIVER_INCLUDE`, `MUSA_DRIVER_LIBRARY_DIR`, and `R3_BUILD_DIR` to the
target image's compiler, SDK, runtime and private build paths. Set `PR3_1_SRC`
through `PR3_4_SRC` to the four source checkout roots, then run:

```sh
export PYTHONPATH="$PR3_1_SRC:$PR3_2_SRC:$PR3_3_SRC:$PR3_4_SRC${PYTHONPATH:+:$PYTHONPATH}"
LD_LIBRARY_PATH="$MUSA_RUNTIME_DIR:$MUSA_DRIVER_LIBRARY_DIR:${LD_LIBRARY_PATH:-}" \
  sh native/build_probe.sh
LD_LIBRARY_PATH="$R3_BUILD_DIR/musa/lib:$MUSA_RUNTIME_DIR:$MUSA_DRIVER_LIBRARY_DIR:${LD_LIBRARY_PATH:-}" \
  python3 tests/hybridmuon_ns5_bench.py --build-dir "$R3_BUILD_DIR"
```

The build writes only under `R3_BUILD_DIR`. `native/build_probe.sh` stages the
MTRTC wrapper header, `llc`, `lld`, and `libdevice.bc` into its private toolkit.

## Python API

```python
from deepmd_musa_replay.hybridmuon_native import NativeHybridMuonNS5
from deepmd_musa_replay.where_compat import musa_where_safe

with NativeHybridMuonNS5(build_dir) as muon:
    muon.apply_(updates, parameters, learning_rate=lr)
```

`updates` and `parameters` are sequences of ten direct MUSA FP32 tensors, six
`[70, 96]` then four `[96, 96]`, contiguous, 16-byte aligned, and pairwise
storage-disjoint. The call returns `None`, updates `parameters` in place on the
current MUSA stream, and performs no tensor clone or pack. The caller computes
Nesterov updates and supplies any optimizer state or damping. Use one bridge
instance per process.

`musa_where_safe(condition, left, right) -> Tensor` takes a bool condition and
broadcastable MUSA value tensors on one device; it returns the promoted dtype
and preserves autograd reductions over broadcast axes. This bypasses the
MUDNN `TernaryCall` route for FP64/broadcast inputs.

For the evaluation graph path, `deepmd_musa_replay.engine.ShapeBucketGraphEngine`
accepts a device, workspace options, edge-capacity buckets and LRU limits.
It uses PR-3.1's `deepmd_musa_ext.runtime.workspace`; keep PR-3.1 on the path or
install its runtime package.
`run(fn, *args)` accepts 14 lower arguments: six tensors, including
`idx: [2, E]`, `vec: [E, 3]`, and `mask: [E]`, then eight `None` values. It
returns a tensor dictionary on replay, or `None` before caller inputs are
touched when validation, capacity, workspace reservation or capture refuses
the lower. It is limited to pure, no-grad evaluation lowers; a submitted replay
failure propagates without a second execution.

## Acceptance contract

The independent CPU FP32/FP64 reference gate is maximum relative infinity error
`<1e-5`. Wave 8 measured `1.393 ms` for one 10-matrix update and `4.972 ms` for
four graph-replayed updates; the Wave 9 joint recompile measured `1.365 ms` and
`4.982 ms` (100 and 50 replays respectively). Timings are image- and graph-
specific. `tests/musa_where_ternary_probe.py` checks the failing raw MUDNN case
and safe forward/backward behavior.
