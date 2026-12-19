# deepmd-musa-replay

Bounded `MUSAGraph` replay for evaluation-only DeePMD-kit `pt_expt` lowers, plus
the all-shape native C++ HybridMuon (NS5) optimizer kernels for the MUSA
MTT S5000. The package ships three cooperating pieces:

* a guarded **compile2 symbolic-bucket cache** (`Compile2Cache`);
* an **`eval_graph_replay` service provider** that captures and replays one pure
  evaluation lower per exact input signature;
* **native FP32 HybridMuon** Muon/Adam kernels (`NativeHybridMuonNS5`) and their
  single-launch Triton counterparts.

It targets the pinned host `9314b9f85` with the `deepmd-musa-ext` runtime wheel,
this host patch and overlay, and the `deepmd-musa-replay` wheel.

## 1. Environment

| Component | Pin |
|---|---|
| Accelerator | MUSA MTT S5000 |
| Runtime | `torch_musa` device provider (`DP_DEVICE_PROVIDER=musa`) |
| PyTorch | 2.9.0 (`torch.__version__` without local suffix) |
| Precision | `DP_INTERFACE_PREC=low` |
| Host model | DeePMD-kit `pt_expt` at `9314b9f85` |
| Python | `>=3.10` |
| Runtime dependency | `deepmd-musa-ext>=0.1,<0.2` |

The FP64 image adapter is off by default. It is installed only through
`deepmd_musa_replay.compat.enable_image_fp64()` on an explicit request in an
isolated worker, and it verifies both the `torch` version and the adapter file
digest before installation. The provider is lazy: importing
`deepmd_musa_replay.bootstrap` never imports `torch` or the MUSA runtime.

## 2. `compile2` symbolic-bucket cache

`deepmd_musa_replay.compile2_guard.Compile2Cache` reuses one compiled callable
across calls whose declared **symbolic** dimensions change but whose full shape
metadata is otherwise identical. A `SymbolicContract` declares which
`(argument, axis)` pairs are symbolic and constrains them with per-dimension
ranges, product relations and stride relations. A guarded reuse is allowed only
when all ranges, product relations, stride relations and complete tensor
metadata (device, dtype, layout, storage offset, contiguity, conj/neg flags and
the input alias pattern) pass **before** dispatch. The compiled callable is a
pure function of the current buffers, so changing tensor *values* is expected;
changing any non-symbolic shape or metadata produces a distinct key.

Reuse boundaries (all verified by `tests/h_compile2_bench.py` on S5000 and by
the CPU tests in `tests/test_compile2_guard.py` and
`tests/test_compile2_buckets.py`):

* **Exact-key control misses 40/40.** Keying on concrete metadata only, the same
  40-call workload misses on every call (`misses: 40`, `hits: 0`).
* **Guarded cache: 39 hits / 1 miss** on the 40-call workload that alternates a
  `10x108` and a `15x72` tensor (both product `1080`) while the symbolic payload
  extent grows each call.
* **Guarded steady median 237.65 us** per call once the single entry is warm.
* **Never reuses across incompatible symbolic buckets.** A shape that breaks the
  declared product relation or leaves a dynamic dimension's declared range falls
  back to the eager function *before* any compiled call, so no wrong entry is
  ever shared.

The compiler callback must itself lower the declared dimensions symbolically;
this guard is a caller-side preguard and does not infer guards from generated
source or certify a vendor AOT wrapper. Exceptions raised by a started compiled
call propagate and are never retried, since the call may already have written
state.

## 3. `deepmd.pt_expt.eval_graph_replay` SPI

The package registers an entry point

```toml
[project.entry-points."deepmd.pt_expt.eval_graph_replay"]
musa = "deepmd_musa_replay.bootstrap:musa_factory"
```

so the host discovers `MusaEvalGraphReplayProvider` without importing `torch`.
The provider preflights each call and refuses ineligible ones with a reason code
(`device_type:*`, `input_count`, `non_tensor_input`, `input_requires_grad`,
`input_device:*`, `no_tensor_input`, `input_capacity`) without touching device
state. One pure evaluation lower is captured per exact input signature
(shape, dtype, stream) and replayed from private static input buffers, bounded by
an LRU slot limit.

Fail-closed replay contract:

* **Preflight refusals and capture-build exceptions return `None`** before the
  caller's inputs or persistent state are touched, so the caller falls back to
  the original lower.
* **Replay failures propagate and are never retried**; a started replay may
  already have written state, and a second lower is never run.
* **Only axis E is padded.** The tail uses legal index `0`, nonzero vectors and
  a false mask; frame counts are copied to fixed addresses and never padded.
  Static storage is private to a lower function, device, stream and all argument
  shapes and dtypes. Outputs are cloned before return.

`ShapeBucketGraphEngine.run(fn, *args)` accepts 14 lower arguments — six
tensors (`idx:[2,E]`, `vec:[E,3]`, `mask:[E]`, and the leading arrays) followed
by eight `None` values — and returns a tensor dictionary on replay or `None`
when validation, capacity, workspace reservation or capture refuses the lower.

### Same-card measurements

| FP32, one frame, 48 nodes | Native ms | Replay ms | Ratio |
|---|---:|---:|---:|
| DPA4C descriptor with varying edges | 5.992 | 1.132 | 5.29× |
| DPA4C energy lower with forces, total and atomic virials | 38.327 | 3.001 | 12.77× |

The energy comparison uses four prebuilt inputs (420, 398, 448, 470 valid
edges), one capture taking 2.58 s, 88 replays including checks, two ABBA rounds,
and the same image FP64 binary adapter on both arms. The largest compared
absolute error is 1.20e-6. The descriptor test separately covers output
lifetime, overflow, eviction, stream-ordered copy, zero edges, unsupported
signatures and resource pressure. [Raw results](results/s5000.json).

This measures an eager evaluation lower vs replay, excluding neighbor
construction and compilation. It does not measure a gradient update. Direct
energy capture without a capture-safe FP64 operator failed on an ownership mask
multiplication. The tested adapter is explicit and its digest is checked. Stock
compiled training is unavailable on the tested torch 2.9 stack. Integration of
the hook with a supported compiled training release remains open.

### Reproduction

Install both wheels into the same site, add the patched host to `PYTHONPATH` and
set `DP_DEVICE_PROVIDER=musa`, `DP_INTERFACE_PREC=low`,
`TORCH_USE_MUSA_DOUBLE_CAST=0` and `TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0`. Run from
the tests directory, each in a fresh process.

```sh
python3 replay.py
PYTHONPATH=/opt/dpa-training/bin:/opt/dpa-training/fp64_binary:$PYTHONPATH python3 fp64_image.py
```

### Final lifecycle and periodic regression

The final branch additionally checks static input bytes before work. An
unexpectedly large captured graph aborts. A failed post-capture check cannot
trigger a second lower. Pending tickets are reclaimed when the owner disappears.
The S5000 lifecycle test observed one preflight fallback, zero post-capture
retries and zero remaining reserved bytes.

The larger test includes native dense periodic neighbor construction at
**every** call, 8 × 128 atoms, FP32 DPA4C, two elements, force plus total and
atomic virial. It uses 16 synthetic geometries, four overlapping batches, two
ABBA rounds, 16 calls per arm and synchronized median arm latency. Native
47.42 ms vs replay 13.11 ms gives **3.62×**. The graph captured once in 3.13 s
and replayed 72 times including correctness checks. The measured saving offsets
that capture cost after roughly 92 comparable calls. The same final build gave
5.55× for the descriptor and 13.09× for the 48-node prebuilt energy lower. See
[final timings and all errors](results/final.json).

## 4. `MUSAGraph` + all-shape native C++ HybridMuon NS5

`NativeHybridMuonNS5` drives the real 17-tensor DPA4C-Nano optimizer group — ten
Muon matrices (`(16,48)`, `(24,8)`, `(16,96)`, `(48,16)`, `(4,4)`, `(4,4)`,
`(4,2)`, one `70x96`, and two `96x96`) plus seven Adam parameter tensors — with a
five-step FP32 Gram / Newton-Schulz recurrence folded into one 256-thread block
per matrix and one launch per group. Both `r3_hybridmuon_step` and
`r3_hybridmuon_adam` pass their pointer/parameter arrays by value as struct
arguments and keep generic tiles in `93,192 B` of shared memory, within the S5000
limit.

```python
from deepmd_musa_replay.hybridmuon_native import NativeHybridMuonNS5

with NativeHybridMuonNS5(build_dir) as muon:
    muon.apply_(updates, parameters, learning_rate=lr)
```

`updates` and `parameters` are sequences of direct MUSA FP32 tensors, contiguous,
16-byte aligned and pairwise storage-disjoint. The call returns `None`, updates
`parameters` in place on the current MUSA stream, and performs no clone or pack.
The caller computes Nesterov updates and supplies any optimizer state or damping.
Use one bridge instance per process.

`deepmd_musa_replay.hybridmuon_fused` provides the same DPA4C group as Triton
kernels: six `70x96` Gram/Polar-Express updates (five steps with the native
restart) and four `96x96` BF16 Newton-Schulz updates (eight fast plus two polish
steps), grouped into two device launches by `fused_hybridmuon_step_`. Each matrix
is read from its original update and parameter storage; there is no payload clone
or pack.

Measured S5000 acceptance (`results/hybridmuon_ns5_s5000.json`,
`results/hybridmuon_ns5_cpu_reference.json`):

* **1.364677 ms/update** and **4.981923 ms/four updates** on the full-group
  `MUSAGraph` (Wave 9 joint recompile).
* Max relative infinity error **4.288844e-6 vs CPU FP32** and **2.448106e-6 vs
  CPU FP64**, against a **<1e-5** gate.
* The legacy Wave-8 anchor measured **1.393 ms/update** (and 4.972 ms/four
  updates).

Timings are image- and graph-specific. `tests/hybridmuon_ns5_bench.py` records
the full-group arm (ten real Muon matrices with momentum + Magma, plus seven Adam
parameters) in one `MUSAGraph`, and `tests/hybridmuon_fused_bench.py` records the
Triton arm.

## 5. Install, CLI and build

### Python package

```sh
python -m build            # produces the deepmd-musa-replay wheel
pip install dist/*.whl
```

### Native kernels (private image build)

Set `CXX`, `MUSA_DEVICE_TOOLKIT`, `MUSA_RUNTIME_DIR`, `MUSA_RTC_INCLUDE`,
`MUSA_DRIVER_INCLUDE`, `MUSA_DRIVER_LIBRARY_DIR` and `R3_BUILD_DIR`, then:

```sh
sh native/build_probe.sh
```

`native/build_probe.sh` stages a private MUSA toolkit, builds the MTRTC compiler
helper and `libmusa_driver_bridge.so`, compiles the vector probe and the generic
FP32 Gram/NS5 kernels to MUBINs, and writes only under `R3_BUILD_DIR`. It does
not install software or modify the image. See [`native/README.md`](native/README.md)
and [`R2_INTEGRATION.md`](R2_INTEGRATION.md) for the compiler, SDK and driver
variables.

### CLI / bench entry points

```sh
LD_LIBRARY_PATH="$R3_BUILD_DIR/musa/lib:$MUSA_RUNTIME_DIR:$MUSA_DRIVER_LIBRARY_DIR" \
  python3 tests/hybridmuon_ns5_bench.py --build-dir "$R3_BUILD_DIR"
python3 tests/mtrtc_chain_probe.py --build-dir "$R3_BUILD_DIR"
python3 tests/compile_hybridmuon_musa.py      # JIT the Triton kernels
python3 tests/hybridmuon_fused_bench.py        # measure the Triton arm
```

### PYTHONPATH co-import contract

`deepmd_musa_replay/__init__.py` calls `pkgutil.extend_path`, so independent
source trees that share the `deepmd_musa_replay` package name can be placed on
`PYTHONPATH` together (`compile2_guard.py` from this tree, native HybridMuon from
the same tree). For a production install, combine the Python sources and build a
single `deepmd-musa-replay` distribution; never install two wheels with the same
distribution name separately. Bring in the runtime dependency source root so
`deepmd_musa_replay/engine.py` can import `deepmd_musa_ext.runtime.workspace`.

## 6. Applicable boundary and fail-closed behavior

* **Only DPA4C-Nano matrix shapes are folded.** The native kernel accepts any
  `(rows, cols)` with `min(rows, cols) <= 96` and `max(rows, cols) <= 128`; the
  fused Triton path is specialized for `70x96` and `96x96`.
* **Out-of-range shapes fall back to the untouched eager path.** A matrix outside
  those bounds, a non-FP32 update, a misaligned or aliasing tensor, or a bad
  argument count raises or returns to the caller's eager implementation rather
  than computing a partial result.
* **No silent wrong results.** Every guard (symbolic contract, storage
  disjointness, alignment, dtype, device, finite scalars) is checked before a
  compiled or native call is dispatched, and a started replay/native call
  failure propagates without a retry or a second lower.

## 7. Tests

CPU-runnable `pytest` files cover the compile2 guard, the symbolic-bucket
boundaries, the `eval_graph_replay` provider contract, and the direct-view /
HybridMuon equivalence math:

```sh
PYTHONPATH="$PWD:<deepmd-musa-ext source root>" python3 -m pytest -q tests
```

`deepmd_musa_replay/engine.py` imports `deepmd_musa_ext.runtime.workspace`, so the
`deepmd-musa-ext` source root must be on `PYTHONPATH`. The `tests/*.py` scripts
that are not `pytest` files (`energy.py`, `periodic.py`, `replay.py`,
`h_*_bench.py`, `*_probe.py`, …) are hardware probes and are run manually on the
target image. The CPU reference oracle is `tests/cpu_reference_accuracy.py`; the
lifecycle and periodic comparisons need the runtime and replay wheels (and, for
the periodic arm, the image geometry helpers and FP64 operator) on `PYTHONPATH`.

For the native MTRTC FP32 NS5 kernel's direct R2 import API, tensor contract,
private build procedure and H S5000 acceptance values, see
[`R2_INTEGRATION.md`](R2_INTEGRATION.md). The PR-3.2 compile2 cache notes are in
[`README-PR3-2.md`](README-PR3-2.md).
