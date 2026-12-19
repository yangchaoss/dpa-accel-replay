# T10 · Masked edge replay for evaluation

Target the pinned host 9314b9f85 with T01, the T02 runtime wheel, this host patch and overlay, and the deepmd-musa-replay wheel. The provider is lazy. The full training autograd path is unsupported. Required replay raises before training. Auto can select a compatible evaluation lower only with compiled evaluation enabled. An unverified FP64 runtime, custom compiler or kernel provider prevents automatic capture. An ordinary installation leaves the image adapter off.

Only axis E is padded. The tail uses legal index 0, nonzero vectors and a false mask. Static storage is private to a lower function, device, stream, and all argument shapes and dtypes. Frame counts are copied to fixed addresses, never padded. Extra arguments including CSR, spin and side topology are ineligible. Bound the pool using reservations, post-capture memory checks, and LRU eviction. Outputs are cloned before return. Preflight refusals and capture-build exceptions return `None` before original inputs or persistent state are touched, so the caller uses the original lower. This requires a pure lower whose warmup and capture operate only on private static inputs. A failure after graph replay has started propagates and is never retried.

## Same-card measurements

| FP32, one frame, 48 nodes | Native ms | Replay ms | Ratio |
|---|---:|---:|---:|
| DPA4C descriptor with varying edges | 5.992 | 1.132 | 5.29× |
| DPA4C energy lower with forces, total and atomic virials | 38.327 | 3.001 | 12.77× |

The energy comparison uses four prebuilt inputs (420, 398, 448, 470 valid edges), one capture taking 2.58 s, 88 replays including checks, two ABBA rounds, and the same image FP64 binary adapter on both arms. The largest compared absolute error is 1.20e-6. The descriptor test separately covers output lifetime, overflow, eviction, stream-ordered copy, zero edges, unsupported signatures and resource pressure. [Raw results](results/s5000.json).

This measures an eager evaluation lower vs replay, excluding neighbor construction and compilation. It does not measure a gradient update. Direct energy capture without a capture-safe FP64 operator failed on an ownership mask multiplication. The tested adapter is explicit and its digest is checked. Stock compiled training is unavailable on the tested torch 2.9 stack. Integration of the hook with a supported compiled training release remains open.

## Reproduction

Install both wheels into the same site, add the patched host to PYTHONPATH and set DP_DEVICE_PROVIDER=musa, DP_INTERFACE_PREC=low, TORCH_USE_MUSA_DOUBLE_CAST=0 and TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0. Run from the tests directory, each in a fresh process.

```sh
python3 replay.py
PYTHONPATH=/opt/dpa-training/bin:/opt/dpa-training/fp64_binary:$PYTHONPATH python3 fp64_image.py
```

## Final lifecycle and periodic regression

The final branch additionally checks static input bytes before work. An unexpectedly large captured graph aborts. A failed post-capture check cannot trigger a second lower. Pending tickets are reclaimed when the owner disappears. The S5000 lifecycle test observed one preflight fallback, zero post-capture retries and zero remaining reserved bytes.

The larger test includes native dense periodic neighbor construction at **every** call, 8 × 128 atoms, FP32 DPA4C, two elements, force plus total and atomic virial. It uses 16 synthetic geometries, four overlapping batches, two ABBA rounds, 16 calls per arm and synchronized median arm latency. Native 47.42 ms vs replay 13.11 ms gives **3.62×**. The graph captured once in 3.13 s and replayed 72 times including correctness checks. The measured saving offsets that capture cost after roughly 92 comparable calls. The same final build gave 5.55× for the descriptor and 13.09× for the 48-node prebuilt energy lower. See [final timings and all errors](results/final.json).

`hybridmuon.py` supplies a separate training-side primitive: direct `ParamView`
references preserve each parameter, gradient and state tensor in place; the
seven-parameter Adam callback and ten-matrix Muon callback can be dispatched on
separate MUSA streams with Event ordering. It validates cross-branch storage
disjointness and performs no clone or concatenation. The caller supplies the
actual optimizer update functions, so optimizer math and state semantics remain
unchanged. `tests/test_primitives.py` covers direct aliasing, edge-only graph
keys, pre-replay fallback and no retry after replay starts.

`hybridmuon_fused.py` adds actual Triton device kernels for the DPA4C matrix
group: six 70x96 Gram/Polar-Express updates (five steps with the native restart)
and four 96x96 BF16 Newton-Schulz updates (eight fast plus two polish steps).
Each matrix is read from its original update and parameter storage. One Triton
program computes its orthogonalized update, scaling, damping and in-place
parameter update; the ten-matrix wrapper groups the six rectangular and four
square programs into two device launches. It performs no payload clone or pack.
The Nesterov updates and any Magma damping are inputs to this primitive; their
producer and the seven Adam updates remain caller-owned.

CPU numerical tests compare the independent reference formulas against the
native recurrence for all ten shapes. On a S5000 image with `torch_musa` and its
matching Triton backend, run `python3 tests/compile_hybridmuon_musa.py` to JIT
both device kernels, then `python3 tests/hybridmuon_fused_bench.py` to record
MUSAGraph latency and GPU-vs-CPU reference error. The eager PyTorch reference
arm is a local composite baseline, not a measurement of the integrated
optimizer callback. That target-device JIT and timing step is still required
before treating these new kernels as a validated performance path. It records
both one update and four repeated updates, and includes the prior 18.2 ms
Python dual-stream and 899.77 us native four-step graph values with a scope
note; the reference-versus-fused ratio uses matching in-process work.

Run the CPU-only matrix tests with `python3 -m pytest -q tests/test_hybridmuon_fused.py`.

Run tests/lifecycle.py with the runtime and replay wheels. The tests/periodic.py comparison needs the image's geometry helpers and FP64 operator on PYTHONPATH. It measures evaluations on device-resident inputs. Host conversion, stochastic training, the input pipeline and optimizer updates fall outside this measurement.

For the native MTRTC FP32 NS5 kernel, its direct R2 import API, tensor contract,
private build procedure and H S5000 acceptance values, see
[`R2_INTEGRATION.md`](R2_INTEGRATION.md).
