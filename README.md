# T10 · Masked edge replay for evaluation

Target the pinned host 9314b9f85 with T01, the T02 runtime wheel, this host patch and overlay, and the deepmd-musa-replay wheel. The provider is lazy. The full training autograd path is unsupported. Required replay raises before training. Auto can select a compatible evaluation lower only with compiled evaluation enabled. An unverified FP64 runtime, custom compiler or kernel provider prevents automatic capture. An ordinary installation leaves the image adapter off.

Only axis E is padded. The tail uses legal index 0, nonzero vectors and a false mask. Static storage is private to a lower function, device, stream, and all argument shapes and dtypes. Frame counts are copied to fixed addresses, never padded. Extra arguments including CSR, spin and side topology are ineligible. Bound the pool using reservations, post-capture memory checks, and LRU eviction. Outputs are cloned before return. Preflight refusals use the original lower. A failure after submitting device work stops the caller to avoid a second invocation.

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
