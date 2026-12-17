# Cache validation geometry within a single FullValidator

The Python caller may opt in after constructing a trainer with full validation enabled. The default path has no cache. No JSON switch or external package is required.

```python
from deepmd.pt_expt.train.validation_frames import validation_frames

with validation_frames(trainer.full_validator, budget=128 << 20) as plan:
    trainer.run()
print(plan.count, plan.peak)
```

The scope belongs to one validator and one host thread. It keeps detached graph input tensors, keyed by coordinate, species and cell content, shapes, dtypes and cutoff. Every call reads the current weights and evaluates energy and derivatives again. Parameter or buffer replacement invalidates the plan. Geometry changes force a fresh lookup. Entries are evicted in least-recently-used order. The budget bounds retained tensor storage only. A zero budget rebuilds all graphs. Exit releases the plan, including on failure.

Use this only for uncompressed, eager DPA4C energy models using the dense graph builder, rectangular batches and fixed model topology. Training mode, extra frame or atom inputs, spin, excluded pairs, padded atom types and model forward hooks retain the normal prediction path. Keep the model, device and non-tensor configuration fixed throughout the scope. Distributed use is rejected. A separate optional provider may decline a call before executing it. An exception after submission propagates without retry. This branch does not ship or enable a graph replay implementation.

## Reproduce from an isolated checkout

Use a configured DeePMD-kit development environment. Set DPKIT to the absolute path of a clean checkout at 9314b9f85. From this review branch run

```sh
git -C "$DPKIT" apply --check --whitespace=error "$PWD/patches/validation.patch"
git -C "$DPKIT" apply "$PWD/patches/validation.patch"
cp -R overlay/deepmd/. "$DPKIT/deepmd/"
DEVICE=cpu DP_INTERFACE_PREC=high PYTHONPATH="$DPKIT" python3 -B -m unittest discover -s tests -v
```

Four CPU tests construct a DPA4C model and call the native validator prediction method. They check energy, force and virial before and after a live weight update, input and storage invalidation, forward-hook fallback, zero budget, eviction, provider refusal, failure propagation and cleanup.

## Geometry-only comparison

Each full validation covered 112 frames, 9,720 atoms and eleven automatic batches. Use five consecutive FP32 DPA4C Nano checkpoints, loading parameter values into the same model storage. Warm up the common native validator once. Alternate native and cached calls at each checkpoint, synchronize each timed call and reverse arm order in a second accelerator process. Include graph preparation or hashing, model and derivative evaluation, transfers, metric aggregation and validation logging. Exclude checkpoint writes, model loading and switching weights. The warm calculation excludes the first validation of each arm and process.

| Device | Median warm ms, native → cache | Warm atoms/s, native → cache | Pooled warm ratio | Five calls including first use |
|---|---:|---:|---:|---:|
| CPU, high precision interface, one run | 1,382.0 → 914.9 | 7,071 → 10,534 | 1.49× | 1.37× |
| S5000, two orders | 571.2 → 464.9 | 15,666 → 17,522 | 1.12× | 1.17× |

Each S5000 run built eleven graphs and reused them 44 times, with 20,817,252 bytes of retained tensor storage at peak. Individual warm ratios were 0.87× and 1.47×. The order dependence precludes a stable GPU speedup claim. No graph replay gain or training throughput is included.

CPU energy and force predictions matched exactly on this workload. S5000 maximum absolute differences were 3.34e-5 eV for energy and 1.72e-5 eV/Å for force. Maximum relative changes in label RMSE were 6.18e-7 for energy per atom and 2.38e-7 for force. These are fractions. The experiment used a 0.001 absolute per-output guard in the corresponding physical unit and a 1% relative label RMSE bound. The held-out set scored energy and force only. Virial agreement is checked separately in the CPU tests.
