# Scoped execution provider for an eager DPA4C checkpoint

Use a clean DeePMD-kit checkout at 9314b9f85 with its usual dependencies. Run the following from this branch.

```sh
git -C "$DPKIT" apply --check "$PWD/patches/checkpoint-provider.patch"
git -C "$DPKIT" apply "$PWD/patches/checkpoint-provider.patch"
cp -R overlay/deepmd/. "$DPKIT/deepmd/"
PYTHONPATH=overlay python -B -m pytest -q tests/test_checkpoint_context.py
```

In a separate process with PYTHONPATH pointing to the patched checkout, use a dedicated instance of an eager energy checkpoint. Supply a nonempty list of single-frame NumPy tuples of coordinates, model-indexed atom types and a periodic box. The example observer executes the native callable and requests a fallback in a separate arm.

```python
from deepmd.infer import DeepPot
from deepmd.pt_expt.infer.checkpoint_context import checkpoint_context
from check_checkpoint import Observer, evaluate, guards

dp = DeepPot(checkpoint, neighbor_graph_method="dense", auto_batch_size=False)
model = dp.deep_eval._dpmodel.eval().requires_grad_(False)
print(guards(dp, model, rows))
observer = Observer()
with checkpoint_context(dp, observer) as counts:
    result = [evaluate(dp, row, atomic=True) for row in rows]
print(counts)
```

Include the tests directory on the Python path for this example. Use Python 3.10 or later. The guard checks reload the same state and verify native fallback. It uses a per-component comparison limit of 0.001 in the original units as an implementation check. For high-precision CPU, the same-checkpoint controls agreed exactly.

## Contract

The scope only wraps the lower callable for an eligible eager graph checkpoint. DeepPot owns input normalization, neighbor construction, shapes and public result selection. The provider implements run(fn, *inputs) for ten packed inputs and clear(). It may decline by returning None before doing work. It must return detached tensor results with independent storage and report failures after submission. Exceptions propagate. The original callable is retained. No registration is required for ordinary inference.

Bind after all model configuration and weight loading. Use one model per worker, avoid concurrent mutation and do not write to .data. The context rejects PT2, extra topology, incompatible descriptors and nested scopes. Changes to tensor versions or storage, extra conditions, input gradients and multi-frame calls bypass the provider. Exit releases provider state. An observer validates control flow, not graph replay performance.
