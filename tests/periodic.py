# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluation with a fresh dense periodic graph built inside every timed step."""

import json
import statistics
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import torch
from deepmd_musa_replay.compat import enable_image_fp64
from deepmd.pt_expt.utils.env import DEVICE
from deepmd.pt_expt.accelerator import configure_model
from deepmd.pt_expt.train.replay import prepare_replay, wrap_eval
from deepmd.pt_expt.utils.graph_builder import build_neighbor_graph_for_method
from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C
from deepmd.pt_expt.fitting.invar_fitting import InvarFitting
from deepmd.pt_expt.model.ener_model import EnergyModel
import musa_compat

for k in (
    "install_geometry_matmul",
    "install_geometry_remainder",
    "install_fp64_argsort",
    "install_fp64_where",
    "install_fp64_sqrt",
):
    getattr(musa_compat, k)()
enable_image_fp64()
rng = np.random.default_rng(805)
grid = np.indices((4, 4, 8)).reshape(3, -1).T * 1.9 + 1
coords = torch.tensor(
    grid[None] + rng.normal(scale=0.09, size=(16, 128, 3)),
    dtype=torch.float32,
    device=DEVICE,
)
box = torch.tensor(
    np.tile(np.diag([10.0, 10.0, 18.0]), (8, 1, 1)), dtype=torch.float32, device=DEVICE
)
atype = torch.arange(1024, dtype=torch.long, device=DEVICE).reshape(8, 128) % 2
types = ["H", "O"]
desc = DescrptDPA4C(
    rcut=3.0,
    ntypes=2,
    n_radial=4,
    seed=17,
    channels=16,
    lmax=2,
    precision="float32",
    type_map=types,
)
fit = InvarFitting(
    "energy",
    2,
    desc.get_dim_out(),
    1,
    mixed_types=True,
    neuron=[16, 16],
    precision="float32",
    seed=19,
)
model = EnergyModel(desc, fit, type_map=types).to(DEVICE).eval()
opts = {"graph_replay": "auto", "cache_budget_bytes": 512 << 20}
assert prepare_replay(model, "periodic", opts, True, DEVICE)
configure_model(model, opts, task="periodic")
owner = SimpleNamespace(_task_key="periodic")


def lower(*args):
    with torch.enable_grad():
        out = model.forward_common_lower_graph(*args[:6], do_atomic_virial=True)
    return {k: v.detach() for k, v in out.items() if torch.is_tensor(v)}


candidate = wrap_eval(owner, model, lower, DEVICE)


def evaluate(run, start):
    graph = build_neighbor_graph_for_method(
        "dense", coords[start : start + 8], atype, box, 3.0, None
    )
    return run(
        atype.flatten(),
        graph.n_node,
        graph.n_node,
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
        *([None] * 8),
    ), graph.edge_mask


with torch.no_grad():
    errors = {}
    counts = []
    for i in [0, 2, 5, 8] * 2:
        a, m = evaluate(lower, i)
        b, n = evaluate(candidate, i)
        counts.append([m.numel(), int(m.sum())])
        assert torch.equal(m, n) and a.keys() == b.keys()
        for k in a:
            errors[k] = max(errors.get(k, 0.0), (a[k] - b[k]).abs().max().item())
            torch.testing.assert_close(a[k], b[k], rtol=3e-4, atol=3e-5)
    times = []
    for run in [lower, candidate, candidate, lower] * 2:
        torch.musa.synchronize()
        start = perf_counter()
        for i in [0, 2, 5, 8] * 4:
            evaluate(run, i)
        torch.musa.synchronize()
        times.append(1000 * (perf_counter() - start) / 16)
    a = statistics.median(times[::4] + times[3::4])
    b = statistics.median(times[1::4] + times[2::4])
    engine = owner._eval_engine
    print(
        "PERIODIC",
        json.dumps(
            dict(
                native=a,
                replay=b,
                ratio=a / b,
                cold=engine.capture_seconds,
                counts=engine.count,
                edges=counts,
                ms=times,
                errors=errors,
            )
        ),
    )
    assert engine.count["replays"] >= 72
    engine.clear()
