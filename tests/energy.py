# SPDX-License-Identifier: LGPL-3.0-or-later
"""Load host replay dispatch and compare a real graph energy lower on varied inputs."""

from types import SimpleNamespace
import json
import statistics
from time import perf_counter
import torch
from deepmd.pt_expt.train.replay import prepare_replay, wrap_eval
from deepmd.pt_expt.accelerator import configure_model
from deepmd.pt_expt.fitting.invar_fitting import InvarFitting
from deepmd.pt_expt.model.ener_model import EnergyModel
from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C
from deepmd.pt_expt.utils.env import DEVICE
from deepmd.pt_expt.utils.graph_builder import build_neighbor_graph_for_method as build
from deepmd.utils.econf_embd import electronic_configuration_embedding

torch.manual_seed(73)
types = list(electronic_configuration_embedding)[:118]
d = DescrptDPA4C(
    rcut=3.0,
    ntypes=118,
    n_radial=4,
    seed=17,
    channels=16,
    lmax=2,
    precision="float32",
    type_map=types,
)
f = InvarFitting(
    "energy", 118, d.get_dim_out(), 1, mixed_types=True, precision="float32", seed=109
)
model = EnergyModel(d, f, type_map=types).to(DEVICE).eval()
owner = SimpleNamespace(_task_key="energy")
opts = {"graph_replay": "auto", "cache_budget_bytes": 192 << 20}
assert not prepare_replay(
    model, "test", {**opts, "compiler_provider": "musa_g6"}, True, DEVICE
)
try:
    prepare_replay(model, "test", {"graph_replay": "required"}, True, DEVICE)
except RuntimeError:
    pass
else:
    raise AssertionError("Training graph request must be refused")
assert prepare_replay(model, "energy", opts, True, DEVICE)
configure_model(model, opts, task="energy")


def lower(*args):
    with torch.enable_grad():
        out = model.forward_common_lower_graph(*args[:6], do_atomic_virial=True)
    return {k: v.detach() for k, v in out.items() if torch.is_tensor(v)}


candidate = wrap_eval(owner, model, lower, DEVICE)
data = []
for i in range(4):
    x = (torch.rand((1, 48, 3), dtype=torch.float32) * 7.0).to(DEVICE)
    a = (torch.arange(48, dtype=torch.long, device=DEVICE) % 3).reshape(1, -1)
    ng = build("dense", x, a, None, 3.0, None)
    data.append(
        (
            a.flatten(),
            ng.n_node,
            ng.n_node,
            ng.edge_index,
            ng.edge_vec,
            ng.edge_mask,
            *([None] * 8),
        )
    )
with torch.no_grad():
    errors = {}
    for row in data * 2:
        a, b = lower(*row), candidate(*row)
        assert a.keys() == b.keys()
        for k in a:
            errors[k] = max(errors.get(k, 0.0), (a[k] - b[k]).abs().max().item())
            torch.testing.assert_close(a[k], b[k], rtol=3e-4, atol=3e-5)
    assert len(errors) >= 4
    times = []
    for run in [lower, candidate, candidate, lower] * 2:
        torch.musa.synchronize()
        start = perf_counter()
        for row in data * 5:
            run(*row)
        torch.musa.synchronize()
        times.append((perf_counter() - start) * 50)
    ref = statistics.median(times[::4] + times[3::4])
    opt = statistics.median(times[1::4] + times[2::4])
    report = owner._eval_engine
    assert report.count["replays"] >= 88
    print(
        "RESULT",
        json.dumps(
            dict(
                native=ref,
                replay=opt,
                ratio=ref / opt,
                errors=errors,
                times=times,
                counts=report.count,
                cold=report.capture_seconds,
                edges=[int(row[5].sum()) for row in data],
            )
        ),
    )
    report.clear()
