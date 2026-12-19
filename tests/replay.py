# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run the real DPA4C descriptor on alternating edge counts and one fixed frame."""

import json
import statistics
import time
import torch
from deepmd.pt_expt.accelerator import resolve_provider
from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C
from deepmd.pt_expt.utils.env import DEVICE
from deepmd.dpmodel.utils.neighbor_graph import NeighborGraph
from deepmd.utils.econf_embd import electronic_configuration_embedding

torch.manual_seed(91)
cls = resolve_provider("replay", "musa")
engine = cls(DEVICE, dict(cache_budget_bytes=96 << 20), buckets=(256, 1024), slots=1)
model = (
    DescrptDPA4C(
        rcut=3.0,
        ntypes=118,
        n_radial=4,
        seed=17,
        channels=16,
        lmax=2,
        precision="float32",
        type_map=list(electronic_configuration_embedding)[:118],
    )
    .to(DEVICE)
    .eval()
)


def lower(a, n, local, edge, vec, mask, *unused):
    g = NeighborGraph(n_node=n, edge_index=edge, edge_vec=vec, edge_mask=mask)
    return {"descriptor": model.call_graph(g, a)[0]}


def sample(e, nodes=48):
    a = torch.arange(nodes, dtype=torch.long, device=DEVICE) % 3
    n = torch.tensor([nodes], dtype=torch.long, device=DEVICE)
    i = torch.arange(e, dtype=torch.long, device=DEVICE)
    edge = torch.stack((i % nodes, (i + 1 + i // nodes) % nodes))
    vec = torch.rand((e, 3), dtype=torch.float32).to(DEVICE) + 0.1
    return a, n, n, edge, vec, i % 7 != 4, *([None] * 8)


data = [sample(e) for e in (180, 220, 133, 256)]
assert engine.run(lower, *data[0]) is None
with torch.no_grad():

    def invoke(s):
        out = engine.run(lower, *s)
        assert out is not None, engine.count
        return out["descriptor"]

    first = invoke(data[0])
    saved = first.clone()
    errors = []
    for s in data + [sample(768), sample(251), sample(208, 52)] + data:
        ref = lower(*s)["descriptor"]
        out = invoke(s)
        errors.append((out - ref).abs().max().item())
        torch.testing.assert_close(out, ref, atol=3e-5, rtol=3e-4)
    assert torch.equal(saved, first)
    assert engine.run(lower, *sample(1025)) is None
    assert engine.run(lower, *sample(0)) is None
    assert engine.run(lower, *data[0][:6], data[0][0], *data[0][7:]) is None

    def run(on):
        for i in range(48):
            s = data[i % 4]
            _ = invoke(s) if on else lower(*s)["descriptor"]

    times = []
    for arm in (0, 1, 1, 0) * 2:
        torch.musa.synchronize()
        start = time.perf_counter()
        run(arm)
        torch.musa.synchronize()
        times.append([arm, 1000 * (time.perf_counter() - start) / 48])
    a, b = [statistics.median(v for i, v in times if i == j) for j in (0, 1)]
    engine.clear()
    assert engine.pool.reserve("pressure", 96 << 20)
    assert engine.run(lower, *data[0]) is None
    engine.pool.release("pressure")
    assert engine.pool.stats()["external_bytes"] == 0
    print(
        "RESULT",
        json.dumps(
            dict(
                ms=times,
                native=a,
                graph=b,
                speedup=a / b,
                capture_s=engine.capture_seconds,
                counters=engine.count,
                max_abs=max(errors),
                frames=1,
                nodes=48,
            )
        ),
    )
