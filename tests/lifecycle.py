# SPDX-License-Identifier: LGPL-3.0-or-later
"""Capacity refusal, post-capture failure, invalid replay and owner teardown."""

import gc
import json
from types import SimpleNamespace
import weakref
import torch
from deepmd.pt_expt.accelerator import resolve_provider
from deepmd.pt_expt.train.replay import wrap_eval
from deepmd.pt_expt.utils.env import DEVICE

cls = resolve_provider("replay", "musa")
a = torch.arange(2, device=DEVICE, dtype=torch.long)
n = torch.tensor([2], device=DEVICE, dtype=torch.long)
args = (
    a,
    n,
    n,
    torch.stack([a, 1 - a]),
    torch.ones((2, 3), device=DEVICE, dtype=torch.float32),
    a >= 0,
    *([None] * 8),
)
opts = dict(cache_budget_bytes=64 << 20)
calls = []


def big(*values):
    calls.append(len(values[4]))
    return {"x": values[4].repeat((2048, 1))}


def simple(*values):
    calls.append(len(values[4]))
    return {"x": values[4].square().sum()}


with torch.no_grad():
    small = cls(DEVICE, opts, graph_bytes=1)
    pool = small.pool
    owner = SimpleNamespace(_task_key="guard", _eval_engine=small)
    wrap_eval(owner, None, simple, DEVICE)(*args)
    assert calls == [2] and not pool.stats()["external_bytes"]
    calls.clear()
    owner._eval_engine = cls(DEVICE, opts, graph_bytes=128 << 10)
    try:
        wrap_eval(owner, None, big, DEVICE)(*args)
    except RuntimeError as exc:
        assert "exceeds its reservation" in str(exc), exc
    else:
        raise AssertionError("An over-budget capture should stop the caller")
    assert calls == [256] * 4 and not pool.stats()["external_bytes"]
    calls.clear()
    owner._eval_engine = cls(DEVICE, opts)
    wrap_eval(owner, None, simple, DEVICE)(*args)
    ref = weakref.ref(owner._eval_engine)
    assert pool.stats()["external_bytes"] > 0
    del owner
    gc.collect()
    assert ref() is None and pool.stats()["external_bytes"] == 0
    print(
        "LIFECYCLE",
        json.dumps(
            dict(
                preflight_native=1,
                oversize_fallback=0,
                owner_collected=True,
                final_bytes=pool.stats()["external_bytes"],
            )
        ),
    )
