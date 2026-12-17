# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit provider binding for the DeepPot eager graph checkpoint path only."""

from __future__ import annotations

import threading
from collections import Counter
from contextlib import contextmanager

import torch


def _stamp(m):
    d = m.atomic_model.descriptor
    if (
        m.training
        or d.training
        or d.compress
        or d.use_amp_infer
        or d.spin is not None
        or d.charge_spin_embedding is not None
        or getattr(m, "_hessian_enabled", False)
        or any(
            getattr(d, k, None) is not None
            for k in ("_frozen_heads", "_frozen_pair", "_frozen_radial")
        )
    ):
        return ()
    ts = (*m.parameters(), *m.buffers())
    if any(t.requires_grad for t in ts):
        return ()
    return tuple((id(x), x._version, x.data_ptr(), x.device, x.dtype) for x in ts)


@contextmanager
def checkpoint_context(dp, provider):
    """Keep native host packing, graph construction and NumPy result conversion."""
    ev = dp.deep_eval
    if (
        getattr(ev, "_checkpoint_graph", None) is None
        or ev._checkpoint_graph is not ev.exported_module
        or ev._is_pt2
        or ev.metadata.get("topologies")
        or getattr(ev, "_graph_context", None) is not None
    ):
        raise ValueError("requires an idle eager graph checkpoint")
    m = ev._dpmodel
    if type(m.atomic_model.descriptor).__name__ != "DescrptDPA4C":
        raise ValueError("requires DPA4C")
    stamp = _stamp(m)
    if not stamp:
        raise ValueError("expected a frozen, uncompressed DPA4C checkpoint")
    owner = threading.get_ident()
    raw = ev.exported_module
    stats = Counter()

    def invoke(*args):
        with torch.enable_grad():
            out = raw(*args, None, None, None)
        return {k: t.detach() for k, t in out.items() if torch.is_tensor(t)}

    def run(*args):
        if threading.get_ident() != owner:
            raise RuntimeError("a separate inference context is required per thread")
        if (
            len(args) != 13
            or any(x is not None for x in args[10:])
            or args[1].numel() != 1
            or args[4].requires_grad
            or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled(args[0].device.type)
            or ev._dpmodel is not m
            or ev.exported_module is not raw
            or stamp != _stamp(m)
        ):
            stats["bypass"] += 1
            return ev.exported_module(*args)
        with torch.no_grad():
            result = provider.run(invoke, *args[:10])
        if result is None:
            stats["refused"] += 1
            return raw(*args)
        stats["served"] += 1
        return result

    ev._graph_context = run
    try:
        yield stats
    finally:
        del ev._graph_context
        provider.clear()
