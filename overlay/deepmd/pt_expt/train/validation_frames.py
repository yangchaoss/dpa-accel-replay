# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit, bounded geometry reuse for repeated full validation."""

from __future__ import annotations

import hashlib
import threading
from collections import Counter, OrderedDict
from contextlib import contextmanager

import numpy as np
from deepmd.dpmodel.utils.neighbor_graph import compact_nodes
from deepmd.pt_expt.utils.env import DEVICE, GLOBAL_PT_FLOAT_PRECISION
from deepmd.pt_expt.utils.graph_builder import build_neighbor_graph_for_method

import torch


def _identity(*items):
    h = hashlib.sha256()
    for item in items:
        if item is None:
            h.update(b"none")
        else:
            data = np.ascontiguousarray(item)
            h.update(repr((data.shape, data.dtype.str)).encode())
            h.update(data.tobytes())
    return h.digest()


def _layout(model):
    return tuple(
        (id(x), x.data_ptr(), x.device, x.dtype, x.shape, x.stride(), x.requires_grad)
        for x in (*model.parameters(), *model.buffers())
    )


class ValidationFrames:
    """One live uncompressed energy model. Keep only detached graph inputs."""

    def __init__(self, model, provider=None, *, budget=128 << 20):
        if type(budget) is not int or budget < 0:
            raise ValueError("expected nonnegative geometry budget")
        self.model = model
        self.provider = provider
        self.budget = budget
        self.used = self.peak = 0
        self.cache = OrderedDict()
        self.count = Counter()
        self.thread = threading.get_ident()
        self.stamp = _layout(model)
        self.scope = None

        def lower(*args):
            with torch.enable_grad():
                raw = model.forward_common_lower_graph(
                    *args[:6], do_atomic_virial=False
                )
            return {k: v.detach() for k, v in raw.items() if torch.is_tensor(v)}

        self.lower = lower

    def clear(self):
        if self.provider is not None:
            self.provider.clear()
        self.cache.clear()
        self.used = 0

    def _eligible(self, m, types):
        atom = getattr(m, "atomic_model", None)
        d = getattr(atom, "descriptor", None)
        return (
            m is self.model
            and type(m).__name__ == "EnergyModel"
            and not m.training
            and type(d).__name__ == "DescrptDPA4C"
            and not d.training
            and not d.compress
            and not d.use_amp_infer
            and d.spin is None
            and d.charge_spin_embedding is None
            and not atom.required_topologies()
            and not atom.get_pair_exclude_types()
            and not m.get_dim_fparam()
            and not m.get_dim_aparam()
            and not getattr(m, "_hessian_enabled", False)
            and m._resolve_graph_method(None) == "dense"
            and not m._forward_hooks
            and not m._forward_pre_hooks
            and not torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled(d.stddev.device.type)
            and types.ndim == 2
            and types.size > 0
            and np.min(types) >= 0
            and not any(
                getattr(d, k, None) is not None
                for k in ("_frozen_heads", "_frozen_pair", "_frozen_radial")
            )
        )

    def _prepare(self, coord, types, box):
        model = self.model
        key = (
            (float(model.get_rcut()), _identity(coord, types, box))
            if self.budget
            else None
        )
        if key in self.cache:
            self.cache.move_to_end(key)
            self.count["hits"] += 1
            return self.cache[key][0]
        self.count["builds"] += 1
        dtype = GLOBAL_PT_FLOAT_PRECISION

        def numeric(a):
            # Match FullValidator's host cast before uploading coordinates.
            return torch.tensor(
                a.astype(np.float32 if dtype == torch.float32 else np.float64),
                dtype=dtype,
                device=DEVICE,
            )

        nf, n = types.shape
        c = numeric(coord.reshape(nf, n, 3))
        a = torch.tensor(types.astype(np.int64), dtype=torch.long, device=DEVICE)
        b = None if box is None else numeric(box.reshape(nf, 3, 3))
        c, b, _, _, _, _, precision = model._input_type_cast(c, box=b)
        ng = build_neighbor_graph_for_method(
            "dense",
            c,
            a,
            b,
            model.get_rcut(),
            model.atomic_model.pair_excl,
            with_csr=False,
        )
        flat = a.reshape(-1)
        ng, idx = compact_nodes(ng, flat >= 0)
        if ng.destination_sorted or ng.destination_order is not None:
            return None
        args = tuple(
            x.detach().contiguous()
            for x in (flat[idx], ng.n_node, ng.edge_index, ng.edge_vec, ng.edge_mask)
        )
        prepared = (args, precision)
        size = sum(x.untyped_storage().nbytes() for x in args)
        if size <= self.budget:
            while self.used + size > self.budget:
                _, (_, freed) = self.cache.popitem(last=False)
                self.used -= freed
                self.count["evicted"] += 1
            self.cache[key] = (prepared, size)
            self.used += size
            self.peak = max(self.peak, self.used)
        return prepared

    def predict(self, model, coord, types, box, virial):
        if threading.get_ident() != self.thread:
            raise RuntimeError("validation frames used by another thread")
        if not self._eligible(model, types):
            self.count["bypass"] += 1
            return None
        scope = None if self.provider is None else self.provider.stream()
        stamp = _layout(model)
        if self.scope != scope or self.stamp != stamp:
            self.clear()
            self.count["reset"] += 1
            self.stamp = stamp
            self.scope = scope
        with torch.no_grad():
            prepared = self._prepare(coord, types, box)
            if prepared is None:
                self.count["bypass"] += 1
                return None
            (atype, nn, idx, vec, mask), precision = prepared
            args = (atype, nn, nn, idx, vec, mask)
            raw = None
            if self.provider is not None:
                raw = self.provider.run(self.lower, *args)
                self.count["refused" if raw is None else "replayed"] += 1
            if raw is None:
                raw = self.lower(*args)
            out = model._output_type_cast(raw, precision)
            nf, n = types.shape
            result = {
                "energy": out["energy_redu"].cpu().numpy().reshape(nf, 1),
                "force": out["energy_derv_r"].cpu().numpy().reshape(nf, n * 3),
            }
            if virial:
                result["virial"] = (
                    out["energy_derv_c_redu"].cpu().numpy().reshape(nf, 9)
                )
        self.count["batches"] += 1
        self.count["frames"] += nf
        return result


@contextmanager
def validation_frames(validator, provider=None, *, budget=128 << 20):
    """Bind only to this validator. Never attach a plan to a checkpoint or model."""
    if (
        getattr(validator, "_validation_frames", None) is not None
        or validator.is_distributed
    ):
        raise ValueError("requires one local validator without an existing plan")
    plan = ValidationFrames(validator.model, provider, budget=budget)
    validator._validation_frames = plan
    try:
        yield plan
    finally:
        del validator._validation_frames
        plan.clear()
