# SPDX-License-Identifier: LGPL-3.0-or-later
"""Standard ``torch.library`` + package entry for the generalized DPA4C kernels.

Two surfaces are exposed:

* ``deepmd::dpa4c_l4_layout`` -- a pure, device-agnostic operator that turns the
  descriptor/fitting grade (``channels``, ``lmax``, ``n_radial``, ``neuron``,
  active-type count) into every tensor width the ``lmax=2`` Triton kernels need.
  It runs on CPU and Meta, so the width contract is covered by ordinary pytest
  without a MUSA device.
* :class:`Dpa4cL4Trainer` -- the runnable entry point.  It packs a list of
  single-frame neighbour graphs into the static CSR/CSC dataset, owns the flat
  parameter / gradient / optimizer-state buffers, and drives the Triton runtime
  over the frame schedule.  :meth:`Dpa4cL4Trainer.step` performs one full
  ``auto:1024``-style optimizer step (forward + exact forces + 2nd-order
  backward + fused Adam) and :meth:`Dpa4cL4Trainer.frame_energy_force` reads the
  per-frame energy/force the same kernels produce.

The grade gate comes from :func:`deepmd_musa_replay.dpa4c_l4.is_dpa4c_l4_supported`
and fails closed for anything outside the ``lmax=2`` family
(``Nano``/``Mini``/``Neo``).
"""
from __future__ import annotations

import inspect
from typing import Any, Optional, Sequence

import torch

from . import dpa4c_l4 as _l4

_NAMESPACE = "deepmd"
_lib: Optional["torch.library.Library"] = None
_registered = False


def _layout_impl(channels: int, lmax: int, n_radial: int, neuron: Sequence[int],
                 u_types: int, ntypes: int):
    layout = _l4.build_layout(
        channels=int(channels),
        lmax=int(lmax),
        n_radial=int(n_radial),
        neuron=[int(v) for v in neuron],
        u_types=int(u_types),
        ntypes=int(ntypes),
    )
    return (
        [int(c) for c in layout.degree_channels],
        int(layout.moment_width),
        int(layout.dim_out),
        int(layout.k1),
        int(layout.k2),
        bool(layout.has_degree_one_probe),
    )


_SCHEMAS = {
    "dpa4c_l4_layout": (
        "dpa4c_l4_layout(int channels, int lmax, int n_radial, int[] neuron, "
        "int u_types, int ntypes) -> (int[], int, int, int, int, bool)"
    ),
}


def register() -> "torch.library.Library":
    """Idempotently register the ``deepmd::dpa4c_l4_layout`` operator."""
    global _lib, _registered
    if _registered:
        return _lib
    _lib = torch.library.Library(_NAMESPACE, "FRAGMENT")
    for schema in _SCHEMAS.values():
        _lib.define(schema)
    _lib.impl("dpa4c_l4_layout", _layout_impl, "CompositeExplicitAutograd")
    _registered = True
    return _lib


register()


def dpa4c_l4_layout(channels: int, lmax: int, n_radial: int, neuron: Sequence[int],
                    u_types: int, ntypes: int):
    """Dispatched ``deepmd::dpa4c_l4_layout``; returns the kernel width contract."""
    return torch.ops.deepmd.dpa4c_l4_layout(
        int(channels), int(lmax), int(n_radial), [int(v) for v in neuron],
        int(u_types), int(ntypes),
    )


class Dpa4cL4Trainer:
    """Drive the generalized DPA4C ``lmax=2`` Triton runtime over a frame batch."""

    def __init__(self, model, dataset, uniq_g, u_types, n_pad, e_pad, frame_atoms,
                 *, device, norm_exp: int = 1, pe: float = 1.0, pf: float = 100.0,
                 lr: float = 1.0e-4, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1.0e-8, weight_decay: float = 0.0, layout=None):
        from . import dpa4c_l4_kernels as l4

        self._torch = torch
        self._l4 = l4
        self.model = model
        self.dataset = dataset
        self.uniq_g = uniq_g
        self.u_types = int(u_types)
        self.n_pad = int(n_pad)
        self.e_pad = int(e_pad)
        self.frame_atoms = [int(n) for n in frame_atoms]
        self.dev = torch.device(device)
        self.layout = layout if layout is not None else _l4.get_layout(model, self.u_types)
        self.pe = float(pe)
        self.pf = float(pf)
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.norm_exp = int(norm_exp)

        self.params = [p for p in model.parameters() if p.requires_grad]
        self.param_names = [n for n, p in model.named_parameters() if p.requires_grad]
        total = sum(p.numel() for p in self.params)
        self.flat_p = torch.empty(total, dtype=torch.float32, device=self.dev)
        self.flat_g = torch.zeros(total, dtype=torch.float32, device=self.dev)
        self.flat_m = torch.zeros(total, dtype=torch.float32, device=self.dev)
        self.flat_v = torch.zeros(total, dtype=torch.float32, device=self.dev)
        offset = 0
        for p in self.params:
            n = p.numel()
            self.flat_p[offset : offset + n].copy_(p.detach().reshape(-1))
            p.data = self.flat_p[offset : offset + n].view(p.shape)
            p.grad = self.flat_g[offset : offset + n].view(p.shape)
            offset += n
        self.total = total

        frames = len(self.frame_atoms)
        self.sched = {
            "fi": torch.arange(frames, dtype=torch.int64, device=self.dev),
            "lr": torch.full((frames,), self.lr, dtype=torch.float32, device=self.dev),
            "bc1": torch.full((frames,), 1.0 - self.beta1, dtype=torch.float32, device=self.dev),
            "bc2": torch.full((frames,), 1.0 - self.beta2, dtype=torch.float32, device=self.dev),
            "pe": torch.full((frames,), self.pe / frames, dtype=torch.float32, device=self.dev),
            "pf": torch.tensor(
                [self.pf * n / sum(self.frame_atoms) for n in self.frame_atoms],
                dtype=torch.float32, device=self.dev,
            ),
        }
        self.adam = self._fused_adam()
        self.runtime = self._build_runtime()

    # -- construction helpers --------------------------------------------------

    @staticmethod
    def _fused_adam():
        import triton
        import triton.language as tl

        @triton.jit
        def _kernel(
            p_ptr, g_ptr, m_ptr, v_ptr, lr_ptr, bc1_ptr, bc2_ptr,
            beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
            weight_decay: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < N
            p = tl.load(p_ptr + offs, mask=mask, other=0.0)
            g = tl.load(g_ptr + offs, mask=mask, other=0.0)
            m = tl.load(m_ptr + offs, mask=mask, other=0.0)
            v = tl.load(v_ptr + offs, mask=mask, other=0.0)
            lr = tl.load(lr_ptr)
            bc1 = tl.load(bc1_ptr)
            bc2 = tl.load(bc2_ptr)
            if weight_decay != 0.0:
                g = g + weight_decay * p
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g * g)
            p = p - lr * (m / bc1) / (tl.sqrt(v / bc2) + eps)
            tl.store(p_ptr + offs, p, mask=mask)
            tl.store(m_ptr + offs, m, mask=mask)
            tl.store(v_ptr + offs, v, mask=mask)
            tl.store(g_ptr + offs, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)

        return _kernel

    def _build_runtime(self):
        mapping = {
            "model": self.model, "ds": self.dataset, "dataset": self.dataset,
            "layout": self.layout, "uniq_g": self.uniq_g, "u_types": self.u_types,
            "n_pad": self.n_pad, "e_pad": self.e_pad,
            "flat_p": self.flat_p, "flat_g": self.flat_g,
            "flat_m": self.flat_m, "flat_v": self.flat_v,
            "fused_adam_kernel": self.adam,
            "sched_fi": self.sched["fi"], "sched_lr": self.sched["lr"],
            "sched_bc1": self.sched["bc1"], "sched_bc2": self.sched["bc2"],
            "sched_pe": self.sched["pe"], "sched_pf": self.sched["pf"],
            "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps,
            "weight_decay": self.weight_decay, "device": self.dev,
        }
        names = set(inspect.signature(self._l4.L4BucketRuntime.__init__).parameters)
        return self._l4.L4BucketRuntime(**{k: v for k, v in mapping.items() if k in names})

    @classmethod
    def build(cls, model, frames: list[dict[str, Any]], *, device, rcut: float,
              ntypes: int, active_types: Sequence[int], norm_exp: int = 1,
              n_pad: int | None = None, e_pad: int | None = None, **kwargs):
        """Pack ``frames`` and return a trainer, sizing pads from the frame shapes."""
        from . import dpa4c_l4_kernels as l4

        active = [int(t) for t in active_types]
        t2c = {t: i for i, t in enumerate(active)}
        n_pad = n_pad or ((max(fr["natoms"] for fr in frames) + 15) // 16) * 16
        e_pad = e_pad or ((max(int(fr["edge_index"].shape[1]) for fr in frames) + 63) // 64) * 64
        t2c_np = _numpy_index_map(t2c, ntypes)
        dataset = l4.pack_l4_static_dataset(
            frames, n_pad, e_pad, t2c_np, len(active), rcut, ntypes, norm_exp, torch.device(device)
        )
        uniq_g = torch.tensor(active, dtype=torch.int64, device=device)
        return cls(
            model, dataset, uniq_g, len(active), n_pad, e_pad,
            [fr["natoms"] for fr in frames], device=device, norm_exp=norm_exp, **kwargs,
        )

    # -- runtime surface -------------------------------------------------------

    @torch.no_grad()
    def step(self) -> float:
        """One pooled optimizer step over the whole frame schedule; returns the loss."""
        loss = self.step_grads()
        self._adam()
        return loss

    @torch.no_grad()
    def step_grads(self) -> float:
        """Forward + exact forces + 2nd-order backward; pools gradients into ``flat_g``."""
        acc = torch.zeros_like(self.flat_g)
        loss = 0.0
        self.runtime.cur_step.zero_()
        for _ in range(len(self.frame_atoms)):
            self.flat_g.zero_()
            self.runtime.run_train_step(advance_step=True, do_adam=False)
            acc.add_(self.flat_g)
            loss += float(self.runtime.out_loss[0].item())
        self.flat_g.copy_(acc)
        return loss

    @torch.no_grad()
    def frame_energy_force(self, index: int):
        """Return ``(residual energy, forces[:natoms])`` for one scheduled frame."""
        self.runtime.cur_step.fill_(int(index))
        self.flat_g.zero_()
        self.runtime.run_train_step(advance_step=False, do_adam=False)
        torch.musa.synchronize() if self.dev.type == "musa" else None
        natoms = self.frame_atoms[index]
        energy = float(self.runtime.out_ep[0].item())
        forces = self.runtime.forces_b[:natoms].detach().clone()
        return energy, forces

    def _adam(self) -> None:
        self.runtime.cur_lr.fill_(self.lr)
        self.runtime.cur_bc1.fill_(1.0 - self.beta1)
        self.runtime.cur_bc2.fill_(1.0 - self.beta2)
        n_total = getattr(self.runtime, "total_n", getattr(self.runtime, "tot_n", self.total))
        self.adam[self.runtime.grid_adam](
            self.flat_p, self.flat_g, self.flat_m, self.flat_v,
            self.runtime.cur_lr, self.runtime.cur_bc1, self.runtime.cur_bc2,
            self.beta1, self.beta2, self.eps, self.weight_decay, n_total, 256,
        )

    def state_dict(self) -> dict:
        return {
            "flat_p": self.flat_p.detach().cpu(),
            "layout": self.layout,
            "param_names": list(self.param_names),
        }


def _numpy_index_map(mapping: dict[int, int], ntypes: int):
    import numpy as np

    table = np.zeros(ntypes + 1, dtype=np.int64)
    for src, dst in mapping.items():
        table[src] = dst
    return table
