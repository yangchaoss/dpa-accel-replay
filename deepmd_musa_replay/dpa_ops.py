# SPDX-License-Identifier: LGPL-3.0-or-later
"""Standard ``torch.library`` registration for the route-3 operator surface.

Route 3 exposes its kernels through the PyTorch dispatcher under the ``deepmd``
namespace so that route 1 / route 2 callers can use one device-agnostic
operator schema:

* ``deepmd::hybridmuon_ns5_step`` -- full-size HybridMuon NS5 update (any 2-D
  shape, any group length) with optional Nesterov momentum, Magma damping and
  weight decay; mutates ``parameters`` / ``momentum`` / ``magma_scores``.
* ``deepmd::hybridmuon_adam_step`` -- bias-corrected Adam update for the
  non-matrix parameters; mutates ``exp_avgs`` / ``exp_avg_sqs`` / ``parameters``.
* ``deepmd::v22_build_graph`` -- dense V22 neighbour graph and stable CSR
  metadata.
* ``deepmd::segment_reduce_csr`` -- deterministic lock-free CSR reduction.
* ``deepmd::graph_fitting*`` -- generic MLP inference and input-gradient kernels.

Each operator has a CPU reference/Meta kernel and a MUSA implementation.
Route 3 defines its own schemas and exports the implementation table via
``register_deepmd_ops``; ``deepmd-musa-ext`` performs the only ``PrivateUse1``
binding, so ``deepmd-kit``'s schemas are never redefined here.

``musa_dispatch_target()`` reports the exact torch_musa device type and the
dispatch key that ``torch.library.impl`` resolved it to (``PrivateUse1`` under
the default rename) for audit and for the opcheck probe.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch

from . import hybridmuon_general as _hg
from .graph_fitting import (
    graph_fitting,
    graph_fitting_backward,
    graph_fitting_energy_gradient,
)

_NAMESPACE = "deepmd"
_lib: Optional["torch.library.Library"] = None
_registered = False
_dispatch: Optional[tuple[str, str]] = None


def _musa_target() -> Optional[tuple[str, str]]:
    """Return ``(device_type, dispatch_key)`` for torch_musa, or ``None``."""
    global _dispatch
    if _dispatch is not None:
        return _dispatch
    try:
        import torch_musa  # noqa: F401
    except Exception:
        return None
    name = torch._C._get_privateuse1_backend_name()
    if name == "privateuse1":
        return None
    _dispatch = (name, str(torch._C._dispatch_key_for_device(name)))
    return _dispatch


def musa_dispatch_target() -> Optional[tuple[str, str]]:
    """Report ``(torch_musa device type, resolved dispatch key)`` or ``None``."""
    return _musa_target()


# --- HybridMuon ---------------------------------------------------------------


def _ns5_impl(updates, parameters, momentum, magma_scores, lr_scales, decays, dampings,
              momentum_factor, use_momentum, use_magma) -> None:
    _hg.apply_matrix_group(
        updates, parameters, momentum, magma_scores,
        lr_scales, decays, dampings, momentum_factor, use_momentum, use_magma,
    )


def _ns5_fake(updates, parameters, momentum, magma_scores, lr_scales, decays, dampings,
              momentum_factor, use_momentum, use_magma) -> None:
    return None


def _adam_impl(gradients, exp_avgs, exp_avg_sqs, parameters, step_sizes, bias_corr2s,
               decays, beta1, beta2, eps) -> None:
    count = len(parameters)
    for index in range(count):
        parameter = parameters[index]
        grad = gradients[index]
        mean = exp_avgs[index]
        square = exp_avg_sqs[index]
        mean.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        square.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        denom = (square / bias_corr2s[index]).sqrt().add_(eps)
        parameter.mul_(decays[index]).addcdiv_(mean, denom, value=-step_sizes[index])


def _adam_fake(gradients, exp_avgs, exp_avg_sqs, parameters, step_sizes, bias_corr2s,
               decays, beta1, beta2, eps) -> None:
    return None


# --- V22 / CSR ----------------------------------------------------------------


def _build_v22_graph_impl(xyz: torch.Tensor, types: torch.Tensor, owner: torch.Tensor,
                          nloc: int, cutoff: float):
    from musa_ops import build_v22_graph

    graph = build_v22_graph(xyz, types, owner, nloc, cutoff)
    return (
        graph.n_node,
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
    )


def _build_v22_graph_fake(xyz: torch.Tensor, types: torch.Tensor, owner: torch.Tensor,
                          nloc: int, cutoff: float):
    frames, nall = xyz.shape[0], xyz.shape[1]
    edges = torch.library.get_ctx().new_dynamic_size()
    rows = frames * nloc
    n_node = xyz.new_full((frames,), nloc, dtype=torch.int64)
    return (
        n_node,
        xyz.new_empty((2, edges), dtype=torch.int64),
        xyz.new_empty((edges, 3)),
        xyz.new_empty((edges,), dtype=torch.bool),
        xyz.new_empty((edges,), dtype=torch.int64),
        xyz.new_empty((rows + 1,), dtype=torch.int64),
        xyz.new_empty((edges,), dtype=torch.int64),
        xyz.new_empty((rows + 1,), dtype=torch.int64),
    )


def _reduce_impl(data: torch.Tensor, dst: torch.Tensor, order: torch.Tensor,
                 ptr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    from musa_ops import segment_reduce_csr

    return segment_reduce_csr(data, dst, order, ptr, mask)


def _reduce_fake(data: torch.Tensor, dst: torch.Tensor, order: torch.Tensor,
                 ptr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return data.new_empty((ptr.shape[0] - 1, data.shape[1]))


def _setup_reduce(ctx, inputs, output) -> None:
    _, dst, order, ptr, mask = inputs
    ctx.save_for_backward(dst, order, ptr, mask)


def _backward_reduce(ctx, grad_output: torch.Tensor):
    dst, order, ptr, mask = ctx.saved_tensors
    gathered = grad_output.index_select(0, dst.to(torch.int64))
    return torch.where(mask[:, None], gathered, torch.zeros_like(gathered)), None, None, None, None


_SCHEMAS = {
    "hybridmuon_ns5_step": (
        "hybridmuon_ns5_step(Tensor[] updates, Tensor(a1!)[] parameters, "
        "Tensor(a2!)[] momentum, Tensor(a3!)[] magma_scores, float[] lr_scales, "
        "float[] decays, float[] dampings, float momentum_factor, "
        "bool use_momentum, bool use_magma) -> ()"
    ),
    "hybridmuon_adam_step": (
        "hybridmuon_adam_step(Tensor[] gradients, Tensor(a1!)[] exp_avgs, "
        "Tensor(a2!)[] exp_avg_sqs, Tensor(a3!)[] parameters, float[] step_sizes, "
        "float[] bias_corr2s, float[] decays, float beta1, float beta2, float eps) -> ()"
    ),
    "v22_build_graph": (
        "v22_build_graph(Tensor xyz, Tensor types, Tensor owner, int nloc, float cutoff) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "segment_reduce_csr": (
        "segment_reduce_csr("
        "Tensor data, Tensor dst, Tensor order, Tensor ptr, Tensor mask"
        ") -> Tensor"
    ),
}


_OWN_IMPLS = {
    "hybridmuon_ns5_step": _ns5_impl,
    "hybridmuon_adam_step": _adam_impl,
    "v22_build_graph": _build_v22_graph_impl,
    "segment_reduce_csr": _reduce_impl,
}
_DEF_IMPLS = _OWN_IMPLS | {
    "graph_fitting": graph_fitting,
    "graph_fitting_backward": graph_fitting_backward,
    "graph_fitting_energy_gradient": graph_fitting_energy_gradient,
}


def _ensure_schemas() -> "torch.library.Library":
    """Idempotently define Route-3's own ``deepmd::`` schemas and CPU kernels."""
    global _lib, _registered
    if _registered:
        return _lib
    _lib = torch.library.Library(_NAMESPACE, "FRAGMENT")
    for schema in _SCHEMAS.values():
        _lib.define(schema)
    for name, impl in _OWN_IMPLS.items():
        _lib.impl(name, impl, "CPU")
    torch.library.register_fake("deepmd::hybridmuon_ns5_step", _ns5_fake)
    torch.library.register_fake("deepmd::hybridmuon_adam_step", _adam_fake)
    torch.library.register_fake("deepmd::v22_build_graph", _build_v22_graph_fake)
    torch.library.register_fake("deepmd::segment_reduce_csr", _reduce_fake)
    torch.library.register_autograd(
        torch.ops.deepmd.segment_reduce_csr.default,
        _backward_reduce,
        setup_context=_setup_reduce,
    )
    _registered = True
    return _lib


def register_deepmd_ops(library=None) -> dict[str, callable]:
    """Idempotently define own schemas and return ``{op_name: impl}``.

    The single ``PrivateUse1`` binding is owned by ``deepmd-musa-ext``.
    """
    _ensure_schemas()
    return dict(_DEF_IMPLS)


register_deepmd_ops()


# --- public wrappers ----------------------------------------------------------


def hybridmuon_ns5_step(
    updates: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    *,
    learning_rate: float,
    lr_adjust_coeff: float = 0.18,
    momentum: float | None = None,
    momentum_buffers: Sequence[torch.Tensor] | None = None,
    weight_decay: float = 0.0,
    magma_scores: Sequence[torch.Tensor] | None = None,
    damping: Sequence[float] | None = None,
) -> None:
    """Dispatched full-size HybridMuon NS5 step (see :func:`hybridmuon_general.
    apply_step`)."""
    count = len(parameters)
    if len(updates) != count or count < 1:
        raise ValueError("updates and parameters must be non-empty and equal length")
    decay = 1.0 - float(learning_rate) * float(weight_decay)
    lr_scales = [
        float(learning_rate) * float(lr_adjust_coeff) * math.sqrt(float(max(p.shape)))
        for p in parameters
    ]
    dampings = [1.0] * count if damping is None else [float(v) for v in damping]
    torch.ops.deepmd.hybridmuon_ns5_step(
        list(updates),
        list(parameters),
        list(momentum_buffers) if momentum_buffers is not None else [],
        list(magma_scores) if magma_scores is not None else [],
        lr_scales,
        [decay] * count,
        dampings,
        0.0 if momentum is None else float(momentum),
        momentum is not None,
        magma_scores is not None,
    )


def hybridmuon_adam_step(
    gradients: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    step_sizes: Sequence[float],
    bias_corr2s: Sequence[float],
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-20,
    decay: float = 1.0,
) -> None:
    """Dispatched bias-corrected Adam step for non-matrix parameters."""
    count = len(parameters)
    torch.ops.deepmd.hybridmuon_adam_step(
        list(gradients),
        list(exp_avgs),
        list(exp_avg_sqs),
        list(parameters),
        [float(v) for v in step_sizes],
        [float(v) for v in bias_corr2s],
        [float(decay)] * count,
        float(beta1),
        float(beta2),
        float(eps),
    )


def build_v22_graph(
    xyz: torch.Tensor,
    types: torch.Tensor,
    owner: torch.Tensor,
    nloc: int,
    cutoff: float,
):
    """Dispatched ``deepmd::v22_build_graph``; returns a ``DenseNeighborGraph``."""
    from musa_ops import DenseNeighborGraph

    fields = torch.ops.deepmd.v22_build_graph(xyz, types, owner, int(nloc), float(cutoff))
    return DenseNeighborGraph(*fields)


def segment_reduce_csr(
    data: torch.Tensor,
    dst: torch.Tensor,
    order: torch.Tensor,
    ptr: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Dispatched ``deepmd::segment_reduce_csr``."""
    return torch.ops.deepmd.segment_reduce_csr(data, dst, order, ptr, mask)
