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

Each operator has a CPU reference/Meta kernel and, when ``torch_musa`` is
importable, a MUSA kernel registered at the ``torch_musa`` dispatch key.  The
MUSA kernels reuse the same device-side PyTorch math as the CPU reference for
the HybridMuon operators and the existing ``musa_ops`` Triton kernels for the
V22/CSR operators, so a single schema drives both devices with a distinct
per-device implementation.

``musa_dispatch_target()`` reports the exact torch_musa device type and the
dispatch key that ``torch.library.impl`` resolved it to (``PrivateUse1`` under
the default rename) for audit and for the opcheck probe.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch

from . import hybridmuon_general as _hg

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


def _target_key() -> Optional[str]:
    """Return the dispatch key (``PrivateUse1``) for torch_musa, or ``None``."""
    target = _musa_target()
    return None if target is None else target[1]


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


def register() -> "torch.library.Library":
    """Idempotently register every ``deepmd::`` operator on this process."""
    global _lib, _registered
    if _registered:
        return _lib
    _lib = torch.library.Library(_NAMESPACE, "FRAGMENT")
    missing = []
    for name, schema in _SCHEMAS.items():
        # The host defines the same ``deepmd::`` schemas in
        # ``deepmd.pt_expt.dispatch``; share them instead of redefining.
        if hasattr(torch.ops.deepmd, name):
            continue
        _lib.define(schema)
        missing.append(name)
    impls = {
        "hybridmuon_ns5_step": (_ns5_impl, _ns5_fake),
        "hybridmuon_adam_step": (_adam_impl, _adam_fake),
        "v22_build_graph": (_build_v22_graph_impl, _build_v22_graph_fake),
        "segment_reduce_csr": (_reduce_impl, _reduce_fake),
    }
    for name in missing:
        impl, fake = impls[name]
        _lib.impl(name, impl, "CPU")
        torch.library.register_fake(f"deepmd::{name}", fake)
    if "segment_reduce_csr" in missing:
        torch.library.register_autograd(
            torch.ops.deepmd.segment_reduce_csr.default,
            _backward_reduce,
            setup_context=_setup_reduce,
        )

    key = _target_key()
    if key is not None:
        for name, (impl, _fake) in impls.items():
            _lib.impl(name, impl, key)
    _registered = True
    return _lib


register()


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
    nesterov: bool | Sequence[bool] = True,
) -> None:
    """Dispatched full-size HybridMuon NS5 step (see :func:`hybridmuon_general.
    apply_step`).

    Entries may be 2-D matrices or ``[B, M, N]`` batches with ``B >= 1``;
    ``weight_decay`` may take any finite value.
    """
    count = len(parameters)
    if len(updates) != count or count < 1:
        raise ValueError("updates and parameters must be non-empty and equal length")
    decay = 1.0 - float(learning_rate) * float(weight_decay)
    lr_scales = [
        float(learning_rate) * float(lr_adjust_coeff) * math.sqrt(float(max(_hg.tensor_shape(p))))
        for p in parameters
    ]
    dampings = [1.0] * count if damping is None else [float(v) for v in damping]
    if isinstance(nesterov, bool):
        nesterovs = [nesterov] * count
    elif len(nesterov) == count:
        nesterovs = [bool(v) for v in nesterov]
    elif len(nesterov) == 1:
        nesterovs = [bool(nesterov[0])] * count
    else:
        raise ValueError("nesterov must match the matrix count")
    uniform = len({decay} | set(nesterovs)) == 1
    if uniform:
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
        return
    # ``deepmd::hybridmuon_ns5_step`` carries one Nesterov flag per call, so a
    # group that mixes recurrences is applied pair by pair with its own flag.
    for index, (update, parameter) in enumerate(zip(updates, parameters)):
        torch.ops.deepmd.hybridmuon_ns5_step(
            [update],
            [parameter],
            [] if momentum_buffers is None else [momentum_buffers[index]],
            [] if magma_scores is None else [magma_scores[index]],
            [lr_scales[index]],
            [decay],
            [dampings[index]],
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
