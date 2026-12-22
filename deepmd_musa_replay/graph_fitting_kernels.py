# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor adapters around the graph-fitting Triton kernels."""

from .graph_fitting_triton import _backward, _forward, triton


def forward_layer(x, weight, bias, residual, act, state):
    n, din = x.shape
    dout = weight.shape[1]
    use_residual = residual and din == dout
    if _forward is None or x.device.type in ("cpu", "cuda"):
        z = x @ weight
        if bias.numel():
            z = z + bias
        value = z.tanh() if act == 0 else z * z.sigmoid()
        state.copy_(value if act == 0 else z)
        return value + x if use_residual else value
    out = x.new_empty((n, dout))
    _forward[(triton.cdiv(n, 32), triton.cdiv(dout, 32))](
        x, weight, bias, out, state, n, din, dout, bias.numel() != 0,
        use_residual, act, 32, 32, 32,
    )
    return out


def backward_layer(delta, state, weight, residual, act):
    n, dout = delta.shape
    din = weight.shape[0]
    use_residual = residual and din == dout
    if _backward is None or delta.device.type in ("cpu", "cuda"):
        if act == 0:
            grad = delta * (1.0 - state * state)
        else:
            sig = state.sigmoid()
            grad = delta * sig * (1.0 + state * (1.0 - sig))
        dx = grad @ weight.T
        return dx + delta if use_residual else dx
    out = delta.new_empty((n, din))
    _backward[(triton.cdiv(n, 32), triton.cdiv(din, 32))](
        delta, state, weight, out, n, din, dout, use_residual, act, 32, 32, 32,
    )
    return out
