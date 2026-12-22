# SPDX-License-Identifier: LGPL-3.0-or-later
"""Implement the three existing DeepMD graph-fitting MUSA operators."""
import torch

from .graph_fitting_kernels import backward_layer, forward_layer


def _forward(x, atype, ws, bs, resnets, w_head, b_head, atom_bias, act):
    if act not in (0, 1) or not ws:
        raise ValueError("graph fitting requires layers and tanh/silu activation")
    x = x.to(dtype=torch.float32).contiguous()
    atype = atype.to(dtype=torch.int64).contiguous()
    ws = [w.to(dtype=torch.float32).contiguous() for w in ws]
    bs = [b.to(dtype=torch.float32).contiguous() for b in bs]
    w_head = w_head.to(dtype=torch.float32).contiguous()
    b_head = b_head.to(dtype=torch.float32).contiguous()
    atom_bias = atom_bias.contiguous()
    n, offset, h = x.shape[0], 0, x
    saved = x.new_empty((n * sum(w.shape[1] for w in ws),))
    if not n:
        return x.new_empty((0, 1), dtype=torch.float64), saved
    for i, w in enumerate(ws):
        width = w.shape[1]
        state = saved[offset:offset + n * width].view(n, width)
        h = forward_layer(h, w, bs[i], bool(resnets[i]), act, state)
        offset += n * width
    energy = h @ w_head.reshape(-1, 1)
    if b_head.numel():
        energy = energy + b_head.reshape(1, 1)
    return energy.to(torch.float64) + atom_bias[atype].reshape(-1, 1), saved.reshape(-1)


def graph_fitting(x, atype, ws, bs, resnets, w_head, b_head, bias_atom_e, act):
    with torch.no_grad():
        return _forward(x, atype, ws, bs, resnets, w_head, b_head, bias_atom_e, act)


def graph_fitting_backward(d_e, saved, ws, bs, resnets, w_head, act):
    if act not in (0, 1) or not ws:
        raise ValueError("graph fitting requires layers and tanh/silu activation")
    d_e = d_e.to(dtype=torch.float32).contiguous()
    saved = saved.to(dtype=torch.float32).contiguous()
    ws = [w.to(dtype=torch.float32).contiguous() for w in ws]
    w_head = w_head.to(dtype=torch.float32).contiguous()
    n, total = saved.numel() // sum(w.shape[1] for w in ws), 0
    if not n:
        return saved.new_empty((0, ws[0].shape[0]))
    offsets = []
    for w in ws:
        offsets.append(total)
        total += n * w.shape[1]
    with torch.no_grad():
        delta = d_e.reshape(-1, 1).to(torch.float32) * w_head.reshape(1, -1)
        for i in range(len(ws) - 1, -1, -1):
            w, width = ws[i], ws[i].shape[1]
            state = saved.reshape(-1)[offsets[i]:offsets[i] + n * width].view(n, width)
            residual = bool(resnets[i]) and w.shape[0] == width
            delta = backward_layer(delta, state, w, residual, act)
        return delta


def graph_fitting_energy_gradient(x, atype, ws, bs, resnets, w_head, b_head,
                                  bias_atom_e, act, seed, tile):
    work_x = x.to(dtype=torch.float32).contiguous()
    atype = atype.to(dtype=torch.int64).contiguous()
    seed = seed.to(dtype=torch.float32).contiguous()
    energy = torch.empty((x.shape[0], 1), dtype=torch.float64, device=x.device)
    step = int(tile) if int(tile) > 0 else max(x.shape[0], 1)
    with torch.no_grad():
        for start in range(0, work_x.shape[0], step):
            end = min(start + step, work_x.shape[0])
            e, saved = _forward(work_x[start:end], atype[start:end], ws, bs, resnets,
                                w_head, b_head, bias_atom_e, act)
            dx = graph_fitting_backward(seed[start:end], saved, ws, bs, resnets,
                                        w_head, act)
            energy[start:end].copy_(e)
            work_x[start:end].copy_(dx)
        x.copy_(work_x)
    return energy
