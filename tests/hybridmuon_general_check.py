#!/usr/bin/env python3
"""Correctness check for the generalized HybridMuon step + Adam kernels.

Covers every real DPA4C-Nano matrix shape from
``R2-F/evidence/cpp-fused-20261219``: ten Muon matrices (rectangular and
square) plus seven Adam parameters.  Three arms are reported:

* ``orthogonalize`` — zero parameters, ``lr=1``; the parameter value is the
  scaled orthogonal update, compared against CPU FP32 and FP64 references.
* ``folded`` — zero parameters with Nesterov momentum, Magma damping and
  weight decay enabled; the whole folded update is compared against a CPU
  reference that reproduces the native optimizer semantics.
* ``adam`` — the bias-corrected Adam update for the seven non-matrix params.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepmd_musa_replay.hybridmuon_native import NativeHybridMuonNS5  # noqa: E402


MUON_SHAPES = [(16, 48), (24, 8), (16, 96), (48, 16), (4, 4), (4, 4), (4, 2),
               (70, 96), (96, 96), (96, 96)]
ADAM_SHAPES = [(119, 8), (1, 16), (96,), (96,), (96,), (96, 1), (1,)]

SMIN = 1.0 / (1.0 + math.exp(1.0 / 2.0))
SMAX = 1.0 / (1.0 + math.exp(-1.0 / 2.0))
COEFF = 0.18


def quintic(x: torch.Tensor) -> torch.Tensor:
    x = x.unsqueeze(0)
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=1.0e-7)
    for _ in range(5):
        gram = torch.bmm(x, x.transpose(1, 2))
        poly = -4.7750 * gram + 2.0315 * torch.bmm(gram, gram)
        x = 3.4445 * x + torch.bmm(poly, x)
    return x[0]


def relative_inf(actual: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = (actual.double() - reference.double()).abs().max()
    denominator = reference.double().abs().max().clamp_min(1.0e-30)
    return float(numerator / denominator)


def orth_reference(update: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    rows, cols = update.shape
    x = update.to(dtype)
    if rows > cols:
        orth = quintic(x.t())
        return orth.t()
    return quintic(x)


def cpu_muon_step(grad, param, buf, score, lr, wd, momentum, magma):
    buf.lerp_(grad, 1.0 - momentum)
    d = torch.lerp(grad, buf, momentum)
    rows, cols = param.shape
    x = d.t() if rows > cols else d
    orth = quintic(x)
    if rows > cols:
        orth = orth.t()
    if magma:
        mv = buf.reshape(1, -1)
        gv = grad.reshape(1, -1)
        dot = (mv * gv).sum(dim=1)
        denom = (mv.norm(dim=1) * gv.norm(dim=1)).clamp(min=1.0e-12)
        cosine = (dot / denom).clamp(min=-1.0, max=1.0)
        raw = (torch.sigmoid(cosine / 2.0) - SMIN) / (SMAX - SMIN)
        raw = raw.clamp(min=0.0, max=1.0)
        score.copy_(0.9 * score + 0.1 * raw)
        damp = 0.1 + 0.9 * score
    else:
        damp = torch.ones(1)
    scale = COEFF * math.sqrt(float(max(rows, cols)))
    param.mul_(1.0 - lr * wd).add_(orth, alpha=-lr * scale * float(damp))


def cpu_adam(grad, exp_avg, exp_avg_sq, param, step_size, bias_corr2, beta1, beta2, eps):
    exp_avg.lerp_(grad, 1.0 - beta1)
    exp_avg_sq.lerp_(grad * grad, 1.0 - beta2)
    denom = (exp_avg_sq / bias_corr2).sqrt() + eps
    param.add_(exp_avg / denom, alpha=-step_size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--lr", type=float, default=1.0e-8)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.95)
    args = parser.parse_args()

    import torch_musa  # noqa: F401

    device = torch.device("musa:0")
    torch.musa.set_device(device)
    torch.manual_seed(args.seed)
    native = NativeHybridMuonNS5(args.build_dir)

    grads = [torch.randn(shape, dtype=torch.float32) for shape in MUON_SHAPES]
    dev_grads = [t.to(device) for t in grads]

    # --- Arm 1. orthogonality gate (lr=1, zero parameters) -----------------
    gate_params = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in MUON_SHAPES]
    native.apply_step(dev_grads, gate_params, learning_rate=1.0)
    torch.musa.synchronize(device)
    gate = []
    for i, shape in enumerate(MUON_SHAPES):
        rows, cols = shape
        scale = COEFF * math.sqrt(float(max(rows, cols)))
        ref32 = -scale * orth_reference(grads[i], torch.float32)
        ref64 = -scale * orth_reference(grads[i], torch.float64)
        gate.append({
            "shape": list(shape),
            "vs_cpu_fp32": relative_inf(gate_params[i].cpu(), ref32),
            "vs_cpu_fp64": relative_inf(gate_params[i].cpu(), ref64),
        })

    # --- Arm 2. folded step (momentum + Magma + weight decay) --------------
    fold_grads = [torch.randn(shape, dtype=torch.float32) for shape in MUON_SHAPES]
    fold_params = [torch.zeros(shape, dtype=torch.float32) for shape in MUON_SHAPES]
    fold_bufs = [torch.randn(shape, dtype=torch.float32) for shape in MUON_SHAPES]
    fold_scores = [torch.full((1,), 0.5, dtype=torch.float32) for _ in MUON_SHAPES]
    ref_params = [p.clone() for p in fold_params]
    ref_bufs = [b.clone() for b in fold_bufs]
    ref_scores = [s.clone() for s in fold_scores]
    for i, shape in enumerate(MUON_SHAPES):
        cpu_muon_step(fold_grads[i], ref_params[i], ref_bufs[i], ref_scores[i],
                      args.lr, args.weight_decay, args.momentum, True)

    dev_fold_grads = [t.to(device) for t in fold_grads]
    dev_fold_params = [t.to(device) for t in fold_params]
    dev_fold_bufs = [t.to(device) for t in fold_bufs]
    dev_fold_scores = [t.to(device) for t in fold_scores]
    native.apply_step(
        dev_fold_grads, dev_fold_params,
        learning_rate=args.lr, momentum=args.momentum, momentum_buffers=dev_fold_bufs,
        weight_decay=args.weight_decay, magma_scores=dev_fold_scores,
    )
    torch.musa.synchronize(device)
    folded = []
    for i, shape in enumerate(MUON_SHAPES):
        folded.append({
            "shape": list(shape),
            "param_rel": relative_inf(dev_fold_params[i].cpu(), ref_params[i]),
            "momentum_rel": relative_inf(dev_fold_bufs[i].cpu(), ref_bufs[i]),
            "magma_score_rel": relative_inf(dev_fold_scores[i].cpu(), ref_scores[i]),
        })

    # --- Arm 3. Adam --------------------------------------------------------
    a_grads = [torch.randn(shape, dtype=torch.float32) for shape in ADAM_SHAPES]
    a_params = [torch.zeros(shape, dtype=torch.float32) for shape in ADAM_SHAPES]
    a_ea = [torch.randn(shape, dtype=torch.float32) for shape in ADAM_SHAPES]
    a_eas = [torch.rand(shape, dtype=torch.float32) for shape in ADAM_SHAPES]
    beta1, beta2, eps = 0.9, 0.999, 1.0e-20
    step_sizes = [0.01 / (1.0 - beta1 ** (k + 1)) for k in range(len(ADAM_SHAPES))]
    bias_corr2s = [1.0 - beta2 ** (k + 1) for k in range(len(ADAM_SHAPES))]

    r_a_params = [p.clone() for p in a_params]
    r_ea = [t.clone() for t in a_ea]
    r_eas = [t.clone() for t in a_eas]
    for i in range(len(ADAM_SHAPES)):
        cpu_adam(a_grads[i], r_ea[i], r_eas[i], r_a_params[i],
                 step_sizes[i], bias_corr2s[i], beta1, beta2, eps)

    dev_a_params = [t.to(device) for t in a_params]
    native.apply_adam(
        [t.to(device) for t in a_grads],
        [t.to(device) for t in a_ea],
        [t.to(device) for t in a_eas],
        dev_a_params,
        step_sizes, bias_corr2s, beta1=beta1, beta2=beta2, eps=eps,
    )
    torch.musa.synchronize(device)

    adam = []
    for i, shape in enumerate(ADAM_SHAPES):
        adam.append({
            "shape": list(shape),
            "param_rel": relative_inf(dev_a_params[i].cpu(), r_a_params[i]),
        })

    native.close()
    result = {
        "orthogonality": gate,
        "orthogonalize_max_vs_cpu_fp32": max(item["vs_cpu_fp32"] for item in gate),
        "orthogonalize_max_vs_cpu_fp64": max(item["vs_cpu_fp64"] for item in gate),
        "folded": folded,
        "folded_max_param_rel": max(item["param_rel"] for item in folded),
        "folded_max_momentum_rel": max(item["momentum_rel"] for item in folded),
        "adam": adam,
        "adam_max_param_rel": max(item["param_rel"] for item in adam),
    }
    result["max_relative_inf_error"] = max(
        result["orthogonalize_max_vs_cpu_fp32"],
        result["orthogonalize_max_vs_cpu_fp64"],
        result["folded_max_param_rel"],
        result["adam_max_param_rel"],
    )
    print("HYBRIDMUON_GENERAL_CHECK " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
