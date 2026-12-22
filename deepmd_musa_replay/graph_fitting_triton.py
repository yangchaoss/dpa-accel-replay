# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shape-generic fused GEMM and activation kernels for graph fitting."""

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # CPU-only installations use the tensor reference below.
    triton = tl = libdevice = None

_forward = _backward = None
if triton is not None:

    @triton.jit
    def _forward(x, w, bias, out, state, N: tl.constexpr, DI: tl.constexpr,
                 DO: tl.constexpr, HAS_BIAS: tl.constexpr,
                 RESIDUAL: tl.constexpr, ACT: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.float32)
        for start in range(0, DI, BK):
            kk = start + k
            a = tl.load(x + m[:, None] * DI + kk[None, :],
                        (m[:, None] < N) & (kk[None, :] < DI), 0)
            b = tl.load(w + kk[:, None] * DO + n[None, :],
                        (kk[:, None] < DI) & (n[None, :] < DO), 0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
        if HAS_BIAS:
            acc += tl.load(bias + n, n < DO, 0)[None, :]
        if ACT == 0:
            y = libdevice.tanh(acc)
            s = y
        else:
            y = acc * tl.sigmoid(acc)
            s = acc
        if RESIDUAL:
            y += tl.load(x + m[:, None] * DI + n[None, :],
                         (m[:, None] < N) & (n[None, :] < DO), 0)
        mask = (m[:, None] < N) & (n[None, :] < DO)
        tl.store(out + m[:, None] * DO + n[None, :], y, mask)
        tl.store(state + m[:, None] * DO + n[None, :], s, mask)

    @triton.jit
    def _backward(delta, state, w, out, N: tl.constexpr, DI: tl.constexpr,
                  DO: tl.constexpr, RESIDUAL: tl.constexpr,
                  ACT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr):
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.float32)
        for start in range(0, DO, BK):
            kk = start + k
            d = tl.load(delta + m[:, None] * DO + kk[None, :],
                        (m[:, None] < N) & (kk[None, :] < DO), 0)
            s = tl.load(state + m[:, None] * DO + kk[None, :],
                        (m[:, None] < N) & (kk[None, :] < DO), 0)
            if ACT == 0:
                dz = d * (1.0 - s * s)
            else:
                sig = tl.sigmoid(s)
                dz = d * sig * (1.0 + s * (1.0 - sig))
            wt = tl.load(w + n[None, :] * DO + kk[:, None],
                         (n[None, :] < DI) & (kk[:, None] < DO), 0)
            acc = tl.dot(dz, wt, acc, input_precision="ieee")
        if RESIDUAL:
            acc += tl.load(delta + m[:, None] * DO + n[None, :],
                           (m[:, None] < N) & (n[None, :] < DI), 0)
        tl.store(out + m[:, None] * DI + n[None, :], acc,
                 (m[:, None] < N) & (n[None, :] < DI))
