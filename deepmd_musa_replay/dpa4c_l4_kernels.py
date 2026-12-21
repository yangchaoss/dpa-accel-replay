#!/usr/bin/env python3
"""L4 full-fused Triton-MUSA kernels for the DPA4C ``lmax=2`` grade family.

The kernels are width-generic over ``channels`` in ``{8, 32, 64}``
(``Nano``/``Mini``/``Neo``).  Every width the original ``Nano`` kernels
hard-coded is now a ``tl.constexpr`` argument derived from
:class:`deepmd_musa_replay.dpa4c_l4.Dpa4cL4Layout`, so the same kernel set
serves the whole family.  The angular structure (degrees ``0,1,2``, probe
ranks ``K1=4``/``K2=2``, the ``20``/``4`` bispectrum entries and the
``K1*K2`` quartic) is fixed; only the scalar/degree-1 channel widths, the
moment payload width, the readout feature width, the SwiGLU widths and the
fitting-net widths vary.

Architecture summary (zero Inductor compilation, pure IEEE FP32):
  Stage A (Forward + Exact Analytical Forces):
    - Static CSR (dst-sorted) & CSC (src-sorted) geometry precomputed once on CPU.
    - k1_step_and_pair_film    : step schedule fetch + active-pair OrderedPairFiLM
    - k2_edge_fwd_csr          : fused Bessel + SwiGLU radial MLP + d(rad)/dr + CSR moments
    - k3_readout_fwd           : atom-local InvariantReadout (moments -> features)
    - k4a/k4b/k4_fused         : fused 4-layer SiLU fitting_net fwd + 1st-order dE/d(d_feat)
    - k5_readout_bwd_1st       : atom-local 1st-order readout adjoints
    - k6a/k6_edge/k6b/k6c      : exact per-edge analytical forces + loss + G_F

  Stage B (Exact 2nd-Order Analytical Backward -> all trainable params in flat_g):
    - Built directly on top of Stage A via the Schwarz/JVP identity.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

try:  # pragma: no cover - exercised only on a host with a Triton/MUSA runtime
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU-only host (e.g. macOS without Triton)
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

if _TRITON_AVAILABLE:
    _SQRT2 = tl.constexpr(1.4142135623730951)
    _SQRT3 = tl.constexpr(1.7320508075688772)
    _INV_SQRT2 = tl.constexpr(0.7071067811865475)
    _INV_SQRT5 = tl.constexpr(0.4472135954999579)
    _INV_SQRT6 = tl.constexpr(0.4082482904638631)
    # Exact factor for -sqrt(12/35) * Tr(Q_a Q_b Q_c)
    _C222_SCALE = tl.constexpr(-math.sqrt(12.0 / 35.0))
else:  # plain floats so the module imports on a CPU-only host
    _SQRT2 = 1.4142135623730951
    _SQRT3 = 1.7320508075688772
    _INV_SQRT2 = 0.7071067811865475
    _INV_SQRT5 = 0.4472135954999579
    _INV_SQRT6 = 0.4082482904638631
    _C222_SCALE = -math.sqrt(12.0 / 35.0)


# ---------------------------------------------------------------------------
# Static CSR / CSC dataset packing (CPU, run once at startup)
# ---------------------------------------------------------------------------


def pack_l4_static_dataset(
    frames: list[dict[str, Any]],
    n_pad: int,
    e_pad: int,
    t2c_np: np.ndarray,
    u_types: int,
    rcut: float,
    ntypes: int,
    norm_exp: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pack all static frames into CSR/CSC GPU arrays with exact static geometry."""
    m = len(frames)
    all_atype = np.zeros((m, n_pad), dtype=np.int32)
    all_ctype = np.zeros((m, n_pad), dtype=np.int32)
    all_amask = np.zeros((m, n_pad), dtype=np.float32)
    all_row_ptr = np.zeros((m, n_pad + 1), dtype=np.int32)
    all_src_row_ptr = np.zeros((m, n_pad + 1), dtype=np.int32)
    all_div0 = np.full((m, n_pad), 0.5, dtype=np.float32)
    all_divp = np.full((m, n_pad), 0.5, dtype=np.float32)
    all_inv_div0 = np.full((m, n_pad), 2.0, dtype=np.float32)
    all_inv_divp = np.full((m, n_pad), 2.0, dtype=np.float32)
    all_f = np.zeros((m, n_pad, 3), dtype=np.float32)

    all_src = np.zeros((m, e_pad), dtype=np.int32)
    all_dst = np.zeros((m, e_pad), dtype=np.int32)
    all_cp = np.zeros((m, e_pad), dtype=np.int32)
    all_src_eidx = np.zeros((m, e_pad), dtype=np.int32)
    all_r = np.ones((m, e_pad), dtype=np.float32)
    all_inv_r = np.ones((m, e_pad), dtype=np.float32)
    all_ux = np.ones((m, e_pad), dtype=np.float32)
    all_uy = np.zeros((m, e_pad), dtype=np.float32)
    all_uz = np.zeros((m, e_pad), dtype=np.float32)
    all_chi = np.zeros((m, e_pad), dtype=np.float32)
    all_dchi = np.zeros((m, e_pad), dtype=np.float32)

    all_e = np.zeros((m,), dtype=np.float32)
    all_inv_ne = np.zeros((m,), dtype=np.float32)
    all_inv_n = np.zeros((m,), dtype=np.float32)
    all_inv_3n = np.zeros((m,), dtype=np.float32)
    all_fe = np.zeros((m,), dtype=np.float32)
    all_ff = np.zeros((m,), dtype=np.float32)

    eps2 = np.float32(1.0e-14)
    rcut_f = np.float32(rcut)
    inv_rcut = np.float32(1.0 / rcut)

    for fi, fr in enumerate(frames):
        n = int(fr["natoms"])
        at = fr["atype"].astype(np.int64, copy=False)
        all_atype[fi, :n] = at.astype(np.int32)
        all_ctype[fi, :n] = t2c_np[at].astype(np.int32)
        all_amask[fi, :n] = 1.0
        all_f[fi, :n, :] = fr["f_target"].astype(np.float32, copy=False)
        all_e[fi] = np.float32(fr["e_target_res"])
        all_inv_ne[fi] = np.float32(1.0 / float(n**norm_exp))
        all_inv_n[fi] = np.float32(1.0 / float(n))
        all_inv_3n[fi] = np.float32(1.0 / float(3 * n))
        all_fe[fi] = np.float32(fr["find_energy"])
        all_ff[fi] = np.float32(fr["find_force"])

        ei = fr["edge_index"]
        ev = fr["edge_vec"].astype(np.float32, copy=False)
        em = fr["edge_mask"].astype(np.bool_, copy=False)
        if ei.shape[1] == 0:
            continue
        src_raw = ei[0]
        dst_raw = ei[1]
        valid = em & (at[dst_raw] < ntypes) & (at[src_raw] < ntypes)
        if not np.any(valid):
            continue
        src_v = src_raw[valid]
        dst_v = dst_raw[valid]
        ev_v = ev[valid]

        # CSR sort by dst
        order = np.argsort(dst_v, kind="stable")
        src_s = src_v[order]
        dst_s = dst_v[order]
        ev_s = ev_v[order]
        ne = int(src_s.shape[0])
        assert ne <= e_pad, f"Frame {fi} has {ne} valid edges > e_pad={e_pad}"

        counts_dst = np.bincount(dst_s, minlength=n_pad)
        all_row_ptr[fi, 1:] = np.cumsum(counts_dst, dtype=np.int32)

        # CSC index for zero-atomic src force reduction
        src_order = np.argsort(src_s, kind="stable")
        counts_src = np.bincount(src_s, minlength=n_pad)
        all_src_row_ptr[fi, 1:] = np.cumsum(counts_src, dtype=np.int32)
        all_src_eidx[fi, :ne] = src_order.astype(np.int32)

        all_src[fi, :ne] = src_s.astype(np.int32)
        all_dst[fi, :ne] = dst_s.astype(np.int32)
        all_cp[fi, :ne] = (t2c_np[at[dst_s]] * u_types + t2c_np[at[src_s]]).astype(np.int32)

        # Exact FP32 geometry matching DescrptDPA4C
        r2 = np.sum(ev_s * ev_s, axis=-1, dtype=np.float32)
        r = np.sqrt(r2 + eps2).astype(np.float32)
        inv_r = (np.float32(1.0) / r).astype(np.float32)
        ux = (ev_s[:, 0] * inv_r).astype(np.float32)
        uy = (ev_s[:, 1] * inv_r).astype(np.float32)
        uz = (ev_s[:, 2] * inv_r).astype(np.float32)

        u_raw = (rcut_f - r) * inv_rcut
        in_cut = (u_raw > np.float32(0.0)) & (u_raw < np.float32(1.0))
        u = np.clip(u_raw, np.float32(0.0), np.float32(1.0))
        x = np.float32(1.0) - u
        poly = np.float32(1.0) + x * (
            np.float32(4.0) + x * (np.float32(10.0) + x * (np.float32(20.0) + x * np.float32(35.0)))
        )
        u2 = u * u
        chi = (u2 * u2 * poly).astype(np.float32)
        x2 = x * x
        dchi = np.where(
            in_cut, np.float32(-280.0) * inv_rcut * (x2 * x2) * (u2 * u), np.float32(0.0)
        ).astype(np.float32)

        all_r[fi, :ne] = r
        all_inv_r[fi, :ne] = inv_r
        all_ux[fi, :ne] = ux
        all_uy[fi, :ne] = uy
        all_uz[fi, :ne] = uz
        all_chi[fi, :ne] = chi
        all_dchi[fi, :ne] = dchi

        # Exact static divisors per atom
        chi2 = (chi * chi).astype(np.float32)
        chi4 = (chi2 * chi2).astype(np.float32)
        d0 = np.zeros((n_pad,), dtype=np.float32)
        dp = np.zeros((n_pad,), dtype=np.float32)
        np.add.at(d0, dst_s, chi2)
        np.add.at(dp, dst_s, chi4)
        div0 = np.sqrt(d0 + np.float32(0.25)).astype(np.float32)
        divp = np.sqrt(dp + np.float32(0.25)).astype(np.float32)
        all_div0[fi] = div0
        all_divp[fi] = divp
        all_inv_div0[fi] = (np.float32(1.0) / div0).astype(np.float32)
        all_inv_divp[fi] = (np.float32(1.0) / divp).astype(np.float32)

    return {
        "atype": torch.from_numpy(all_atype).to(device),
        "ctype": torch.from_numpy(all_ctype).to(device),
        "amask": torch.from_numpy(all_amask).to(device),
        "row_ptr": torch.from_numpy(all_row_ptr).to(device),
        "src_row_ptr": torch.from_numpy(all_src_row_ptr).to(device),
        "div0": torch.from_numpy(all_div0).to(device),
        "divp": torch.from_numpy(all_divp).to(device),
        "inv_div0": torch.from_numpy(all_inv_div0).to(device),
        "inv_divp": torch.from_numpy(all_inv_divp).to(device),
        "f": torch.from_numpy(all_f).to(device),
        "src": torch.from_numpy(all_src).to(device),
        "dst": torch.from_numpy(all_dst).to(device),
        "cp": torch.from_numpy(all_cp).to(device),
        "src_eidx": torch.from_numpy(all_src_eidx).to(device),
        "r": torch.from_numpy(all_r).to(device),
        "inv_r": torch.from_numpy(all_inv_r).to(device),
        "ux": torch.from_numpy(all_ux).to(device),
        "uy": torch.from_numpy(all_uy).to(device),
        "uz": torch.from_numpy(all_uz).to(device),
        "chi": torch.from_numpy(all_chi).to(device),
        "dchi": torch.from_numpy(all_dchi).to(device),
        "e": torch.from_numpy(all_e).to(device),
        "inv_ne": torch.from_numpy(all_inv_ne).to(device),
        "inv_n": torch.from_numpy(all_inv_n).to(device),
        "inv_3n": torch.from_numpy(all_inv_3n).to(device),
        "fe": torch.from_numpy(all_fe).to(device),
        "ff": torch.from_numpy(all_ff).to(device),
    }


# ---------------------------------------------------------------------------
# Stage A Kernels: Forward + Exact Analytical Forces
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Guarded kernel definitions (require a Triton/MUSA runtime)
# ---------------------------------------------------------------------------


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=("U",))
    def k1_step_and_pair_film(
        # Schedule & step state
        step_ptr,
        sched_fi_ptr,
        sched_lr_ptr,
        sched_bc1_ptr,
        sched_bc2_ptr,
        sched_pe_ptr,
        sched_pf_ptr,
        all_e_ptr,
        all_inv_ne_ptr,
        all_inv_n_ptr,
        all_inv_3n_ptr,
        all_fe_ptr,
        all_ff_ptr,
        out_fi_ptr,
        out_lr_ptr,
        out_bc1_ptr,
        out_bc2_ptr,
        out_pe_ptr,
        out_pf_ptr,
        out_e_ptr,
        out_inv_ne_ptr,
        out_inv_n_ptr,
        out_inv_3n_ptr,
        out_fe_ptr,
        out_ff_ptr,
        # Pair FiLM params & outputs
        tebd_ptr,  # (119, 8)
        uniq_ptr,  # (U,) int64
        pf_w0_ptr,  # (16, 96)
        pf_w1_ptr,  # (48, 16)
        out_act_tebd,  # (U_PAD, 8)
        out_scale,  # (P_PAD, 8)
        out_shift,  # (P_PAD, 8)
        out_pf_zin,  # (P_PAD, 16)
        out_pf_gate,  # (P_PAD, 48)
        out_pf_val,  # (P_PAD, 48)
        out_pf_th,  # (P_PAD, 16)
        # Optional zero-cost atomic target clearing (fused into k1 to eliminate k6b & k11a!)
        out_forces,  # (N_PAD, 3)
        out_gfreqs,  # (16,)
        out_gw0,  # (768,)
        out_gw1,  # (192,)
        N_PAD,
        U,
        P_PAD: tl.constexpr,
        ADVANCE_STEP: tl.constexpr,
        ZERO_ATOMIC_BUFS: tl.constexpr,
        C: tl.constexpr,
        PAIR_IN: tl.constexpr,
        PAIR_HID: tl.constexpr,
        PAIR_GATE: tl.constexpr,
        PG_PAD: tl.constexpr,
        N_RADIAL: tl.constexpr,
        RAD_GATE: tl.constexpr,
        RAD_HID: tl.constexpr,
        ZERO_RAD_BUFS: tl.constexpr = False,
    ):
        if ZERO_ATOMIC_BUFS or ZERO_RAD_BUFS:
            r128 = tl.arange(0, 128)
            z128 = tl.zeros((128,), dtype=tl.float32)
            if ZERO_ATOMIC_BUFS:
                n3 = N_PAD * 3
                for off in range(0, n3, 128):
                    idx = off + r128
                    tl.store(out_forces + idx, z128, mask=idx < n3)
            gw0 = N_RADIAL * RAD_GATE
            for off in tl.static_range(0, gw0, 128):
                idx = off + r128
                tl.store(out_gw0 + idx, z128, mask=idx < gw0)
            gw1 = RAD_HID * C
            for off in tl.static_range(0, gw1, 128):
                idx = off + r128
                tl.store(out_gw1 + idx, z128, mask=idx < gw1)
            tl.store(out_gfreqs + r128, z128, mask=r128 < N_RADIAL)

        if ADVANCE_STEP:
            s = tl.load(step_ptr)
            tl.store(step_ptr, s + 1)
            fi = tl.load(sched_fi_ptr + s)
            tl.store(out_fi_ptr, fi)
            tl.store(out_lr_ptr, tl.load(sched_lr_ptr + s))
            tl.store(out_bc1_ptr, tl.load(sched_bc1_ptr + s))
            tl.store(out_bc2_ptr, tl.load(sched_bc2_ptr + s))
            tl.store(out_pe_ptr, tl.load(sched_pe_ptr + s))
            tl.store(out_pf_ptr, tl.load(sched_pf_ptr + s))
            tl.store(out_e_ptr, tl.load(all_e_ptr + fi))
            tl.store(out_inv_ne_ptr, tl.load(all_inv_ne_ptr + fi))
            tl.store(out_inv_n_ptr, tl.load(all_inv_n_ptr + fi))
            tl.store(out_inv_3n_ptr, tl.load(all_inv_3n_ptr + fi))
            tl.store(out_fe_ptr, tl.load(all_fe_ptr + fi))
            tl.store(out_ff_ptr, tl.load(all_ff_ptr + fi))

        # Gather active type embeddings (U, 8)
        P = U * U
        rp = tl.arange(0, P_PAD)
        pm = rp < P
        a_idx = tl.where(pm, rp // U, 0)
        b_idx = tl.where(pm, rp % U, 0)
        orig_a = tl.load(uniq_ptr + a_idx)
        orig_b = tl.load(uniq_ptr + b_idx)

        # Also write compact active_tebd (U, C) for node readout
        rcC = tl.arange(0, C)
        ru = tl.arange(0, P_PAD)
        um = ru < U
        orig_u = tl.load(uniq_ptr + tl.where(um, ru, 0))
        t_u = tl.load(tebd_ptr + orig_u[:, None] * C + rcC[None, :], mask=um[:, None], other=0.0)
        tl.store(out_act_tebd + ru[:, None] * C + rcC[None, :], t_u, mask=um[:, None])

        # Build z_in (P_PAD, PAIR_IN) = [ta, tb]
        rcin = tl.arange(0, PAIR_IN)
        is_a = rcin < C
        c_mod = rcin & (C - 1)
        ta16 = tl.load(tebd_ptr + orig_a[:, None] * C + c_mod[None, :], mask=pm[:, None], other=0.0)
        tb16 = tl.load(tebd_ptr + orig_b[:, None] * C + c_mod[None, :], mask=pm[:, None], other=0.0)
        zin = tl.where(is_a[None, :], ta16, tb16)
        zin = tl.where(pm[:, None], zin, 0.0)
        tl.store(out_pf_zin + rp[:, None] * PAIR_IN + rcin[None, :], zin, mask=pm[:, None])

        # Layer 0: zin (P_PAD, PAIR_IN) @ pf_w0 (PAIR_IN, PAIR_GATE) -> gate/val (PAIR_HID each)
        rh = tl.arange(0, PG_PAD)
        hm = rh < PAIR_HID
        w0_g = tl.load(
            pf_w0_ptr + rcin[:, None] * PAIR_GATE + rh[None, :], mask=hm[None, :], other=0.0
        )
        w0_v = tl.load(
            pf_w0_ptr + rcin[:, None] * PAIR_GATE + (rh[None, :] + PAIR_HID),
            mask=hm[None, :],
            other=0.0,
        )
        gate = tl.dot(zin, w0_g, input_precision="ieee")
        val = tl.dot(zin, w0_v, input_precision="ieee")
        tl.store(
            out_pf_gate + rp[:, None] * PAIR_HID + rh[None, :], gate, mask=pm[:, None] & hm[None, :]
        )
        tl.store(
            out_pf_val + rp[:, None] * PAIR_HID + rh[None, :], val, mask=pm[:, None] & hm[None, :]
        )

        h = tl.where(hm[None, :], gate * tl.sigmoid(gate) * val, 0.0)
        w1 = tl.load(pf_w1_ptr + rh[:, None] * PAIR_IN + rcin[None, :], mask=hm[:, None], other=0.0)
        logits = 0.1 * tl.dot(h, w1, input_precision="ieee")
        th = 2.0 * tl.sigmoid(2.0 * logits) - 1.0  # Exact overflow-safe tanh(logits)
        tl.store(out_pf_th + rp[:, None] * PAIR_IN + rcin[None, :], th, mask=pm[:, None])

        # Store scale (cols 0..C-1) and shift (cols C..2C-1) directly from registers
        scale16 = 1.0 + th
        shift16 = (ta16 + tb16) + th
        tl.store(
            out_scale + rp[:, None] * C + rcin[None, :], scale16, mask=pm[:, None] & is_a[None, :]
        )
        tl.store(
            out_shift + rp[:, None] * C + (rcin[None, :] - C),
            shift16,
            mask=pm[:, None] & (~is_a[None, :]),
        )

    @triton.jit(do_not_specialize=("N_PAD", "E_PAD"))
    def k2_edge_fwd_csr(
        fi_ptr,
        all_row_ptr,  # (M, N_PAD + 1)
        all_inv_div0,  # (M, N_PAD)
        all_inv_divp,  # (M, N_PAD)
        all_cp,  # (M, E_PAD)
        all_r,  # (M, E_PAD)
        all_inv_r,  # (M, E_PAD)
        all_ux,  # (M, E_PAD)
        all_uy,  # (M, E_PAD)
        all_uz,  # (M, E_PAD)
        all_chi,  # (M, E_PAD)
        freqs_ptr,  # (16,)
        w0_ptr,  # (16, 48)
        w1_ptr,  # (24, 8)
        scale_ptr,  # (P_PAD, 8)
        shift_ptr,  # (P_PAD, 8)
        out_moments,  # (N_PAD, 40)
        out_buf_rad,  # (E_PAD, 8)
        out_buf_drad,  # (E_PAD, 8)
        N_PAD,
        E_PAD,
        BLOCK_E: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        MOMENT_W: tl.constexpr,
        N_RADIAL: tl.constexpr,
        RAD_HID: tl.constexpr,
        RAD_GATE: tl.constexpr,
        NR_PAD: tl.constexpr,
        RH_PAD: tl.constexpr,
        C_PAD: tl.constexpr,
    ):
        atom_i = tl.program_id(0)
        fi = tl.load(fi_ptr).to(tl.int64)
        rp_base = fi * (N_PAD + 1)
        n_base = fi * N_PAD
        e_base = fi * E_PAD

        e_start = tl.load(all_row_ptr + rp_base + atom_i)
        e_end = tl.load(all_row_ptr + rp_base + atom_i + 1)

        # Load tiny radial network weights ONCE per atom block (all fit in L1/regs!)
        rk = tl.arange(0, NR_PAD)
        rh = tl.arange(0, RH_PAD)
        hm = rh < RAD_HID
        rc = tl.arange(0, C_PAD)
        cm = rc < C

        freqs = tl.load(freqs_ptr + rk, mask=rk < N_RADIAL, other=0.0)
        w0_g = tl.load(w0_ptr + rk[:, None] * RAD_GATE + rh[None, :], mask=hm[None, :], other=0.0)
        w0_v = tl.load(
            w0_ptr + rk[:, None] * RAD_GATE + (rh[None, :] + RAD_HID), mask=hm[None, :], other=0.0
        )
        w1_p = tl.load(
            w1_ptr + rh[:, None] * C + rc[None, :], mask=hm[:, None] & cm[None, :], other=0.0
        )

        # Moment accumulator (16, C_PAD): row 0 = S0 (C cols); rows 1..3 = S1 (C1 cols);
        # rows 4..8 = S2 (C2 cols)
        acc_M = tl.zeros((16, C_PAD), dtype=tl.float32)

        re = tl.arange(0, BLOCK_E)
        row16 = tl.arange(0, 16)
        for e_off in range(e_start, e_end, BLOCK_E):
            e_idx = e_off + re
            em = e_idx < e_end
            g_e = e_base + tl.where(em, e_idx, 0)

            r = tl.load(all_r + g_e, mask=em, other=1.0)
            inv_r = tl.load(all_inv_r + g_e, mask=em, other=1.0)
            ux = tl.load(all_ux + g_e, mask=em, other=0.0)
            uy = tl.load(all_uy + g_e, mask=em, other=0.0)
            uz = tl.load(all_uz + g_e, mask=em, other=0.0)
            chi = tl.load(all_chi + g_e, mask=em, other=0.0)
            cp = tl.load(all_cp + g_e, mask=em, other=0)

            # Bessel radial basis + analytical drb/dr
            arg = r[:, None] * freqs[None, :]  # (BLOCK_E, NR_PAD)
            s_arg = tl.sin(arg)
            c_arg = tl.cos(arg)
            rb = s_arg * inv_r[:, None]
            drb = (freqs[None, :] * c_arg - rb) * inv_r[:, None]
            rb = tl.where(em[:, None], rb, 0.0)
            drb = tl.where(em[:, None], drb, 0.0)

            # 2-layer SwiGLU radial MLP + exact JVP drad/dr
            gate = tl.dot(rb, w0_g, input_precision="ieee")
            val = tl.dot(rb, w0_v, input_precision="ieee")
            dgate = tl.dot(drb, w0_g, input_precision="ieee")
            dval = tl.dot(drb, w0_v, input_precision="ieee")

            sg = tl.sigmoid(gate)
            silu_g = gate * sg
            dsilu_g = sg * (1.0 + gate * (1.0 - sg))
            h = tl.where(hm[None, :], silu_g * val, 0.0)
            dh = tl.where(hm[None, :], dsilu_g * dgate * val + silu_g * dval, 0.0)

            rad = tl.dot(h, w1_p, input_precision="ieee")  # (BLOCK_E, C_PAD), cols C.. are 0
            drad = tl.dot(dh, w1_p, input_precision="ieee")  # (BLOCK_E, C_PAD), cols C.. are 0

            # Cache (rad, drad) in L2 (only C cols per edge) for ultra-fast force pass
            tl.store(
                out_buf_rad + e_idx[:, None] * C + rc[None, :], rad, mask=em[:, None] & cm[None, :]
            )
            tl.store(
                out_buf_drad + e_idx[:, None] * C + rc[None, :],
                drad,
                mask=em[:, None] & cm[None, :],
            )

            # Gather ordered pair FiLM scale & shift (BLOCK_E, C_PAD)
            sc = tl.load(
                scale_ptr + cp[:, None] * C + rc[None, :], mask=em[:, None] & cm[None, :], other=0.0
            )
            sh = tl.load(
                shift_ptr + cp[:, None] * C + rc[None, :], mask=em[:, None] & cm[None, :], other=0.0
            )
            phi = (rad * sc + sh) * chi[:, None]
            phi = tl.where(em[:, None] & cm[None, :], phi, 0.0)

            # Build harmonic weighting matrix H (16, BLOCK_E):
            # row 0 = 1; rows 1..3 = chi * B1; rows 4..8 = chi * B2
            sqn = ux * ux + uy * uy + uz * uz
            b2_0 = _SQRT3 * ux * uy
            b2_1 = _SQRT3 * uy * uz
            b2_2 = 0.5 * (3.0 * uz * uz - sqn)
            b2_3 = _SQRT3 * ux * uz
            b2_4 = (0.5 * _SQRT3) * (ux * ux - uy * uy)

            r_col = row16[:, None]
            H = tl.where(r_col == 0, 1.0, 0.0)
            H = tl.where(r_col == 1, chi[None, :] * ux[None, :], H)
            H = tl.where(r_col == 2, chi[None, :] * uy[None, :], H)
            H = tl.where(r_col == 3, chi[None, :] * uz[None, :], H)
            H = tl.where(r_col == 4, chi[None, :] * b2_0[None, :], H)
            H = tl.where(r_col == 5, chi[None, :] * b2_1[None, :], H)
            H = tl.where(r_col == 6, chi[None, :] * b2_2[None, :], H)
            H = tl.where(r_col == 7, chi[None, :] * b2_3[None, :], H)
            H = tl.where(r_col == 8, chi[None, :] * b2_4[None, :], H)
            H = tl.where(em[None, :], H, 0.0)

            acc_M += tl.dot(H, phi, input_precision="ieee")

        # Normalize by exact static inv_div0 / inv_divp and store into moments (N_PAD, 40)
        inv_d0 = tl.load(all_inv_div0 + n_base + atom_i)
        inv_dp = tl.load(all_inv_divp + n_base + atom_i)
        scale_row = tl.where(row16 == 0, inv_d0, inv_dp)
        acc_M = acc_M * scale_row[:, None]

        # Store row 0 (scalar) cols 0..C-1
        m_base = out_moments + atom_i * MOMENT_W
        r_m = row16[:, None]
        c_m = rc[None, :]
        tl.store(m_base + r_m * 0 + c_m, acc_M, mask=(r_m == 0) & (c_m < C))
        # Store rows 1..3 (degree-1) cols 0..C1-1 at degree_offsets[1] + (r-1)*C1 + c
        off1 = C + (r_m - 1) * C1 + c_m
        tl.store(m_base + off1, acc_M, mask=(r_m >= 1) & (r_m <= 3) & (c_m < C1))
        # Store rows 4..8 (degree-2) cols 0..C2-1 at degree_offsets[2] + (r-4)*C2 + c
        off2 = C + 3 * C1 + (r_m - 4) * C2 + c_m
        tl.store(m_base + off2, acc_M, mask=(r_m >= 4) & (r_m <= 8) & (c_m < C2))

    @triton.jit(do_not_specialize=("N_PAD",))
    def k3_readout_fwd(
        fi_ptr,
        all_ctype,  # (M, N_PAD)
        all_div0,  # (M, N_PAD)
        all_divp,  # (M, N_PAD)
        moments_ptr,  # (N_PAD, MOMENT_W)
        act_tebd_ptr,  # (U_PAD, C)
        a1_ptr,  # (C1, C1)
        a2_ptr,  # (C2, C2)
        p2_ptr,  # (C2, K2)
        p1_ptr,  # (C1, K1)
        mean_ptr,  # (DIM_OUT,)
        inv_std_ptr,  # (DIM_OUT,)
        out_df,  # (N_PAD, DIM_OUT)
        N_PAD,
        BLOCK_N: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        MOMENT_W: tl.constexpr,
        DIM_OUT: tl.constexpr,
        HAS_P1: tl.constexpr,
        GRAM1_OFF: tl.constexpr,
        GRAM1_SIZE: tl.constexpr,
        GRAM2_OFF: tl.constexpr,
        GRAM2_SIZE: tl.constexpr,
        BISPEC_OFF: tl.constexpr,
        QUARTIC_OFF: tl.constexpr,
        DIV_OFF: tl.constexpr,
        TEBD_OFF: tl.constexpr,
        V_PAD: tl.constexpr,
        K_PAD: tl.constexpr,
    ):
        """32-wide SIMD atom-local InvariantReadout: moments + 2 div + C tebd -> DIM_OUT."""
        pid = tl.program_id(0)
        ri = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = ri < N_PAD
        fi = tl.load(fi_ptr).to(tl.int64)
        n_base = fi * N_PAD
        m_off = ri * MOMENT_W
        df_off = ri * DIM_OUT

        # --- 1. Scalar moments: cols 0..C-1 ---
        for c in tl.static_range(C):
            val = tl.load(moments_ptr + m_off + c, mask=nm, other=0.0)
            mu = tl.load(mean_ptr + c)
            isd = tl.load(inv_std_ptr + c)
            tl.store(out_df + df_off + c, (val - mu) * isd, mask=nm)

        # --- 2. Load degree-1 moments M1 (3, C1) and apply residual alignment V = M1 @ (I + A1) ---
        # V is carried as (BLOCK_N, V_PAD) tiles over the C1 aligned vectors.
        rd = tl.arange(0, V_PAD)
        dm = rd < C1
        vx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        vy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        vz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)

        for k in tl.static_range(C1):
            mx = tl.load(moments_ptr + m_off + C + 0 * C1 + k, mask=nm, other=0.0)
            my = tl.load(moments_ptr + m_off + C + 1 * C1 + k, mask=nm, other=0.0)
            mz = tl.load(moments_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)
            a1_row = tl.load(a1_ptr + k * C1 + rd, mask=dm, other=0.0)
            wrow = a1_row + tl.where(rd == k, 1.0, 0.0)
            vx += mx[:, None] * wrow[None, :]
            vy += my[:, None] * wrow[None, :]
            vz += mz[:, None] * wrow[None, :]

        # Degree-1 Gram over all C1 aligned vectors (upper triangle -> GRAM1_OFF..+GRAM1_SIZE)
        gi = 0
        for a in tl.static_range(C1):
            va_x = tl.sum(tl.where(rd == a, vx, 0.0), axis=1)
            va_y = tl.sum(tl.where(rd == a, vy, 0.0), axis=1)
            va_z = tl.sum(tl.where(rd == a, vz, 0.0), axis=1)
            for b in tl.static_range(a, C1):
                vb_x = tl.sum(tl.where(rd == b, vx, 0.0), axis=1)
                vb_y = tl.sum(tl.where(rd == b, vy, 0.0), axis=1)
                vb_z = tl.sum(tl.where(rd == b, vz, 0.0), axis=1)
                if a == b:
                    g1_ab = va_x * vb_x + va_y * vb_y + va_z * vb_z
                else:
                    g1_ab = _SQRT2 * (va_x * vb_x + va_y * vb_y + va_z * vb_z)
                off = GRAM1_OFF + gi
                tl.store(
                    out_df + df_off + off,
                    (g1_ab - tl.load(mean_ptr + off)) * tl.load(inv_std_ptr + off),
                    mask=nm,
                )
                gi += 1

        # --- 2b. Degree-1 probes (used for 112/quartic) ---
        # Probes are V @ P1 (C1 -> K1) when HAS_P1; else (C1 == K1) aligned vectors are the probes.
        rk = tl.arange(0, K_PAD)
        km = rk < K1
        if HAS_P1:
            prx = tl.zeros((BLOCK_N, K_PAD), dtype=tl.float32)
            pry = tl.zeros((BLOCK_N, K_PAD), dtype=tl.float32)
            prz = tl.zeros((BLOCK_N, K_PAD), dtype=tl.float32)
            for a in tl.static_range(C1):
                va_x = tl.sum(tl.where(rd == a, vx, 0.0), axis=1)
                va_y = tl.sum(tl.where(rd == a, vy, 0.0), axis=1)
                va_z = tl.sum(tl.where(rd == a, vz, 0.0), axis=1)
                p1_row = tl.load(p1_ptr + a * K1 + rk, mask=km, other=0.0)
                prx += va_x[:, None] * p1_row[None, :]
                pry += va_y[:, None] * p1_row[None, :]
                prz += va_z[:, None] * p1_row[None, :]
        else:
            prx = vx
            pry = vy
            prz = vz

        pr0x = tl.sum(tl.where(rk == 0, prx, 0.0), axis=1)
        pr0y = tl.sum(tl.where(rk == 0, pry, 0.0), axis=1)
        pr0z = tl.sum(tl.where(rk == 0, prz, 0.0), axis=1)
        pr1x = tl.sum(tl.where(rk == 1, prx, 0.0), axis=1)
        pr1y = tl.sum(tl.where(rk == 1, pry, 0.0), axis=1)
        pr1z = tl.sum(tl.where(rk == 1, prz, 0.0), axis=1)
        pr2x = tl.sum(tl.where(rk == 2, prx, 0.0), axis=1)
        pr2y = tl.sum(tl.where(rk == 2, pry, 0.0), axis=1)
        pr2z = tl.sum(tl.where(rk == 2, prz, 0.0), axis=1)
        pr3x = tl.sum(tl.where(rk == 3, prx, 0.0), axis=1)
        pr3y = tl.sum(tl.where(rk == 3, pry, 0.0), axis=1)
        pr3z = tl.sum(tl.where(rk == 3, prz, 0.0), axis=1)

        # --- 3. Degree-2 M2 (5, C2) -> T = M2 @ (I + A2), Gram2 (GRAM2_OFF..), probes P ---
        g2_00 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_01 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_02 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_03 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_11 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_12 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_13 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_22 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_23 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g2_33 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        p0_0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p0_1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p0_2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p0_3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p0_4 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_4 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        # Load P2 (C2, K2): K2 == 2
        p2_00 = tl.load(p2_ptr + 0)
        p2_01 = tl.load(p2_ptr + 1)
        p2_10 = tl.load(p2_ptr + 2)
        p2_11 = tl.load(p2_ptr + 3)
        p2_20 = tl.load(p2_ptr + 4)
        p2_21 = tl.load(p2_ptr + 5)
        p2_30 = tl.load(p2_ptr + 6)
        p2_31 = tl.load(p2_ptr + 7)

        for m_idx in tl.static_range(5):
            m0 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 0, mask=nm, other=0.0)
            m1 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 1, mask=nm, other=0.0)
            m2 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 2, mask=nm, other=0.0)
            m3 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 3, mask=nm, other=0.0)

            t0 = (
                m0 * (1.0 + tl.load(a2_ptr + 0))
                + m1 * tl.load(a2_ptr + 4)
                + m2 * tl.load(a2_ptr + 8)
                + m3 * tl.load(a2_ptr + 12)
            )
            t1 = (
                m0 * tl.load(a2_ptr + 1)
                + m1 * (1.0 + tl.load(a2_ptr + 5))
                + m2 * tl.load(a2_ptr + 9)
                + m3 * tl.load(a2_ptr + 13)
            )
            t2 = (
                m0 * tl.load(a2_ptr + 2)
                + m1 * tl.load(a2_ptr + 6)
                + m2 * (1.0 + tl.load(a2_ptr + 10))
                + m3 * tl.load(a2_ptr + 14)
            )
            t3 = (
                m0 * tl.load(a2_ptr + 3)
                + m1 * tl.load(a2_ptr + 7)
                + m2 * tl.load(a2_ptr + 11)
                + m3 * (1.0 + tl.load(a2_ptr + 15))
            )

            g2_00 += t0 * t0
            g2_01 += t0 * t1
            g2_02 += t0 * t2
            g2_03 += t0 * t3
            g2_11 += t1 * t1
            g2_12 += t1 * t2
            g2_13 += t1 * t3
            g2_22 += t2 * t2
            g2_23 += t2 * t3
            g2_33 += t3 * t3

            pb0 = t0 * p2_00 + t1 * p2_10 + t2 * p2_20 + t3 * p2_30
            pb1 = t0 * p2_01 + t1 * p2_11 + t2 * p2_21 + t3 * p2_31
            if m_idx == 0:
                p0_0 = pb0
                p1_0 = pb1
            elif m_idx == 1:
                p0_1 = pb0
                p1_1 = pb1
            elif m_idx == 2:
                p0_2 = pb0
                p1_2 = pb1
            elif m_idx == 3:
                p0_3 = pb0
                p1_3 = pb1
            else:
                p0_4 = pb0
                p1_4 = pb1

        tl.store(
            out_df + df_off + GRAM2_OFF + 0,
            (g2_00 - tl.load(mean_ptr + GRAM2_OFF + 0)) * tl.load(inv_std_ptr + GRAM2_OFF + 0),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 1,
            (_SQRT2 * g2_01 - tl.load(mean_ptr + GRAM2_OFF + 1))
            * tl.load(inv_std_ptr + GRAM2_OFF + 1),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 2,
            (_SQRT2 * g2_02 - tl.load(mean_ptr + GRAM2_OFF + 2))
            * tl.load(inv_std_ptr + GRAM2_OFF + 2),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 3,
            (_SQRT2 * g2_03 - tl.load(mean_ptr + GRAM2_OFF + 3))
            * tl.load(inv_std_ptr + GRAM2_OFF + 3),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 4,
            (g2_11 - tl.load(mean_ptr + GRAM2_OFF + 4)) * tl.load(inv_std_ptr + GRAM2_OFF + 4),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 5,
            (_SQRT2 * g2_12 - tl.load(mean_ptr + GRAM2_OFF + 5))
            * tl.load(inv_std_ptr + GRAM2_OFF + 5),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 6,
            (_SQRT2 * g2_13 - tl.load(mean_ptr + GRAM2_OFF + 6))
            * tl.load(inv_std_ptr + GRAM2_OFF + 6),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 7,
            (g2_22 - tl.load(mean_ptr + GRAM2_OFF + 7)) * tl.load(inv_std_ptr + GRAM2_OFF + 7),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 8,
            (_SQRT2 * g2_23 - tl.load(mean_ptr + GRAM2_OFF + 8))
            * tl.load(inv_std_ptr + GRAM2_OFF + 8),
            mask=nm,
        )
        tl.store(
            out_df + df_off + GRAM2_OFF + 9,
            (g2_33 - tl.load(mean_ptr + GRAM2_OFF + 9)) * tl.load(inv_std_ptr + GRAM2_OFF + 9),
            mask=nm,
        )

        # --- 4. Convert P0, P1 -> 3x3 STF matrices Q0, Q1 ---
        q0_xy = p0_0 * _INV_SQRT2
        q0_yz = p0_1 * _INV_SQRT2
        q0_xz = p0_3 * _INV_SQRT2
        q0_xx = -p0_2 * _INV_SQRT6 + p0_4 * _INV_SQRT2
        q0_yy = -p0_2 * _INV_SQRT6 - p0_4 * _INV_SQRT2
        q0_zz = 2.0 * p0_2 * _INV_SQRT6

        q1_xy = p1_0 * _INV_SQRT2
        q1_yz = p1_1 * _INV_SQRT2
        q1_xz = p1_3 * _INV_SQRT2
        q1_xx = -p1_2 * _INV_SQRT6 + p1_4 * _INV_SQRT2
        q1_yy = -p1_2 * _INV_SQRT6 - p1_4 * _INV_SQRT2
        q1_zz = 2.0 * p1_2 * _INV_SQRT6

        # --- 5. u[b, a] = Q_b @ pr_a -> B112 (BISPEC_OFF..) + Quartic (QUARTIC_OFF..) ---
        # Probe b=0
        u00x = q0_xx * pr0x + q0_xy * pr0y + q0_xz * pr0z
        u00y = q0_xy * pr0x + q0_yy * pr0y + q0_yz * pr0z
        u00z = q0_xz * pr0x + q0_yz * pr0y + q0_zz * pr0z

        u01x = q0_xx * pr1x + q0_xy * pr1y + q0_xz * pr1z
        u01y = q0_xy * pr1x + q0_yy * pr1y + q0_yz * pr1z
        u01z = q0_xz * pr1x + q0_yz * pr1y + q0_zz * pr1z

        u02x = q0_xx * pr2x + q0_xy * pr2y + q0_xz * pr2z
        u02y = q0_xy * pr2x + q0_yy * pr2y + q0_yz * pr2z
        u02z = q0_xz * pr2x + q0_yz * pr2y + q0_zz * pr2z

        u03x = q0_xx * pr3x + q0_xy * pr3y + q0_xz * pr3z
        u03y = q0_xy * pr3x + q0_yy * pr3y + q0_yz * pr3z
        u03z = q0_xz * pr3x + q0_yz * pr3y + q0_zz * pr3z

        # Probe b=1
        u10x = q1_xx * pr0x + q1_xy * pr0y + q1_xz * pr0z
        u10y = q1_xy * pr0x + q1_yy * pr0y + q1_yz * pr0z
        u10z = q1_xz * pr0x + q1_yz * pr0y + q1_zz * pr0z

        u11x = q1_xx * pr1x + q1_xy * pr1y + q1_xz * pr1z
        u11y = q1_xy * pr1x + q1_yy * pr1y + q1_yz * pr1z
        u11z = q1_xz * pr1x + q1_yz * pr1y + q1_zz * pr1z

        u12x = q1_xx * pr2x + q1_xy * pr2y + q1_xz * pr2z
        u12y = q1_xy * pr2x + q1_yy * pr2y + q1_yz * pr2z
        u12z = q1_xz * pr2x + q1_yz * pr2y + q1_zz * pr2z

        u13x = q1_xx * pr3x + q1_xy * pr3y + q1_xz * pr3z
        u13y = q1_xy * pr3x + q1_yy * pr3y + q1_yz * pr3z
        u13z = q1_xz * pr3x + q1_yz * pr3y + q1_zz * pr3z

        # B112 probe order: (0,0,0),(0,0,1), (0,1,0),(0,1,1), (0,2,0),(0,2,1), (0,3,0),(0,3,1),
        #                   (1,1,0),(1,1,1), (1,2,0),(1,2,1), (1,3,0),(1,3,1),
        #                   (2,2,0),(2,2,1), (2,3,0),(2,3,1), (3,3,0),(3,3,1)
        c_diag = -_INV_SQRT5
        c_off = -_INV_SQRT5 * _SQRT2

        tl.store(
            out_df + df_off + BISPEC_OFF + 0,
            (
                c_diag * (pr0x * u00x + pr0y * u00y + pr0z * u00z)
                - tl.load(mean_ptr + BISPEC_OFF + 0)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 0),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 1,
            (
                c_diag * (pr0x * u10x + pr0y * u10y + pr0z * u10z)
                - tl.load(mean_ptr + BISPEC_OFF + 1)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 1),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 2,
            (c_off * (pr0x * u01x + pr0y * u01y + pr0z * u01z) - tl.load(mean_ptr + BISPEC_OFF + 2))
            * tl.load(inv_std_ptr + BISPEC_OFF + 2),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 3,
            (c_off * (pr0x * u11x + pr0y * u11y + pr0z * u11z) - tl.load(mean_ptr + BISPEC_OFF + 3))
            * tl.load(inv_std_ptr + BISPEC_OFF + 3),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 4,
            (c_off * (pr0x * u02x + pr0y * u02y + pr0z * u02z) - tl.load(mean_ptr + BISPEC_OFF + 4))
            * tl.load(inv_std_ptr + BISPEC_OFF + 4),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 5,
            (c_off * (pr0x * u12x + pr0y * u12y + pr0z * u12z) - tl.load(mean_ptr + BISPEC_OFF + 5))
            * tl.load(inv_std_ptr + BISPEC_OFF + 5),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 6,
            (c_off * (pr0x * u03x + pr0y * u03y + pr0z * u03z) - tl.load(mean_ptr + BISPEC_OFF + 6))
            * tl.load(inv_std_ptr + BISPEC_OFF + 6),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 7,
            (c_off * (pr0x * u13x + pr0y * u13y + pr0z * u13z) - tl.load(mean_ptr + BISPEC_OFF + 7))
            * tl.load(inv_std_ptr + BISPEC_OFF + 7),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 8,
            (
                c_diag * (pr1x * u01x + pr1y * u01y + pr1z * u01z)
                - tl.load(mean_ptr + BISPEC_OFF + 8)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 8),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 9,
            (
                c_diag * (pr1x * u11x + pr1y * u11y + pr1z * u11z)
                - tl.load(mean_ptr + BISPEC_OFF + 9)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 9),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 10,
            (
                c_off * (pr1x * u02x + pr1y * u02y + pr1z * u02z)
                - tl.load(mean_ptr + BISPEC_OFF + 10)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 10),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 11,
            (
                c_off * (pr1x * u12x + pr1y * u12y + pr1z * u12z)
                - tl.load(mean_ptr + BISPEC_OFF + 11)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 11),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 12,
            (
                c_off * (pr1x * u03x + pr1y * u03y + pr1z * u03z)
                - tl.load(mean_ptr + BISPEC_OFF + 12)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 12),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 13,
            (
                c_off * (pr1x * u13x + pr1y * u13y + pr1z * u13z)
                - tl.load(mean_ptr + BISPEC_OFF + 13)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 13),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 14,
            (
                c_diag * (pr2x * u02x + pr2y * u02y + pr2z * u02z)
                - tl.load(mean_ptr + BISPEC_OFF + 14)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 14),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 15,
            (
                c_diag * (pr2x * u12x + pr2y * u12y + pr2z * u12z)
                - tl.load(mean_ptr + BISPEC_OFF + 15)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 15),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 16,
            (
                c_off * (pr2x * u03x + pr2y * u03y + pr2z * u03z)
                - tl.load(mean_ptr + BISPEC_OFF + 16)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 16),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 17,
            (
                c_off * (pr2x * u13x + pr2y * u13y + pr2z * u13z)
                - tl.load(mean_ptr + BISPEC_OFF + 17)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 17),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 18,
            (
                c_diag * (pr3x * u03x + pr3y * u03y + pr3z * u03z)
                - tl.load(mean_ptr + BISPEC_OFF + 18)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 18),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 19,
            (
                c_diag * (pr3x * u13x + pr3y * u13y + pr3z * u13z)
                - tl.load(mean_ptr + BISPEC_OFF + 19)
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 19),
            mask=nm,
        )

        # --- 6. B222 (BISPEC_OFF+20..+23): closed-form -sqrt(12/35) * Tr(Q_a Q_b Q_c) ---
        # S00 = Q0 @ Q0 (symmetric 3x3), S11 = Q1 @ Q1 (symmetric 3x3)
        s00_xx = q0_xx * q0_xx + q0_xy * q0_xy + q0_xz * q0_xz
        s00_yy = q0_xy * q0_xy + q0_yy * q0_yy + q0_yz * q0_yz
        s00_zz = q0_xz * q0_xz + q0_yz * q0_yz + q0_zz * q0_zz
        s00_xy = q0_xx * q0_xy + q0_xy * q0_yy + q0_xz * q0_yz
        s00_xz = q0_xx * q0_xz + q0_xy * q0_yz + q0_xz * q0_zz
        s00_yz = q0_xy * q0_xz + q0_yy * q0_yz + q0_yz * q0_zz

        s11_xx = q1_xx * q1_xx + q1_xy * q1_xy + q1_xz * q1_xz
        s11_yy = q1_xy * q1_xy + q1_yy * q1_yy + q1_yz * q1_yz
        s11_zz = q1_xz * q1_xz + q1_yz * q1_yz + q1_zz * q1_zz
        s11_xy = q1_xx * q1_xy + q1_xy * q1_yy + q1_xz * q1_yz
        s11_xz = q1_xx * q1_xz + q1_xy * q1_yz + q1_xz * q1_zz
        s11_yz = q1_xy * q1_xz + q1_yy * q1_yz + q1_yz * q1_zz

        tr000 = (
            s00_xx * q0_xx
            + s00_yy * q0_yy
            + s00_zz * q0_zz
            + 2.0 * (s00_xy * q0_xy + s00_xz * q0_xz + s00_yz * q0_yz)
        )
        tr001 = (
            s00_xx * q1_xx
            + s00_yy * q1_yy
            + s00_zz * q1_zz
            + 2.0 * (s00_xy * q1_xy + s00_xz * q1_xz + s00_yz * q1_yz)
        )
        tr011 = (
            s11_xx * q0_xx
            + s11_yy * q0_yy
            + s11_zz * q0_zz
            + 2.0 * (s11_xy * q0_xy + s11_xz * q0_xz + s11_yz * q0_yz)
        )
        tr111 = (
            s11_xx * q1_xx
            + s11_yy * q1_yy
            + s11_zz * q1_zz
            + 2.0 * (s11_xy * q1_xy + s11_xz * q1_xz + s11_yz * q1_yz)
        )

        c222_1 = _C222_SCALE
        c222_3 = _C222_SCALE * _SQRT3
        tl.store(
            out_df + df_off + BISPEC_OFF + 20,
            (c222_1 * tr000 - tl.load(mean_ptr + BISPEC_OFF + 20))
            * tl.load(inv_std_ptr + BISPEC_OFF + 20),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 21,
            (c222_3 * tr001 - tl.load(mean_ptr + BISPEC_OFF + 21))
            * tl.load(inv_std_ptr + BISPEC_OFF + 21),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 22,
            (c222_3 * tr011 - tl.load(mean_ptr + BISPEC_OFF + 22))
            * tl.load(inv_std_ptr + BISPEC_OFF + 22),
            mask=nm,
        )
        tl.store(
            out_df + df_off + BISPEC_OFF + 23,
            (c222_1 * tr111 - tl.load(mean_ptr + BISPEC_OFF + 23))
            * tl.load(inv_std_ptr + BISPEC_OFF + 23),
            mask=nm,
        )

        # --- 7. Quartic (QUARTIC_OFF..): |u[b, a]|^2 ---
        tl.store(
            out_df + df_off + QUARTIC_OFF + 0,
            (u00x * u00x + u00y * u00y + u00z * u00z - tl.load(mean_ptr + QUARTIC_OFF + 0))
            * tl.load(inv_std_ptr + QUARTIC_OFF + 0),
            mask=nm,
        )
        tl.store(
            out_df + df_off + QUARTIC_OFF + 1,
            (u01x * u01x + u01y * u01y + u01z * u01z - tl.load(mean_ptr + QUARTIC_OFF + 1))
            * tl.load(inv_std_ptr + QUARTIC_OFF + 1),
            mask=nm,
        )
        tl.store(
            out_df + df_off + QUARTIC_OFF + 2,
            (u02x * u02x + u02y * u02y + u02z * u02z - tl.load(mean_ptr + QUARTIC_OFF + 2))
            * tl.load(inv_std_ptr + QUARTIC_OFF + 2),
            mask=nm,
        )
        tl.store(
            out_df + df_off + QUARTIC_OFF + 3,
            (u03x * u03x + u03y * u03y + u03z * u03z - tl.load(mean_ptr + QUARTIC_OFF + 3))
            * tl.load(inv_std_ptr + QUARTIC_OFF + 3),
            mask=nm,
        )
        tl.store(
            out_df + df_off + QUARTIC_OFF + 4,
            (u10x * u10x + u10y * u10y + u10z * u10z - tl.load(mean_ptr + QUARTIC_OFF + 4))
            * tl.load(inv_std_ptr + QUARTIC_OFF + 4),
            mask=nm,
        )
        tl.store(
            out_df + df_off + QUARTIC_OFF + 5,
            (u11x * u11x + u11y * u11y + u11z * u11z - tl.load(mean_ptr + QUARTIC_OFF + 5))
            * tl.load(inv_std_ptr + QUARTIC_OFF + 5),
            mask=nm,
        )
        tl.store(
            out_df + df_off + QUARTIC_OFF + 6,
            (u12x * u12x + u12y * u12y + u12z * u12z - tl.load(mean_ptr + QUARTIC_OFF + 6))
            * tl.load(inv_std_ptr + QUARTIC_OFF + 6),
            mask=nm,
        )
        tl.store(
            out_df + df_off + QUARTIC_OFF + 7,
            (u13x * u13x + u13y * u13y + u13z * u13z - tl.load(mean_ptr + QUARTIC_OFF + 7))
            * tl.load(inv_std_ptr + QUARTIC_OFF + 7),
            mask=nm,
        )

        # --- 8. Divisors (DIV_OFF..+1) + Center Type Embedding (TEBD_OFF..+C-1) ---
        d0 = tl.load(all_div0 + n_base + ri, mask=nm, other=0.5)
        dp = tl.load(all_divp + n_base + ri, mask=nm, other=0.5)
        tl.store(
            out_df + df_off + DIV_OFF,
            (d0 - tl.load(mean_ptr + DIV_OFF)) * tl.load(inv_std_ptr + DIV_OFF),
            mask=nm,
        )
        tl.store(
            out_df + df_off + DIV_OFF + 1,
            (dp - tl.load(mean_ptr + DIV_OFF + 1)) * tl.load(inv_std_ptr + DIV_OFF + 1),
            mask=nm,
        )

        ct = tl.load(all_ctype + n_base + ri, mask=nm, other=0)
        for c in tl.static_range(C):
            tv = tl.load(act_tebd_ptr + ct * C + c, mask=nm, other=0.0)
            tl.store(
                out_df + df_off + TEBD_OFF + c,
                (tv - tl.load(mean_ptr + TEBD_OFF + c)) * tl.load(inv_std_ptr + TEBD_OFF + c),
                mask=nm,
            )

    @triton.jit(do_not_specialize=("N_PAD",))
    def k4a_fit_fwd(
        fi_ptr,
        all_amask,  # (M, N_PAD)
        df_ptr,  # (N_PAD, DIM_OUT)
        w0_ptr,
        b0_ptr,  # (DIM_OUT, N0), (N0,)
        w1_ptr,
        b1_ptr,  # (N0, N1), (N1,)
        w2_ptr,
        b2_ptr,  # (N1, N2), (N2,)
        w3_ptr,
        b3_ptr,  # (N2, 1),  (1,)
        out_atom_e,  # (N_PAD,)
        out_z1,
        out_z2,
        out_z3,  # (N_PAD, N0/N1/N2)
        out_h1,
        out_h2,
        out_h3,  # (N_PAD, N0/N1/N2)
        N_PAD,
        BLOCK_N: tl.constexpr,
        DIM_OUT: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        N2: tl.constexpr,
    ):
        """Zero-spill FMA forward of 4-layer resnet SiLU fitting_net [DIM_OUT->N0->N1->N2->1]."""
        pid = tl.program_id(0)
        rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = rn < N_PAD
        fi = tl.load(fi_ptr).to(tl.int64)
        amask = tl.load(all_amask + fi * N_PAD + rn, mask=nm, other=0.0)
        r32 = tl.arange(0, 32)

        # Layer 0: x0 (BLOCK_N, DIM_OUT) -> z1, h1  (input tiles over DIM_OUT, output over N0)
        for jt in tl.static_range(0, N0, 32):
            z = tl.broadcast_to(
                tl.load(b0_ptr + jt + r32, mask=(jt + r32) < N0, other=0.0)[None, :], (BLOCK_N, 32)
            )
            for kt in tl.static_range(0, DIM_OUT, 32):
                x_t = tl.load(
                    df_ptr + rn[:, None] * DIM_OUT + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < DIM_OUT),
                    other=0.0,
                )
                w_t = tl.load(
                    w0_ptr + (kt + r32[:, None]) * N0 + (jt + r32[None, :]),
                    mask=((kt + r32[:, None]) < DIM_OUT) & ((jt + r32[None, :]) < N0),
                    other=0.0,
                )
                z = tl.dot(x_t, w_t, acc=z, input_precision="ieee")
            tl.store(
                out_z1 + rn[:, None] * N0 + (jt + r32[None, :]),
                z,
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
            )
            h1 = z * tl.sigmoid(z)
            tl.store(
                out_h1 + rn[:, None] * N0 + (jt + r32[None, :]),
                h1,
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
            )

        # Layer 1: h1 -> z2, h2 = silu(z2) + h1  (input tiles over N0, output over N1)
        for jt in tl.static_range(0, N1, 32):
            z = tl.broadcast_to(
                tl.load(b1_ptr + jt + r32, mask=(jt + r32) < N1, other=0.0)[None, :], (BLOCK_N, 32)
            )
            for kt in tl.static_range(0, N0, 32):
                h_t = tl.load(
                    out_h1 + rn[:, None] * N0 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N0),
                    other=0.0,
                )
                w_t = tl.load(
                    w1_ptr + (kt + r32[:, None]) * N1 + (jt + r32[None, :]),
                    mask=((kt + r32[:, None]) < N0) & ((jt + r32[None, :]) < N1),
                    other=0.0,
                )
                z = tl.dot(h_t, w_t, acc=z, input_precision="ieee")
            tl.store(
                out_z2 + rn[:, None] * N1 + (jt + r32[None, :]),
                z,
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
            )
            h1_t = tl.load(
                out_h1 + rn[:, None] * N0 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
                other=0.0,
            )
            h2 = z * tl.sigmoid(z) + h1_t
            tl.store(
                out_h2 + rn[:, None] * N1 + (jt + r32[None, :]),
                h2,
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
            )

        # Layer 2 + Layer 3 fused (no need to keep h3 tiles all live at once!)
        ae = tl.zeros((BLOCK_N,), dtype=tl.float32) + tl.load(b3_ptr)

        for jt in tl.static_range(0, N2, 32):
            z = tl.broadcast_to(
                tl.load(b2_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)[None, :], (BLOCK_N, 32)
            )
            for kt in tl.static_range(0, N1, 32):
                h_t = tl.load(
                    out_h2 + rn[:, None] * N1 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N1),
                    other=0.0,
                )
                w_t = tl.load(
                    w2_ptr + (kt + r32[:, None]) * N2 + (jt + r32[None, :]),
                    mask=((kt + r32[:, None]) < N1) & ((jt + r32[None, :]) < N2),
                    other=0.0,
                )
                z = tl.dot(h_t, w_t, acc=z, input_precision="ieee")
            tl.store(
                out_z3 + rn[:, None] * N2 + (jt + r32[None, :]),
                z,
                mask=nm[:, None] & ((jt + r32[None, :]) < N2),
            )
            h2_t = tl.load(
                out_h2 + rn[:, None] * N1 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
                other=0.0,
            )
            h3 = z * tl.sigmoid(z) + h2_t
            tl.store(
                out_h3 + rn[:, None] * N2 + (jt + r32[None, :]),
                h3,
                mask=nm[:, None] & ((jt + r32[None, :]) < N2),
            )
            w3_t = tl.load(w3_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)
            ae += tl.sum(h3 * w3_t[None, :], axis=1)

        tl.store(out_atom_e + rn, ae * amask, mask=nm)

    @triton.jit(do_not_specialize=("N_PAD",))
    def k4b_fit_bwd_df(
        fi_ptr,
        all_amask,  # (M, N_PAD)
        z1_ptr,
        z2_ptr,
        z3_ptr,  # (N_PAD, N0/N1/N2)
        w0_ptr,
        w1_ptr,
        w2_ptr,
        w3_ptr,
        out_g_df,  # (N_PAD, DIM_OUT)
        out_gz1,
        out_gz2,
        out_gz3,  # (N_PAD, N0/N1/N2)
        N_PAD,
        BLOCK_N: tl.constexpr,
        DIM_OUT: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        N2: tl.constexpr,
    ):
        """Zero-spill FMA 1st-order backward of fitting_net -> dE/d(d_feat) and saved gz1..3."""
        pid = tl.program_id(0)
        rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = rn < N_PAD
        fi = tl.load(fi_ptr).to(tl.int64)
        amask = tl.load(all_amask + fi * N_PAD + rn, mask=nm, other=0.0)
        r32 = tl.arange(0, 32)

        # Layer 3 -> gh3, gz3
        for jt in tl.static_range(0, N2, 32):
            w3_t = tl.load(w3_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)
            gh3_t = amask[:, None] * w3_t[None, :]
            z = tl.load(
                z3_ptr + rn[:, None] * N2 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N2),
                other=0.0,
            )
            s = tl.sigmoid(z)
            gz3_t = gh3_t * (s * (1.0 + z * (1.0 - s)))
            tl.store(
                out_gz3 + rn[:, None] * N2 + (jt + r32[None, :]),
                gz3_t,
                mask=nm[:, None] & ((jt + r32[None, :]) < N2),
            )

        # Layer 2 -> gh2 = gh3 + gz3 @ W2^T, gz2
        for jt in tl.static_range(0, N1, 32):
            w3_t = tl.load(w3_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)
            gh2_t = amask[:, None] * w3_t[None, :]
            for kt in tl.static_range(0, N2, 32):
                gz3_t = tl.load(
                    out_gz3 + rn[:, None] * N2 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N2),
                    other=0.0,
                )
                w_t = tl.load(
                    w2_ptr + (jt + r32[None, :]) * N2 + (kt + r32[:, None]),
                    mask=((jt + r32[None, :]) < N1) & ((kt + r32[:, None]) < N2),
                    other=0.0,
                )
                gh2_t = tl.dot(gz3_t, w_t, acc=gh2_t, input_precision="ieee")
            z = tl.load(
                z2_ptr + rn[:, None] * N1 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
                other=0.0,
            )
            s = tl.sigmoid(z)
            gz2_t = gh2_t * (s * (1.0 + z * (1.0 - s)))
            tl.store(
                out_gz2 + rn[:, None] * N1 + (jt + r32[None, :]),
                gz2_t,
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
            )

        # Layer 1 -> gh1 = gh2 + gz2 @ W1^T, gz1  (gh2 recomputed from gh3 + gz3 @ W2^T)
        for jt in tl.static_range(0, N0, 32):
            w3_t = tl.load(w3_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)
            gh1_t = amask[:, None] * w3_t[None, :]
            for kt in tl.static_range(0, N2, 32):
                gz3_t = tl.load(
                    out_gz3 + rn[:, None] * N2 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N2),
                    other=0.0,
                )
                w_t = tl.load(
                    w2_ptr + (jt + r32[None, :]) * N2 + (kt + r32[:, None]),
                    mask=((jt + r32[None, :]) < N1) & ((kt + r32[:, None]) < N2),
                    other=0.0,
                )
                gh1_t = tl.dot(gz3_t, w_t, acc=gh1_t, input_precision="ieee")
            for kt in tl.static_range(0, N1, 32):
                gz2_t = tl.load(
                    out_gz2 + rn[:, None] * N1 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N1),
                    other=0.0,
                )
                w_t = tl.load(
                    w1_ptr + (jt + r32[None, :]) * N1 + (kt + r32[:, None]),
                    mask=((jt + r32[None, :]) < N0) & ((kt + r32[:, None]) < N1),
                    other=0.0,
                )
                gh1_t = tl.dot(gz2_t, w_t, acc=gh1_t, input_precision="ieee")
            z = tl.load(
                z1_ptr + rn[:, None] * N0 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
                other=0.0,
            )
            s = tl.sigmoid(z)
            gz1_t = gh1_t * (s * (1.0 + z * (1.0 - s)))
            tl.store(
                out_gz1 + rn[:, None] * N0 + (jt + r32[None, :]),
                gz1_t,
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
            )

        # Layer 0 -> g_df = gz1 @ W0^T
        for jt in tl.static_range(0, DIM_OUT, 32):
            g = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for kt in tl.static_range(0, N0, 32):
                gz1_t = tl.load(
                    out_gz1 + rn[:, None] * N0 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N0),
                    other=0.0,
                )
                w_t = tl.load(
                    w0_ptr + (jt + r32[None, :]) * N0 + (kt + r32[:, None]),
                    mask=((jt + r32[None, :]) < DIM_OUT) & ((kt + r32[:, None]) < N0),
                    other=0.0,
                )
                g = tl.dot(gz1_t, w_t, acc=g, input_precision="ieee")
            tl.store(
                out_g_df + rn[:, None] * DIM_OUT + (jt + r32[None, :]),
                g,
                mask=nm[:, None] & ((jt + r32[None, :]) < DIM_OUT),
            )

    @triton.jit(do_not_specialize=("N_PAD",))
    def k4_fit_fwd_bwd_fused(
        fi_ptr,
        all_amask,
        df_ptr,
        w0_ptr,
        b0_ptr,
        w1_ptr,
        b1_ptr,
        w2_ptr,
        b2_ptr,
        w3_ptr,
        b3_ptr,
        out_atom_e,
        out_z1,
        out_z2,
        out_z3,
        out_h1,
        out_h2,
        out_h3,
        out_g_df,
        out_gz1,
        out_gz2,
        out_gz3,
        N_PAD,
        BLOCK_N: tl.constexpr,
        DIM_OUT: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        N2: tl.constexpr,
    ):
        """Fused fitting_net forward + 1st-order backward (eliminates 1 barrier + z3 reload)."""
        pid = tl.program_id(0)
        rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = rn < N_PAD
        fi = tl.load(fi_ptr).to(tl.int64)
        amask = tl.load(all_amask + fi * N_PAD + rn, mask=nm, other=0.0)
        r32 = tl.arange(0, 32)

        # Layer 0 fwd
        for jt in tl.static_range(0, N0, 32):
            z = tl.broadcast_to(
                tl.load(b0_ptr + jt + r32, mask=(jt + r32) < N0, other=0.0)[None, :], (BLOCK_N, 32)
            )
            for kt in tl.static_range(0, DIM_OUT, 32):
                x_t = tl.load(
                    df_ptr + rn[:, None] * DIM_OUT + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < DIM_OUT),
                    other=0.0,
                )
                w_t = tl.load(
                    w0_ptr + (kt + r32[:, None]) * N0 + (jt + r32[None, :]),
                    mask=((kt + r32[:, None]) < DIM_OUT) & ((jt + r32[None, :]) < N0),
                    other=0.0,
                )
                z = tl.dot(x_t, w_t, acc=z, input_precision="ieee")
            tl.store(
                out_z1 + rn[:, None] * N0 + (jt + r32[None, :]),
                z,
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
            )
            h1 = z * tl.sigmoid(z)
            tl.store(
                out_h1 + rn[:, None] * N0 + (jt + r32[None, :]),
                h1,
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
            )

        # Layer 1 fwd
        for jt in tl.static_range(0, N1, 32):
            z = tl.broadcast_to(
                tl.load(b1_ptr + jt + r32, mask=(jt + r32) < N1, other=0.0)[None, :], (BLOCK_N, 32)
            )
            for kt in tl.static_range(0, N0, 32):
                h_t = tl.load(
                    out_h1 + rn[:, None] * N0 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N0),
                    other=0.0,
                )
                w_t = tl.load(
                    w1_ptr + (kt + r32[:, None]) * N1 + (jt + r32[None, :]),
                    mask=((kt + r32[:, None]) < N0) & ((jt + r32[None, :]) < N1),
                    other=0.0,
                )
                z = tl.dot(h_t, w_t, acc=z, input_precision="ieee")
            tl.store(
                out_z2 + rn[:, None] * N1 + (jt + r32[None, :]),
                z,
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
            )
            h1_t = tl.load(
                out_h1 + rn[:, None] * N0 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
                other=0.0,
            )
            h2 = z * tl.sigmoid(z) + h1_t
            tl.store(
                out_h2 + rn[:, None] * N1 + (jt + r32[None, :]),
                h2,
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
            )

        # Layer 2 + Layer 3 fwd + immediate Layer 3 bwd
        ae = tl.zeros((BLOCK_N,), dtype=tl.float32) + tl.load(b3_ptr)

        for jt in tl.static_range(0, N2, 32):
            z = tl.broadcast_to(
                tl.load(b2_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)[None, :], (BLOCK_N, 32)
            )
            for kt in tl.static_range(0, N1, 32):
                h_t = tl.load(
                    out_h2 + rn[:, None] * N1 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N1),
                    other=0.0,
                )
                w_t = tl.load(
                    w2_ptr + (kt + r32[:, None]) * N2 + (jt + r32[None, :]),
                    mask=((kt + r32[:, None]) < N1) & ((jt + r32[None, :]) < N2),
                    other=0.0,
                )
                z = tl.dot(h_t, w_t, acc=z, input_precision="ieee")
            tl.store(
                out_z3 + rn[:, None] * N2 + (jt + r32[None, :]),
                z,
                mask=nm[:, None] & ((jt + r32[None, :]) < N2),
            )
            s = tl.sigmoid(z)
            h2_t = tl.load(
                out_h2 + rn[:, None] * N1 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
                other=0.0,
            )
            h3 = z * s + h2_t
            tl.store(
                out_h3 + rn[:, None] * N2 + (jt + r32[None, :]),
                h3,
                mask=nm[:, None] & ((jt + r32[None, :]) < N2),
            )
            w3_t = tl.load(w3_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)
            ae += tl.sum(h3 * w3_t[None, :], axis=1)
            gh3_t = amask[:, None] * w3_t[None, :]
            gz3_t = gh3_t * (s * (1.0 + z * (1.0 - s)))
            tl.store(
                out_gz3 + rn[:, None] * N2 + (jt + r32[None, :]),
                gz3_t,
                mask=nm[:, None] & ((jt + r32[None, :]) < N2),
            )

        tl.store(out_atom_e + rn, ae * amask, mask=nm)

        # Layer 2 bwd -> gh2, gz2
        for jt in tl.static_range(0, N1, 32):
            w3_t = tl.load(w3_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)
            gh2_t = amask[:, None] * w3_t[None, :]
            for kt in tl.static_range(0, N2, 32):
                gz3_t = tl.load(
                    out_gz3 + rn[:, None] * N2 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N2),
                    other=0.0,
                )
                w_t = tl.load(
                    w2_ptr + (jt + r32[None, :]) * N2 + (kt + r32[:, None]),
                    mask=((jt + r32[None, :]) < N1) & ((kt + r32[:, None]) < N2),
                    other=0.0,
                )
                gh2_t = tl.dot(gz3_t, w_t, acc=gh2_t, input_precision="ieee")
            z = tl.load(
                out_z2 + rn[:, None] * N1 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
                other=0.0,
            )
            s = tl.sigmoid(z)
            gz2_t = gh2_t * (s * (1.0 + z * (1.0 - s)))
            tl.store(
                out_gz2 + rn[:, None] * N1 + (jt + r32[None, :]),
                gz2_t,
                mask=nm[:, None] & ((jt + r32[None, :]) < N1),
            )

        # Layer 1 bwd -> gh1, gz1
        for jt in tl.static_range(0, N0, 32):
            w3_t = tl.load(w3_ptr + jt + r32, mask=(jt + r32) < N2, other=0.0)
            gh1_t = amask[:, None] * w3_t[None, :]
            for kt in tl.static_range(0, N2, 32):
                gz3_t = tl.load(
                    out_gz3 + rn[:, None] * N2 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N2),
                    other=0.0,
                )
                w_t = tl.load(
                    w2_ptr + (jt + r32[None, :]) * N2 + (kt + r32[:, None]),
                    mask=((jt + r32[None, :]) < N1) & ((kt + r32[:, None]) < N2),
                    other=0.0,
                )
                gh1_t = tl.dot(gz3_t, w_t, acc=gh1_t, input_precision="ieee")
            for kt in tl.static_range(0, N1, 32):
                gz2_t = tl.load(
                    out_gz2 + rn[:, None] * N1 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N1),
                    other=0.0,
                )
                w_t = tl.load(
                    w1_ptr + (jt + r32[None, :]) * N1 + (kt + r32[:, None]),
                    mask=((jt + r32[None, :]) < N0) & ((kt + r32[:, None]) < N1),
                    other=0.0,
                )
                gh1_t = tl.dot(gz2_t, w_t, acc=gh1_t, input_precision="ieee")
            z = tl.load(
                out_z1 + rn[:, None] * N0 + (jt + r32[None, :]),
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
                other=0.0,
            )
            s = tl.sigmoid(z)
            gz1_t = gh1_t * (s * (1.0 + z * (1.0 - s)))
            tl.store(
                out_gz1 + rn[:, None] * N0 + (jt + r32[None, :]),
                gz1_t,
                mask=nm[:, None] & ((jt + r32[None, :]) < N0),
            )

        # Layer 0 bwd -> g_df
        for jt in tl.static_range(0, DIM_OUT, 32):
            g = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for kt in tl.static_range(0, N0, 32):
                gz1_t = tl.load(
                    out_gz1 + rn[:, None] * N0 + (kt + r32[None, :]),
                    mask=nm[:, None] & ((kt + r32[None, :]) < N0),
                    other=0.0,
                )
                w_t = tl.load(
                    w0_ptr + (jt + r32[None, :]) * N0 + (kt + r32[:, None]),
                    mask=((jt + r32[None, :]) < DIM_OUT) & ((kt + r32[:, None]) < N0),
                    other=0.0,
                )
                g = tl.dot(gz1_t, w_t, acc=g, input_precision="ieee")
            tl.store(
                out_g_df + rn[:, None] * DIM_OUT + (jt + r32[None, :]),
                g,
                mask=nm[:, None] & ((jt + r32[None, :]) < DIM_OUT),
            )

    @triton.jit(do_not_specialize=("N_PAD",))
    def k5_readout_bwd_1st(
        fi_ptr,
        all_inv_div0,  # (M, N_PAD)
        all_inv_divp,  # (M, N_PAD)
        moments_ptr,  # (N_PAD, MOMENT_W)
        g_df_ptr,  # (N_PAD, DIM_OUT)
        inv_std_ptr,  # (DIM_OUT,)
        a1_ptr,  # (C1, C1)
        a2_ptr,  # (C2, C2)
        p2_ptr,  # (C2, K2)
        p1_ptr,  # (C1, K1) degree-1 probe matrix (or 1-elem dummy)
        out_gM,  # (N_PAD, MOMENT_W)
        out_gS,  # (N_PAD, MOMENT_W)
        out_gd0,  # (N_PAD,)
        out_gdp,  # (N_PAD,)
        N_PAD,
        BLOCK_N: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        MOMENT_W: tl.constexpr,
        DIM_OUT: tl.constexpr,
        HAS_P1: tl.constexpr,
        GRAM1_OFF: tl.constexpr,
        GRAM1_SIZE: tl.constexpr,
        GRAM2_OFF: tl.constexpr,
        GRAM2_SIZE: tl.constexpr,
        BISPEC_OFF: tl.constexpr,
        QUARTIC_OFF: tl.constexpr,
        DIV_OFF: tl.constexpr,
        TEBD_OFF: tl.constexpr,
        V_PAD: tl.constexpr,
        K_PAD: tl.constexpr,
    ):
        """Atom-local 1st-order backward of InvariantReadout -> exact (gM, gS, gd0, gdp)."""
        pid = tl.program_id(0)
        ri = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = ri < N_PAD
        fi = tl.load(fi_ptr).to(tl.int64)
        n_base = fi * N_PAD
        m_off = ri * MOMENT_W
        df_off = ri * DIM_OUT

        inv_d0 = tl.load(all_inv_div0 + n_base + ri, mask=nm, other=2.0)
        inv_dp = tl.load(all_inv_divp + n_base + ri, mask=nm, other=2.0)

        # --- 1. Scalar moments gM0 (0..C-1) & accumulate gM0 * M0 for gd0 ---
        dot_m0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c in tl.static_range(C):
            g_raw = tl.load(g_df_ptr + df_off + c, mask=nm, other=0.0) * tl.load(inv_std_ptr + c)
            m_val = tl.load(moments_ptr + m_off + c, mask=nm, other=0.0)
            tl.store(out_gM + m_off + c, g_raw, mask=nm)
            tl.store(out_gS + m_off + c, g_raw * inv_d0, mask=nm)
            dot_m0 += g_raw * m_val

        gD0 = tl.load(g_df_ptr + df_off + DIV_OFF, mask=nm, other=0.0) * tl.load(
            inv_std_ptr + DIV_OFF
        )
        gDp = tl.load(g_df_ptr + df_off + DIV_OFF + 1, mask=nm, other=0.0) * tl.load(
            inv_std_ptr + DIV_OFF + 1
        )
        gd0 = (gD0 - dot_m0 * inv_d0) * (0.5 * inv_d0)
        tl.store(out_gd0 + ri, gd0, mask=nm)

        # --- 2. Recompute aligned vectors V (3 harmonics, C1 channels) and degree-2 T/P ---
        rC1 = tl.arange(0, V_PAD)
        cm1 = rC1 < C1

        vx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        vy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        vz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        for k in tl.static_range(C1):
            mx = tl.load(moments_ptr + m_off + C + k, mask=nm, other=0.0)
            my = tl.load(moments_ptr + m_off + C + C1 + k, mask=nm, other=0.0)
            mz = tl.load(moments_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)
            wr = tl.load(a1_ptr + k * C1 + rC1, mask=cm1, other=0.0) + tl.where(rC1 == k, 1.0, 0.0)
            vx += mx[:, None] * wr[None, :]
            vy += my[:, None] * wr[None, :]
            vz += mz[:, None] * wr[None, :]

        # Probes: P1 applied to the aligned vectors when HAS_P1, else the aligned vectors themselves
        if HAS_P1:
            pc = tl.load(p1_ptr + rC1 * K1 + 0, mask=cm1, other=0.0)
            pr0x = tl.sum(vx * pc[None, :], axis=1)
            pr0y = tl.sum(vy * pc[None, :], axis=1)
            pr0z = tl.sum(vz * pc[None, :], axis=1)
            pc = tl.load(p1_ptr + rC1 * K1 + 1, mask=cm1, other=0.0)
            pr1x = tl.sum(vx * pc[None, :], axis=1)
            pr1y = tl.sum(vy * pc[None, :], axis=1)
            pr1z = tl.sum(vz * pc[None, :], axis=1)
            pc = tl.load(p1_ptr + rC1 * K1 + 2, mask=cm1, other=0.0)
            pr2x = tl.sum(vx * pc[None, :], axis=1)
            pr2y = tl.sum(vy * pc[None, :], axis=1)
            pr2z = tl.sum(vz * pc[None, :], axis=1)
            pc = tl.load(p1_ptr + rC1 * K1 + 3, mask=cm1, other=0.0)
            pr3x = tl.sum(vx * pc[None, :], axis=1)
            pr3y = tl.sum(vy * pc[None, :], axis=1)
            pr3z = tl.sum(vz * pc[None, :], axis=1)
        else:
            pr0x = tl.sum(tl.where(rC1 == 0, vx, 0.0), axis=1)
            pr0y = tl.sum(tl.where(rC1 == 0, vy, 0.0), axis=1)
            pr0z = tl.sum(tl.where(rC1 == 0, vz, 0.0), axis=1)
            pr1x = tl.sum(tl.where(rC1 == 1, vx, 0.0), axis=1)
            pr1y = tl.sum(tl.where(rC1 == 1, vy, 0.0), axis=1)
            pr1z = tl.sum(tl.where(rC1 == 1, vz, 0.0), axis=1)
            pr2x = tl.sum(tl.where(rC1 == 2, vx, 0.0), axis=1)
            pr2y = tl.sum(tl.where(rC1 == 2, vy, 0.0), axis=1)
            pr2z = tl.sum(tl.where(rC1 == 2, vz, 0.0), axis=1)
            pr3x = tl.sum(tl.where(rC1 == 3, vx, 0.0), axis=1)
            pr3y = tl.sum(tl.where(rC1 == 3, vy, 0.0), axis=1)
            pr3z = tl.sum(tl.where(rC1 == 3, vz, 0.0), axis=1)

        rC2 = tl.arange(0, C2)
        a2_00 = tl.load(a2_ptr + 0)
        a2_10 = tl.load(a2_ptr + 4)
        a2_20 = tl.load(a2_ptr + 8)
        a2_30 = tl.load(a2_ptr + 12)
        a2_01 = tl.load(a2_ptr + 1)
        a2_11 = tl.load(a2_ptr + 5)
        a2_21 = tl.load(a2_ptr + 9)
        a2_31 = tl.load(a2_ptr + 13)
        a2_02 = tl.load(a2_ptr + 2)
        a2_12 = tl.load(a2_ptr + 6)
        a2_22 = tl.load(a2_ptr + 10)
        a2_32 = tl.load(a2_ptr + 14)
        a2_03 = tl.load(a2_ptr + 3)
        a2_13 = tl.load(a2_ptr + 7)
        a2_23 = tl.load(a2_ptr + 11)
        a2_33 = tl.load(a2_ptr + 15)

        p2_00 = tl.load(p2_ptr + 0)
        p2_01 = tl.load(p2_ptr + 1)
        p2_10 = tl.load(p2_ptr + 2)
        p2_11 = tl.load(p2_ptr + 3)
        p2_20 = tl.load(p2_ptr + 4)
        p2_21 = tl.load(p2_ptr + 5)
        p2_30 = tl.load(p2_ptr + 6)
        p2_31 = tl.load(p2_ptr + 7)

        t0_0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t1_0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t0_1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t1_1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t0_2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t1_2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t0_3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t1_3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t0_4 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        t1_4 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for m_idx in tl.static_range(5):
            m0 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 0, mask=nm, other=0.0)
            m1 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 1, mask=nm, other=0.0)
            m2 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 2, mask=nm, other=0.0)
            m3 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 3, mask=nm, other=0.0)
            pb0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pb1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            # aligned degree-2 vectors T, harmonic by harmonic, in row-major channel order
            ta0 = m0 * (1.0 + a2_00) + m1 * a2_10 + m2 * a2_20 + m3 * a2_30
            ta1 = m0 * a2_01 + m1 * (1.0 + a2_11) + m2 * a2_21 + m3 * a2_31
            ta2 = m0 * a2_02 + m1 * a2_12 + m2 * (1.0 + a2_22) + m3 * a2_32
            ta3 = m0 * a2_03 + m1 * a2_13 + m2 * a2_23 + m3 * (1.0 + a2_33)
            pb0 = ta0 * p2_00 + ta1 * p2_10 + ta2 * p2_20 + ta3 * p2_30
            pb1 = ta0 * p2_01 + ta1 * p2_11 + ta2 * p2_21 + ta3 * p2_31
            if m_idx == 0:
                t0_0 = pb0
                t1_0 = pb1
            elif m_idx == 1:
                t0_1 = pb0
                t1_1 = pb1
            elif m_idx == 2:
                t0_2 = pb0
                t1_2 = pb1
            elif m_idx == 3:
                t0_3 = pb0
                t1_3 = pb1
            else:
                t0_4 = pb0
                t1_4 = pb1

        q0_xy = t0_0 * _INV_SQRT2
        q0_yz = t0_1 * _INV_SQRT2
        q0_xz = t0_3 * _INV_SQRT2
        q0_xx = -t0_2 * _INV_SQRT6 + t0_4 * _INV_SQRT2
        q0_yy = -t0_2 * _INV_SQRT6 - t0_4 * _INV_SQRT2
        q0_zz = 2.0 * t0_2 * _INV_SQRT6

        q1_xy = t1_0 * _INV_SQRT2
        q1_yz = t1_1 * _INV_SQRT2
        q1_xz = t1_3 * _INV_SQRT2
        q1_xx = -t1_2 * _INV_SQRT6 + t1_4 * _INV_SQRT2
        q1_yy = -t1_2 * _INV_SQRT6 - t1_4 * _INV_SQRT2
        q1_zz = 2.0 * t1_2 * _INV_SQRT6

        u00x = q0_xx * pr0x + q0_xy * pr0y + q0_xz * pr0z
        u00y = q0_xy * pr0x + q0_yy * pr0y + q0_yz * pr0z
        u00z = q0_xz * pr0x + q0_yz * pr0y + q0_zz * pr0z
        u01x = q0_xx * pr1x + q0_xy * pr1y + q0_xz * pr1z
        u01y = q0_xy * pr1x + q0_yy * pr1y + q0_yz * pr1z
        u01z = q0_xz * pr1x + q0_yz * pr1y + q0_zz * pr1z
        u02x = q0_xx * pr2x + q0_xy * pr2y + q0_xz * pr2z
        u02y = q0_xy * pr2x + q0_yy * pr2y + q0_yz * pr2z
        u02z = q0_xz * pr2x + q0_yz * pr2y + q0_zz * pr2z
        u03x = q0_xx * pr3x + q0_xy * pr3y + q0_xz * pr3z
        u03y = q0_xy * pr3x + q0_yy * pr3y + q0_yz * pr3z
        u03z = q0_xz * pr3x + q0_yz * pr3y + q0_zz * pr3z

        u10x = q1_xx * pr0x + q1_xy * pr0y + q1_xz * pr0z
        u10y = q1_xy * pr0x + q1_yy * pr0y + q1_yz * pr0z
        u10z = q1_xz * pr0x + q1_yz * pr0y + q1_zz * pr0z
        u11x = q1_xx * pr1x + q1_xy * pr1y + q1_xz * pr1z
        u11y = q1_xy * pr1x + q1_yy * pr1y + q1_yz * pr1z
        u11z = q1_xz * pr1x + q1_yz * pr1y + q1_zz * pr1z
        u12x = q1_xx * pr2x + q1_xy * pr2y + q1_xz * pr2z
        u12y = q1_xy * pr2x + q1_yy * pr2y + q1_yz * pr2z
        u12z = q1_xz * pr2x + q1_yz * pr2y + q1_zz * pr2z
        u13x = q1_xx * pr3x + q1_xy * pr3y + q1_xz * pr3z
        u13y = q1_xy * pr3x + q1_yy * pr3y + q1_yz * pr3z
        u13z = q1_xz * pr3x + q1_yz * pr3y + q1_zz * pr3z

        # --- 3. Backprop through Quartic + B112 -> gu[b, a] ---
        gq00 = (
            2.0
            * tl.load(g_df_ptr + df_off + QUARTIC_OFF + 0, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 0)
        )
        gq01 = (
            2.0
            * tl.load(g_df_ptr + df_off + QUARTIC_OFF + 1, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 1)
        )
        gq02 = (
            2.0
            * tl.load(g_df_ptr + df_off + QUARTIC_OFF + 2, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 2)
        )
        gq03 = (
            2.0
            * tl.load(g_df_ptr + df_off + QUARTIC_OFF + 3, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 3)
        )
        gq10 = (
            2.0
            * tl.load(g_df_ptr + df_off + QUARTIC_OFF + 4, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 4)
        )
        gq11 = (
            2.0
            * tl.load(g_df_ptr + df_off + QUARTIC_OFF + 5, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 5)
        )
        gq12 = (
            2.0
            * tl.load(g_df_ptr + df_off + QUARTIC_OFF + 6, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 6)
        )
        gq13 = (
            2.0
            * tl.load(g_df_ptr + df_off + QUARTIC_OFF + 7, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 7)
        )

        c_diag = -_INV_SQRT5
        c_off = -_INV_SQRT5 * _SQRT2
        b0_00 = (
            c_diag
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 0, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 0)
        )
        b1_00 = (
            c_diag
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 1, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 1)
        )
        b0_01 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 2, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 2)
        )
        b1_01 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 3, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 3)
        )
        b0_02 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 4, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 4)
        )
        b1_02 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 5, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 5)
        )
        b0_03 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 6, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 6)
        )
        b1_03 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 7, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 7)
        )
        b0_11 = (
            c_diag
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 8, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 8)
        )
        b1_11 = (
            c_diag
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 9, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 9)
        )
        b0_12 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 10, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 10)
        )
        b1_12 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 11, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 11)
        )
        b0_13 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 12, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 12)
        )
        b1_13 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 13, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 13)
        )
        b0_22 = (
            c_diag
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 14, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 14)
        )
        b1_22 = (
            c_diag
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 15, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 15)
        )
        b0_23 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 16, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 16)
        )
        b1_23 = (
            c_off
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 17, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 17)
        )
        b0_33 = (
            c_diag
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 18, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 18)
        )
        b1_33 = (
            c_diag
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 19, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 19)
        )

        gu00x = gq00 * u00x + b0_00 * pr0x
        gu00y = gq00 * u00y + b0_00 * pr0y
        gu00z = gq00 * u00z + b0_00 * pr0z
        gu01x = gq01 * u01x + b0_01 * pr0x + b0_11 * pr1x
        gu01y = gq01 * u01y + b0_01 * pr0y + b0_11 * pr1y
        gu01z = gq01 * u01z + b0_01 * pr0z + b0_11 * pr1z
        gu02x = gq02 * u02x + b0_02 * pr0x + b0_12 * pr1x + b0_22 * pr2x
        gu02y = gq02 * u02y + b0_02 * pr0y + b0_12 * pr1y + b0_22 * pr2y
        gu02z = gq02 * u02z + b0_02 * pr0z + b0_12 * pr1z + b0_22 * pr2z
        gu03x = gq03 * u03x + b0_03 * pr0x + b0_13 * pr1x + b0_23 * pr2x + b0_33 * pr3x
        gu03y = gq03 * u03y + b0_03 * pr0y + b0_13 * pr1y + b0_23 * pr2y + b0_33 * pr3y
        gu03z = gq03 * u03z + b0_03 * pr0z + b0_13 * pr1z + b0_23 * pr2z + b0_33 * pr3z

        gu10x = gq10 * u10x + b1_00 * pr0x
        gu10y = gq10 * u10y + b1_00 * pr0y
        gu10z = gq10 * u10z + b1_00 * pr0z
        gu11x = gq11 * u11x + b1_01 * pr0x + b1_11 * pr1x
        gu11y = gq11 * u11y + b1_01 * pr0y + b1_11 * pr1y
        gu11z = gq11 * u11z + b1_01 * pr0z + b1_11 * pr1z
        gu12x = gq12 * u12x + b1_02 * pr0x + b1_12 * pr1x + b1_22 * pr2x
        gu12y = gq12 * u12y + b1_02 * pr0y + b1_12 * pr1y + b1_22 * pr2y
        gu12z = gq12 * u12z + b1_02 * pr0z + b1_12 * pr1z + b1_22 * pr2z
        gu13x = gq13 * u13x + b1_03 * pr0x + b1_13 * pr1x + b1_23 * pr2x + b1_33 * pr3x
        gu13y = gq13 * u13y + b1_03 * pr0y + b1_13 * pr1y + b1_23 * pr2y + b1_33 * pr3y
        gu13z = gq13 * u13z + b1_03 * pr0z + b1_13 * pr1z + b1_23 * pr2z + b1_33 * pr3z

        # Probe adjoints (B112 + Q_b contributions), mirroring the reference gv0..gv3 short of Gram1
        gpr0x = (
            b0_00 * u00x
            + b0_01 * u01x
            + b0_02 * u02x
            + b0_03 * u03x
            + b1_00 * u10x
            + b1_01 * u11x
            + b1_02 * u12x
            + b1_03 * u13x
            + (q0_xx * gu00x + q0_xy * gu00y + q0_xz * gu00z)
            + (q1_xx * gu10x + q1_xy * gu10y + q1_xz * gu10z)
        )
        gpr0y = (
            b0_00 * u00y
            + b0_01 * u01y
            + b0_02 * u02y
            + b0_03 * u03y
            + b1_00 * u10y
            + b1_01 * u11y
            + b1_02 * u12y
            + b1_03 * u13y
            + (q0_xy * gu00x + q0_yy * gu00y + q0_yz * gu00z)
            + (q1_xy * gu10x + q1_yy * gu10y + q1_yz * gu10z)
        )
        gpr0z = (
            b0_00 * u00z
            + b0_01 * u01z
            + b0_02 * u02z
            + b0_03 * u03z
            + b1_00 * u10z
            + b1_01 * u11z
            + b1_02 * u12z
            + b1_03 * u13z
            + (q0_xz * gu00x + q0_yz * gu00y + q0_zz * gu00z)
            + (q1_xz * gu10x + q1_yz * gu10y + q1_zz * gu10z)
        )
        gpr1x = (
            b0_11 * u01x
            + b0_12 * u02x
            + b0_13 * u03x
            + b1_11 * u11x
            + b1_12 * u12x
            + b1_13 * u13x
            + (q0_xx * gu01x + q0_xy * gu01y + q0_xz * gu01z)
            + (q1_xx * gu11x + q1_xy * gu11y + q1_xz * gu11z)
        )
        gpr1y = (
            b0_11 * u01y
            + b0_12 * u02y
            + b0_13 * u03y
            + b1_11 * u11y
            + b1_12 * u12y
            + b1_13 * u13y
            + (q0_xy * gu01x + q0_yy * gu01y + q0_yz * gu01z)
            + (q1_xy * gu11x + q1_yy * gu11y + q1_yz * gu11z)
        )
        gpr1z = (
            b0_11 * u01z
            + b0_12 * u02z
            + b0_13 * u03z
            + b1_11 * u11z
            + b1_12 * u12z
            + b1_13 * u13z
            + (q0_xz * gu01x + q0_yz * gu01y + q0_zz * gu01z)
            + (q1_xz * gu11x + q1_yz * gu11y + q1_zz * gu11z)
        )
        gpr2x = (
            b0_22 * u02x
            + b0_23 * u03x
            + b1_22 * u12x
            + b1_23 * u13x
            + (q0_xx * gu02x + q0_xy * gu02y + q0_xz * gu02z)
            + (q1_xx * gu12x + q1_xy * gu12y + q1_xz * gu12z)
        )
        gpr2y = (
            b0_22 * u02y
            + b0_23 * u03y
            + b1_22 * u12y
            + b1_23 * u13y
            + (q0_xy * gu02x + q0_yy * gu02y + q0_yz * gu02z)
            + (q1_xy * gu12x + q1_yy * gu12y + q1_yz * gu12z)
        )
        gpr2z = (
            b0_22 * u02z
            + b0_23 * u03z
            + b1_22 * u12z
            + b1_23 * u13z
            + (q0_xz * gu02x + q0_yz * gu02y + q0_zz * gu02z)
            + (q1_xz * gu12x + q1_yz * gu12y + q1_zz * gu12z)
        )
        gpr3x = (
            b0_33 * u03x
            + b1_33 * u13x
            + (q0_xx * gu03x + q0_xy * gu03y + q0_xz * gu03z)
            + (q1_xx * gu13x + q1_xy * gu13y + q1_xz * gu13z)
        )
        gpr3y = (
            b0_33 * u03y
            + b1_33 * u13y
            + (q0_xy * gu03x + q0_yy * gu03y + q0_yz * gu03z)
            + (q1_xy * gu13x + q1_yy * gu13y + q1_yz * gu13z)
        )
        gpr3z = (
            b0_33 * u03z
            + b1_33 * u13z
            + (q0_xz * gu03x + q0_yz * gu03y + q0_zz * gu03z)
            + (q1_xz * gu13x + q1_yz * gu13y + q1_zz * gu13z)
        )

        # Gram1 contribution to aligned-vector adjoints gV, then probe backprop / identity
        gvx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        gvy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        gvz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        for a2 in tl.static_range(C1):
            gg1col = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
            for a in tl.static_range(C1):
                lo = a if a <= a2 else a2
                hi = a2 if a <= a2 else a
                fidx = lo * C1 - lo * (lo - 1) // 2 + (hi - lo)
                wfac = 2.0 if lo == hi else _SQRT2
                wval = (
                    wfac
                    * tl.load(g_df_ptr + df_off + GRAM1_OFF + fidx, mask=nm, other=0.0)
                    * tl.load(inv_std_ptr + GRAM1_OFF + fidx)
                )
                gg1col = tl.where((rC1 == a)[None, :], wval[:, None], gg1col)
            va2x = tl.sum(tl.where(rC1 == a2, vx, 0.0), axis=1)
            va2y = tl.sum(tl.where(rC1 == a2, vy, 0.0), axis=1)
            va2z = tl.sum(tl.where(rC1 == a2, vz, 0.0), axis=1)
            gvx += gg1col * va2x[:, None]
            gvy += gg1col * va2y[:, None]
            gvz += gg1col * va2z[:, None]

        if HAS_P1:
            p1c = tl.load(p1_ptr + rC1 * K1 + 0, mask=cm1, other=0.0)
            gvx += gpr0x[:, None] * p1c[None, :]
            gvy += gpr0y[:, None] * p1c[None, :]
            gvz += gpr0z[:, None] * p1c[None, :]
            p1c = tl.load(p1_ptr + rC1 * K1 + 1, mask=cm1, other=0.0)
            gvx += gpr1x[:, None] * p1c[None, :]
            gvy += gpr1y[:, None] * p1c[None, :]
            gvz += gpr1z[:, None] * p1c[None, :]
            p1c = tl.load(p1_ptr + rC1 * K1 + 2, mask=cm1, other=0.0)
            gvx += gpr2x[:, None] * p1c[None, :]
            gvy += gpr2y[:, None] * p1c[None, :]
            gvz += gpr2z[:, None] * p1c[None, :]
            p1c = tl.load(p1_ptr + rC1 * K1 + 3, mask=cm1, other=0.0)
            gvx += gpr3x[:, None] * p1c[None, :]
            gvy += gpr3y[:, None] * p1c[None, :]
            gvz += gpr3z[:, None] * p1c[None, :]
        else:
            gvx += tl.where(rC1 == 0, gpr0x[:, None], 0.0)
            gvx += tl.where(rC1 == 1, gpr1x[:, None], 0.0)
            gvx += tl.where(rC1 == 2, gpr2x[:, None], 0.0)
            gvx += tl.where(rC1 == 3, gpr3x[:, None], 0.0)
            gvy += tl.where(rC1 == 0, gpr0y[:, None], 0.0)
            gvy += tl.where(rC1 == 1, gpr1y[:, None], 0.0)
            gvy += tl.where(rC1 == 2, gpr2y[:, None], 0.0)
            gvy += tl.where(rC1 == 3, gpr3y[:, None], 0.0)
            gvz += tl.where(rC1 == 0, gpr0z[:, None], 0.0)
            gvz += tl.where(rC1 == 1, gpr1z[:, None], 0.0)
            gvz += tl.where(rC1 == 2, gpr2z[:, None], 0.0)
            gvz += tl.where(rC1 == 3, gpr3z[:, None], 0.0)

        # Backprop gV -> gM1 = gV @ (I + A1)^T, store gM1 & gS1, accumulate dot_mp for gdp
        dot_mp = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in tl.static_range(C1):
            wr = tl.load(a1_ptr + k * C1 + rC1, mask=cm1, other=0.0) + tl.where(rC1 == k, 1.0, 0.0)
            gm_x = tl.sum(gvx * wr[None, :], axis=1)
            gm_y = tl.sum(gvy * wr[None, :], axis=1)
            gm_z = tl.sum(gvz * wr[None, :], axis=1)
            tl.store(out_gM + m_off + C + k, gm_x, mask=nm)
            tl.store(out_gS + m_off + C + k, gm_x * inv_dp, mask=nm)
            tl.store(out_gM + m_off + C + C1 + k, gm_y, mask=nm)
            tl.store(out_gS + m_off + C + C1 + k, gm_y * inv_dp, mask=nm)
            tl.store(out_gM + m_off + C + 2 * C1 + k, gm_z, mask=nm)
            tl.store(out_gS + m_off + C + 2 * C1 + k, gm_z * inv_dp, mask=nm)
            dot_mp += gm_x * tl.load(moments_ptr + m_off + C + k, mask=nm, other=0.0)
            dot_mp += gm_y * tl.load(moments_ptr + m_off + C + C1 + k, mask=nm, other=0.0)
            dot_mp += gm_z * tl.load(moments_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)

        # --- 4. Backprop into Q0, Q1 from u[b,a]=Q_b probe_a AND from B222 ---
        gq0_xx = gu00x * pr0x + gu01x * pr1x + gu02x * pr2x + gu03x * pr3x
        gq0_yy = gu00y * pr0y + gu01y * pr1y + gu02y * pr2y + gu03y * pr3y
        gq0_zz = gu00z * pr0z + gu01z * pr1z + gu02z * pr2z + gu03z * pr3z
        gq0_xy = (
            (gu00x * pr0y + gu00y * pr0x)
            + (gu01x * pr1y + gu01y * pr1x)
            + (gu02x * pr2y + gu02y * pr2x)
            + (gu03x * pr3y + gu03y * pr3x)
        )
        gq0_xz = (
            (gu00x * pr0z + gu00z * pr0x)
            + (gu01x * pr1z + gu01z * pr1x)
            + (gu02x * pr2z + gu02z * pr2x)
            + (gu03x * pr3z + gu03z * pr3x)
        )
        gq0_yz = (
            (gu00y * pr0z + gu00z * pr0y)
            + (gu01y * pr1z + gu01z * pr1y)
            + (gu02y * pr2z + gu02z * pr2y)
            + (gu03y * pr3z + gu03z * pr3y)
        )

        gq1_xx = gu10x * pr0x + gu11x * pr1x + gu12x * pr2x + gu13x * pr3x
        gq1_yy = gu10y * pr0y + gu11y * pr1y + gu12y * pr2y + gu13y * pr3y
        gq1_zz = gu10z * pr0z + gu11z * pr1z + gu12z * pr2z + gu13z * pr3z
        gq1_xy = (
            (gu10x * pr0y + gu10y * pr0x)
            + (gu11x * pr1y + gu11y * pr1x)
            + (gu12x * pr2y + gu12y * pr2x)
            + (gu13x * pr3y + gu13y * pr3x)
        )
        gq1_xz = (
            (gu10x * pr0z + gu10z * pr0x)
            + (gu11x * pr1z + gu11z * pr1x)
            + (gu12x * pr2z + gu12z * pr2x)
            + (gu13x * pr3z + gu13z * pr3x)
        )
        gq1_yz = (
            (gu10y * pr0z + gu10z * pr0y)
            + (gu11y * pr1z + gu11z * pr1y)
            + (gu12y * pr2z + gu12z * pr2y)
            + (gu13y * pr3z + gu13z * pr3y)
        )

        s00_xx = q0_xx * q0_xx + q0_xy * q0_xy + q0_xz * q0_xz
        s00_yy = q0_xy * q0_xy + q0_yy * q0_yy + q0_yz * q0_yz
        s00_zz = q0_xz * q0_xz + q0_yz * q0_yz + q0_zz * q0_zz
        s00_xy = q0_xx * q0_xy + q0_xy * q0_yy + q0_xz * q0_yz
        s00_xz = q0_xx * q0_xz + q0_xy * q0_yz + q0_xz * q0_zz
        s00_yz = q0_xy * q0_xz + q0_yy * q0_yz + q0_yz * q0_zz

        s11_xx = q1_xx * q1_xx + q1_xy * q1_xy + q1_xz * q1_xz
        s11_yy = q1_xy * q1_xy + q1_yy * q1_yy + q1_yz * q1_yz
        s11_zz = q1_xz * q1_xz + q1_yz * q1_yz + q1_zz * q1_zz
        s11_xy = q1_xx * q1_xy + q1_xy * q1_yy + q1_xz * q1_yz
        s11_xz = q1_xx * q1_xz + q1_xy * q1_yz + q1_xz * q1_zz
        s11_yz = q1_xy * q1_xz + q1_yy * q1_yz + q1_yz * q1_zz

        s01_xx = 2.0 * (q0_xx * q1_xx + q0_xy * q1_xy + q0_xz * q1_xz)
        s01_yy = 2.0 * (q0_xy * q1_xy + q0_yy * q1_yy + q0_yz * q1_yz)
        s01_zz = 2.0 * (q0_xz * q1_xz + q0_yz * q1_yz + q0_zz * q1_zz)
        s01_xy = (q0_xx * q1_xy + q0_xy * q1_yy + q0_xz * q1_yz) + (
            q1_xx * q0_xy + q1_xy * q0_yy + q1_xz * q0_yz
        )
        s01_xz = (q0_xx * q1_xz + q0_xy * q1_yz + q0_xz * q1_zz) + (
            q1_xx * q0_xz + q1_xy * q0_yz + q1_xz * q0_zz
        )
        s01_yz = (q0_xy * q1_xz + q0_yy * q1_yz + q0_yz * q1_zz) + (
            q1_xy * q0_xz + q1_yy * q0_yz + q1_yz * q0_zz
        )

        c222_1 = _C222_SCALE
        c222_3 = _C222_SCALE * _SQRT3
        g000 = (
            c222_1
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 20, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 20)
        )
        g001 = (
            c222_3
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 21, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 21)
        )
        g011 = (
            c222_3
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 22, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 22)
        )
        g111 = (
            c222_1
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 23, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 23)
        )

        gq0_xx += 3.0 * g000 * s00_xx + g001 * s01_xx + g011 * s11_xx
        gq0_yy += 3.0 * g000 * s00_yy + g001 * s01_yy + g011 * s11_yy
        gq0_zz += 3.0 * g000 * s00_zz + g001 * s01_zz + g011 * s11_zz
        gq0_xy += 2.0 * (3.0 * g000 * s00_xy + g001 * s01_xy + g011 * s11_xy)
        gq0_xz += 2.0 * (3.0 * g000 * s00_xz + g001 * s01_xz + g011 * s11_xz)
        gq0_yz += 2.0 * (3.0 * g000 * s00_yz + g001 * s01_yz + g011 * s11_yz)

        gq1_xx += g001 * s00_xx + g011 * s01_xx + 3.0 * g111 * s11_xx
        gq1_yy += g001 * s00_yy + g011 * s01_yy + 3.0 * g111 * s11_yy
        gq1_zz += g001 * s00_zz + g011 * s01_zz + 3.0 * g111 * s11_zz
        gq1_xy += 2.0 * (g001 * s00_xy + g011 * s01_xy + 3.0 * g111 * s11_xy)
        gq1_xz += 2.0 * (g001 * s00_xz + g011 * s01_xz + 3.0 * g111 * s11_xz)
        gq1_yz += 2.0 * (g001 * s00_yz + g011 * s01_yz + 3.0 * g111 * s11_yz)

        gp0_0 = gq0_xy * _INV_SQRT2
        gp0_1 = gq0_yz * _INV_SQRT2
        gp0_2 = (-gq0_xx - gq0_yy + 2.0 * gq0_zz) * _INV_SQRT6
        gp0_3 = gq0_xz * _INV_SQRT2
        gp0_4 = (gq0_xx - gq0_yy) * _INV_SQRT2

        gp1_0 = gq1_xy * _INV_SQRT2
        gp1_1 = gq1_yz * _INV_SQRT2
        gp1_2 = (-gq1_xx - gq1_yy + 2.0 * gq1_zz) * _INV_SQRT6
        gp1_3 = gq1_xz * _INV_SQRT2
        gp1_4 = (gq1_xx - gq1_yy) * _INV_SQRT2

        gg2_00 = (
            2.0
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 0, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 0)
        )
        gg2_01 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 1, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 1)
        )
        gg2_02 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 2, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 2)
        )
        gg2_03 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 3, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 3)
        )
        gg2_11 = (
            2.0
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 4, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 4)
        )
        gg2_12 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 5, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 5)
        )
        gg2_13 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 6, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 6)
        )
        gg2_22 = (
            2.0
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 7, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 7)
        )
        gg2_23 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 8, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 8)
        )
        gg2_33 = (
            2.0
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 9, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 9)
        )

        for m_idx in tl.static_range(5):
            m0 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 0, mask=nm, other=0.0)
            m1 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 1, mask=nm, other=0.0)
            m2 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 2, mask=nm, other=0.0)
            m3 = tl.load(moments_ptr + m_off + C + 3 * C1 + m_idx * C2 + 3, mask=nm, other=0.0)
            t0 = m0 * (1.0 + a2_00) + m1 * a2_10 + m2 * a2_20 + m3 * a2_30
            t1 = m0 * a2_01 + m1 * (1.0 + a2_11) + m2 * a2_21 + m3 * a2_31
            t2 = m0 * a2_02 + m1 * a2_12 + m2 * (1.0 + a2_22) + m3 * a2_32
            t3 = m0 * a2_03 + m1 * a2_13 + m2 * a2_23 + m3 * (1.0 + a2_33)

            if m_idx == 0:
                gpb0 = gp0_0
                gpb1 = gp1_0
            elif m_idx == 1:
                gpb0 = gp0_1
                gpb1 = gp1_1
            elif m_idx == 2:
                gpb0 = gp0_2
                gpb1 = gp1_2
            elif m_idx == 3:
                gpb0 = gp0_3
                gpb1 = gp1_3
            else:
                gpb0 = gp0_4
                gpb1 = gp1_4

            gt0 = (
                gpb0 * p2_00 + gpb1 * p2_01 + gg2_00 * t0 + gg2_01 * t1 + gg2_02 * t2 + gg2_03 * t3
            )
            gt1 = (
                gpb0 * p2_10 + gpb1 * p2_11 + gg2_01 * t0 + gg2_11 * t1 + gg2_12 * t2 + gg2_13 * t3
            )
            gt2 = (
                gpb0 * p2_20 + gpb1 * p2_21 + gg2_02 * t0 + gg2_12 * t1 + gg2_22 * t2 + gg2_23 * t3
            )
            gt3 = (
                gpb0 * p2_30 + gpb1 * p2_31 + gg2_03 * t0 + gg2_13 * t1 + gg2_23 * t2 + gg2_33 * t3
            )

            gm0 = gt0 * (1.0 + a2_00) + gt1 * a2_01 + gt2 * a2_02 + gt3 * a2_03
            gm1 = gt0 * a2_10 + gt1 * (1.0 + a2_11) + gt2 * a2_12 + gt3 * a2_13
            gm2 = gt0 * a2_20 + gt1 * a2_21 + gt2 * (1.0 + a2_22) + gt3 * a2_23
            gm3 = gt0 * a2_30 + gt1 * a2_31 + gt2 * a2_32 + gt3 * (1.0 + a2_33)

            base2 = m_off + C + 3 * C1 + m_idx * C2
            tl.store(out_gM + base2 + 0, gm0, mask=nm)
            tl.store(out_gS + base2 + 0, gm0 * inv_dp, mask=nm)
            tl.store(out_gM + base2 + 1, gm1, mask=nm)
            tl.store(out_gS + base2 + 1, gm1 * inv_dp, mask=nm)
            tl.store(out_gM + base2 + 2, gm2, mask=nm)
            tl.store(out_gS + base2 + 2, gm2 * inv_dp, mask=nm)
            tl.store(out_gM + base2 + 3, gm3, mask=nm)
            tl.store(out_gS + base2 + 3, gm3 * inv_dp, mask=nm)
            dot_mp += gm0 * m0 + gm1 * m1 + gm2 * m2 + gm3 * m3

        gdp = (gDp - dot_mp * inv_dp) * (0.5 * inv_dp)
        tl.store(out_gdp + ri, gdp, mask=nm)

    @triton.jit(do_not_specialize=("N_PAD", "E_PAD"))
    def k6a_edge_force_csr(
        fi_ptr,
        all_row_ptr,  # (M, N_PAD + 1)
        all_cp,  # (M, E_PAD)
        all_inv_r,  # (M, E_PAD)
        all_ux,  # (M, E_PAD)
        all_uy,  # (M, E_PAD)
        all_uz,  # (M, E_PAD)
        all_chi,  # (M, E_PAD)
        all_dchi,  # (M, E_PAD)
        buf_rad,  # (E_PAD, C)
        buf_drad,  # (E_PAD, C)
        scale_ptr,  # (P_PAD, C)
        shift_ptr,  # (P_PAD, C)
        gS_ptr,  # (N_PAD, MOMENT_W)
        gd0_ptr,  # (N_PAD,)
        gdp_ptr,  # (N_PAD,)
        out_buf_fe,  # (E_PAD, 3)
        out_f_dst,  # (N_PAD, 3)
        N_PAD,
        E_PAD,
        BLOCK_E: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        MOMENT_W: tl.constexpr,
    ):
        """Fused CSR per-edge analytical force f_e = dE/d(edge_vec) + dst accumulation."""
        atom_i = tl.program_id(0)
        fi = tl.load(fi_ptr).to(tl.int64)
        rp_base = fi * (N_PAD + 1)
        e_base = fi * E_PAD
        e_start = tl.load(all_row_ptr + rp_base + atom_i)
        e_end = tl.load(all_row_ptr + rp_base + atom_i + 1)

        gs_base = gS_ptr + atom_i * MOMENT_W
        gd0 = tl.load(gd0_ptr + atom_i)
        gdp = tl.load(gdp_ptr + atom_i)

        acc_fx = 0.0
        acc_fy = 0.0
        acc_fz = 0.0
        re = tl.arange(0, BLOCK_E)

        for e_off in range(e_start, e_end, BLOCK_E):
            e_idx = e_off + re
            em = e_idx < e_end
            g_e = e_base + tl.where(em, e_idx, 0)

            cp = tl.load(all_cp + g_e, mask=em, other=0)
            inv_r = tl.load(all_inv_r + g_e, mask=em, other=1.0)
            ux = tl.load(all_ux + g_e, mask=em, other=0.0)
            uy = tl.load(all_uy + g_e, mask=em, other=0.0)
            uz = tl.load(all_uz + g_e, mask=em, other=0.0)
            chi = tl.load(all_chi + g_e, mask=em, other=0.0)
            dchi = tl.load(all_dchi + g_e, mask=em, other=0.0)

            sqn = ux * ux + uy * uy + uz * uz
            b2_0 = _SQRT3 * ux * uy
            b2_1 = _SQRT3 * uy * uz
            b2_2 = 0.5 * (3.0 * uz * uz - sqn)
            b2_3 = _SQRT3 * ux * uz
            b2_4 = (0.5 * _SQRT3) * (ux * ux - uy * uy)

            dE_dr = (2.0 * chi * gd0 + 4.0 * chi * chi * chi * gdp) * dchi
            q1_0 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q1_1 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q1_2 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_0 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_1 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_2 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_3 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_4 = tl.zeros((BLOCK_E,), dtype=tl.float32)

            # Channels 0..C2-1 (couple to l=0, l=1 and l=2)
            for c in tl.static_range(C2):
                rad_c = tl.load(buf_rad + e_idx * C + c, mask=em, other=0.0)
                drad_c = tl.load(buf_drad + e_idx * C + c, mask=em, other=0.0)
                sc_c = tl.load(scale_ptr + cp * C + c, mask=em, other=0.0)
                sh_c = tl.load(shift_ptr + cp * C + c, mask=em, other=0.0)
                amp_raw = rad_c * sc_c + sh_c
                phi_c = amp_raw * chi

                g1_0 = tl.load(gs_base + C + c)
                g1_1 = tl.load(gs_base + C + C1 + c)
                g1_2 = tl.load(gs_base + C + 2 * C1 + c)
                g2_0 = tl.load(gs_base + C + 3 * C1 + c)
                g2_1 = tl.load(gs_base + C + 3 * C1 + C2 + c)
                g2_2 = tl.load(gs_base + C + 3 * C1 + 2 * C2 + c)
                g2_3 = tl.load(gs_base + C + 3 * C1 + 3 * C2 + c)
                g2_4 = tl.load(gs_base + C + 3 * C1 + 4 * C2 + c)

                s_ang = (
                    g1_0 * ux
                    + g1_1 * uy
                    + g1_2 * uz
                    + g2_0 * b2_0
                    + g2_1 * b2_1
                    + g2_2 * b2_2
                    + g2_3 * b2_3
                    + g2_4 * b2_4
                )
                gs0_c = tl.load(gs_base + c)
                w_phi = gs0_c + chi * s_ang
                dE_dr += w_phi * (chi * sc_c * drad_c + dchi * amp_raw) + phi_c * s_ang * dchi

                c_phi = chi * phi_c
                q1_0 += c_phi * g1_0
                q1_1 += c_phi * g1_1
                q1_2 += c_phi * g1_2
                q2_0 += c_phi * g2_0
                q2_1 += c_phi * g2_1
                q2_2 += c_phi * g2_2
                q2_3 += c_phi * g2_3
                q2_4 += c_phi * g2_4

            # Channels C2..C1-1 (couple to l=0 and l=1)
            for c in tl.static_range(C2, C1):
                rad_c = tl.load(buf_rad + e_idx * C + c, mask=em, other=0.0)
                drad_c = tl.load(buf_drad + e_idx * C + c, mask=em, other=0.0)
                sc_c = tl.load(scale_ptr + cp * C + c, mask=em, other=0.0)
                sh_c = tl.load(shift_ptr + cp * C + c, mask=em, other=0.0)
                amp_raw = rad_c * sc_c + sh_c
                phi_c = amp_raw * chi
                g1_0 = tl.load(gs_base + C + c)
                g1_1 = tl.load(gs_base + C + C1 + c)
                g1_2 = tl.load(gs_base + C + 2 * C1 + c)
                s_ang = g1_0 * ux + g1_1 * uy + g1_2 * uz
                gs0_c = tl.load(gs_base + c)
                w_phi = gs0_c + chi * s_ang
                dE_dr += w_phi * (chi * sc_c * drad_c + dchi * amp_raw) + phi_c * s_ang * dchi
                c_phi = chi * phi_c
                q1_0 += c_phi * g1_0
                q1_1 += c_phi * g1_1
                q1_2 += c_phi * g1_2

            # Channels C1..C-1 (l=0 only)
            for c in tl.static_range(C1, C):
                rad_c = tl.load(buf_rad + e_idx * C + c, mask=em, other=0.0)
                drad_c = tl.load(buf_drad + e_idx * C + c, mask=em, other=0.0)
                sc_c = tl.load(scale_ptr + cp * C + c, mask=em, other=0.0)
                sh_c = tl.load(shift_ptr + cp * C + c, mask=em, other=0.0)
                amp_raw = rad_c * sc_c + sh_c
                gs0_c = tl.load(gs_base + c)
                dE_dr += gs0_c * (chi * sc_c * drad_c + dchi * amp_raw)

            # Angular derivative dB/du projected perpendicular to u
            gux = q1_0 + _SQRT3 * uy * q2_0 - ux * q2_2 + _SQRT3 * uz * q2_3 + _SQRT3 * ux * q2_4
            guy = q1_1 + _SQRT3 * ux * q2_0 + _SQRT3 * uz * q2_1 - uy * q2_2 - _SQRT3 * uy * q2_4
            guz = q1_2 + _SQRT3 * uy * q2_1 + 2.0 * uz * q2_2 + _SQRT3 * ux * q2_3
            gu_dot_u = gux * ux + guy * uy + guz * uz

            fx = tl.where(em, dE_dr * ux + (gux - gu_dot_u * ux) * inv_r, 0.0)
            fy = tl.where(em, dE_dr * uy + (guy - gu_dot_u * uy) * inv_r, 0.0)
            fz = tl.where(em, dE_dr * uz + (guz - gu_dot_u * uz) * inv_r, 0.0)

            tl.store(out_buf_fe + e_idx * 3 + 0, fx, mask=em)
            tl.store(out_buf_fe + e_idx * 3 + 1, fy, mask=em)
            tl.store(out_buf_fe + e_idx * 3 + 2, fz, mask=em)
            acc_fx += tl.sum(fx)
            acc_fy += tl.sum(fy)
            acc_fz += tl.sum(fz)

        tl.store(out_f_dst + atom_i * 3 + 0, acc_fx)
        tl.store(out_f_dst + atom_i * 3 + 1, acc_fy)
        tl.store(out_f_dst + atom_i * 3 + 2, acc_fz)

    @triton.jit(do_not_specialize=("N_PAD", "E_PAD"))
    def k6_edge_force_atomic_csr(
        fi_ptr,
        all_row_ptr,  # (M, N_PAD + 1)
        all_src,  # (M, E_PAD)
        all_cp,  # (M, E_PAD)
        all_inv_r,  # (M, E_PAD)
        all_ux,  # (M, E_PAD)
        all_uy,  # (M, E_PAD)
        all_uz,  # (M, E_PAD)
        all_chi,  # (M, E_PAD)
        all_dchi,  # (M, E_PAD)
        buf_rad,  # (E_PAD, C)
        buf_drad,  # (E_PAD, C)
        scale_ptr,  # (P_PAD, C)
        shift_ptr,  # (P_PAD, C)
        gS_ptr,  # (N_PAD, MOMENT_W)
        gd0_ptr,  # (N_PAD,)
        gdp_ptr,  # (N_PAD,)
        out_forces,  # (N_PAD, 3) pre-zeroed in k1!
        N_PAD,
        E_PAD,
        BLOCK_E: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        MOMENT_W: tl.constexpr,
    ):
        """Fused CSR per-edge force + direct atomic_add to forces[dst]/forces[src]."""
        atom_i = tl.program_id(0)
        fi = tl.load(fi_ptr).to(tl.int64)
        rp_base = fi * (N_PAD + 1)
        e_base = fi * E_PAD
        e_start = tl.load(all_row_ptr + rp_base + atom_i)
        e_end = tl.load(all_row_ptr + rp_base + atom_i + 1)

        gs_base = gS_ptr + atom_i * MOMENT_W
        gd0 = tl.load(gd0_ptr + atom_i)
        gdp = tl.load(gdp_ptr + atom_i)

        acc_fx = 0.0
        acc_fy = 0.0
        acc_fz = 0.0
        re = tl.arange(0, BLOCK_E)

        for e_off in range(e_start, e_end, BLOCK_E):
            e_idx = e_off + re
            em = e_idx < e_end
            g_e = e_base + tl.where(em, e_idx, 0)

            src = tl.load(all_src + g_e, mask=em, other=0)
            cp = tl.load(all_cp + g_e, mask=em, other=0)
            inv_r = tl.load(all_inv_r + g_e, mask=em, other=1.0)
            ux = tl.load(all_ux + g_e, mask=em, other=0.0)
            uy = tl.load(all_uy + g_e, mask=em, other=0.0)
            uz = tl.load(all_uz + g_e, mask=em, other=0.0)
            chi = tl.load(all_chi + g_e, mask=em, other=0.0)
            dchi = tl.load(all_dchi + g_e, mask=em, other=0.0)

            sqn = ux * ux + uy * uy + uz * uz
            b2_0 = _SQRT3 * ux * uy
            b2_1 = _SQRT3 * uy * uz
            b2_2 = 0.5 * (3.0 * uz * uz - sqn)
            b2_3 = _SQRT3 * ux * uz
            b2_4 = (0.5 * _SQRT3) * (ux * ux - uy * uy)

            dE_dr = (2.0 * chi * gd0 + 4.0 * chi * chi * chi * gdp) * dchi
            q1_0 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q1_1 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q1_2 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_0 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_1 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_2 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_3 = tl.zeros((BLOCK_E,), dtype=tl.float32)
            q2_4 = tl.zeros((BLOCK_E,), dtype=tl.float32)

            # Channels 0..C2-1 (couple to l=0, l=1 and l=2)
            for c in tl.static_range(C2):
                rad_c = tl.load(buf_rad + e_idx * C + c, mask=em, other=0.0)
                drad_c = tl.load(buf_drad + e_idx * C + c, mask=em, other=0.0)
                sc_c = tl.load(scale_ptr + cp * C + c, mask=em, other=0.0)
                sh_c = tl.load(shift_ptr + cp * C + c, mask=em, other=0.0)
                amp_raw = rad_c * sc_c + sh_c
                phi_c = amp_raw * chi
                g1_0 = tl.load(gs_base + C + c)
                g1_1 = tl.load(gs_base + C + C1 + c)
                g1_2 = tl.load(gs_base + C + 2 * C1 + c)
                g2_0 = tl.load(gs_base + C + 3 * C1 + c)
                g2_1 = tl.load(gs_base + C + 3 * C1 + C2 + c)
                g2_2 = tl.load(gs_base + C + 3 * C1 + 2 * C2 + c)
                g2_3 = tl.load(gs_base + C + 3 * C1 + 3 * C2 + c)
                g2_4 = tl.load(gs_base + C + 3 * C1 + 4 * C2 + c)
                s_ang = (
                    g1_0 * ux
                    + g1_1 * uy
                    + g1_2 * uz
                    + g2_0 * b2_0
                    + g2_1 * b2_1
                    + g2_2 * b2_2
                    + g2_3 * b2_3
                    + g2_4 * b2_4
                )
                gs0_c = tl.load(gs_base + c)
                dE_dr += (gs0_c + chi * s_ang) * (
                    chi * sc_c * drad_c + dchi * amp_raw
                ) + phi_c * s_ang * dchi
                c_phi = chi * phi_c
                q1_0 += c_phi * g1_0
                q1_1 += c_phi * g1_1
                q1_2 += c_phi * g1_2
                q2_0 += c_phi * g2_0
                q2_1 += c_phi * g2_1
                q2_2 += c_phi * g2_2
                q2_3 += c_phi * g2_3
                q2_4 += c_phi * g2_4

            # Channels C2..C1-1 (couple to l=0 and l=1)
            for c in tl.static_range(C2, C1):
                rad_c = tl.load(buf_rad + e_idx * C + c, mask=em, other=0.0)
                drad_c = tl.load(buf_drad + e_idx * C + c, mask=em, other=0.0)
                sc_c = tl.load(scale_ptr + cp * C + c, mask=em, other=0.0)
                sh_c = tl.load(shift_ptr + cp * C + c, mask=em, other=0.0)
                amp_raw = rad_c * sc_c + sh_c
                phi_c = amp_raw * chi
                g1_0 = tl.load(gs_base + C + c)
                g1_1 = tl.load(gs_base + C + C1 + c)
                g1_2 = tl.load(gs_base + C + 2 * C1 + c)
                s_ang = g1_0 * ux + g1_1 * uy + g1_2 * uz
                gs0_c = tl.load(gs_base + c)
                dE_dr += (gs0_c + chi * s_ang) * (
                    chi * sc_c * drad_c + dchi * amp_raw
                ) + phi_c * s_ang * dchi
                c_phi = chi * phi_c
                q1_0 += c_phi * g1_0
                q1_1 += c_phi * g1_1
                q1_2 += c_phi * g1_2

            # Channels C1..C-1 (l=0 only)
            for c in tl.static_range(C1, C):
                rad_c = tl.load(buf_rad + e_idx * C + c, mask=em, other=0.0)
                drad_c = tl.load(buf_drad + e_idx * C + c, mask=em, other=0.0)
                sc_c = tl.load(scale_ptr + cp * C + c, mask=em, other=0.0)
                sh_c = tl.load(shift_ptr + cp * C + c, mask=em, other=0.0)
                gs0_c = tl.load(gs_base + c)
                dE_dr += gs0_c * (chi * sc_c * drad_c + dchi * (rad_c * sc_c + sh_c))

            gux = q1_0 + _SQRT3 * uy * q2_0 - ux * q2_2 + _SQRT3 * uz * q2_3 + _SQRT3 * ux * q2_4
            guy = q1_1 + _SQRT3 * ux * q2_0 + _SQRT3 * uz * q2_1 - uy * q2_2 - _SQRT3 * uy * q2_4
            guz = q1_2 + _SQRT3 * uy * q2_1 + 2.0 * uz * q2_2 + _SQRT3 * ux * q2_3
            gu_dot_u = gux * ux + guy * uy + guz * uz

            fx = tl.where(em, dE_dr * ux + (gux - gu_dot_u * ux) * inv_r, 0.0)
            fy = tl.where(em, dE_dr * uy + (guy - gu_dot_u * uy) * inv_r, 0.0)
            fz = tl.where(em, dE_dr * uz + (guz - gu_dot_u * uz) * inv_r, 0.0)

            tl.atomic_add(out_forces + src * 3 + 0, -fx, mask=em)
            tl.atomic_add(out_forces + src * 3 + 1, -fy, mask=em)
            tl.atomic_add(out_forces + src * 3 + 2, -fz, mask=em)
            acc_fx += tl.sum(fx)
            acc_fy += tl.sum(fy)
            acc_fz += tl.sum(fz)

        tl.atomic_add(out_forces + atom_i * 3 + 0, acc_fx)
        tl.atomic_add(out_forces + atom_i * 3 + 1, acc_fy)
        tl.atomic_add(out_forces + atom_i * 3 + 2, acc_fz)

    @triton.jit(do_not_specialize=("N_PAD", "E_PAD"))
    def k6b_src_force_csc(
        fi_ptr,
        all_amask,  # (M, N_PAD)
        all_src_row_ptr,  # (M, N_PAD + 1)
        all_src_eidx,  # (M, E_PAD)
        buf_fe,  # (E_PAD, 3)
        f_dst_ptr,  # (N_PAD, 3)
        out_forces,  # (N_PAD, 3)
        N_PAD,
        E_PAD,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-atomic CSC reduction: forces[i] = (f_dst[i] - sum_{src=i} f_e) * amask[i]."""
        atom_i = tl.program_id(0)
        fi = tl.load(fi_ptr).to(tl.int64)
        rp_base = fi * (N_PAD + 1)
        e_base = fi * E_PAD
        amask = tl.load(all_amask + fi * N_PAD + atom_i)
        s_start = tl.load(all_src_row_ptr + rp_base + atom_i)
        s_end = tl.load(all_src_row_ptr + rp_base + atom_i + 1)

        acc_sx = 0.0
        acc_sy = 0.0
        acc_sz = 0.0
        re = tl.arange(0, BLOCK_E)
        for off in range(s_start, s_end, BLOCK_E):
            idx = off + re
            em = idx < s_end
            e_id = tl.load(all_src_eidx + e_base + tl.where(em, idx, 0), mask=em, other=0)
            acc_sx += tl.sum(tl.load(buf_fe + e_id * 3 + 0, mask=em, other=0.0))
            acc_sy += tl.sum(tl.load(buf_fe + e_id * 3 + 1, mask=em, other=0.0))
            acc_sz += tl.sum(tl.load(buf_fe + e_id * 3 + 2, mask=em, other=0.0))

        fx = (tl.load(f_dst_ptr + atom_i * 3 + 0) - acc_sx) * amask
        fy = (tl.load(f_dst_ptr + atom_i * 3 + 1) - acc_sy) * amask
        fz = (tl.load(f_dst_ptr + atom_i * 3 + 2) - acc_sz) * amask
        tl.store(out_forces + atom_i * 3 + 0, fx)
        tl.store(out_forces + atom_i * 3 + 1, fy)
        tl.store(out_forces + atom_i * 3 + 2, fz)

    @triton.jit(do_not_specialize=("N_PAD",))
    def k6c_loss_and_gf(
        fi_ptr,
        all_amask,  # (M, N_PAD)
        all_f,  # (M, N_PAD, 3)
        atom_e_ptr,  # (N_PAD,)
        forces_ptr,  # (N_PAD, 3)
        e_lbl_ptr,
        inv_ne_ptr,
        inv_n_ptr,
        inv_3n_ptr,
        fe_ptr,
        ff_ptr,
        pe_ptr,
        pf_ptr,
        out_e_pred,
        out_loss,
        out_mse_e,
        out_mse_f,
        out_alpha_e,
        out_gf,  # (N_PAD, 3)
        N_PAD,
    ):
        """Single-block shape-agnostic EnergyLoss + upstream scalar alpha_E & force adjoint G_F."""
        fi = tl.load(fi_ptr).to(tl.int64)
        n_base = fi * N_PAD
        r128 = tl.arange(0, 128)

        e_pred = 0.0
        sf_sum = 0.0
        inv_3n = tl.load(inv_3n_ptr)
        ff = tl.load(ff_ptr)
        pf = tl.load(pf_ptr)
        c_gf = 2.0 * ff * pf * inv_3n

        for n0 in range(0, N_PAD, 128):
            rn = n0 + r128
            nm = rn < N_PAD
            amask = tl.load(all_amask + n_base + rn, mask=nm, other=0.0)
            e_pred += tl.sum(tl.load(atom_e_ptr + rn, mask=nm, other=0.0))

            fx = tl.load(forces_ptr + rn * 3 + 0, mask=nm, other=0.0)
            fy = tl.load(forces_ptr + rn * 3 + 1, mask=nm, other=0.0)
            fz = tl.load(forces_ptr + rn * 3 + 2, mask=nm, other=0.0)
            flx = tl.load(all_f + (n_base + rn) * 3 + 0, mask=nm, other=0.0)
            fly = tl.load(all_f + (n_base + rn) * 3 + 1, mask=nm, other=0.0)
            flz = tl.load(all_f + (n_base + rn) * 3 + 2, mask=nm, other=0.0)
            dfx = (fx - flx) * amask
            dfy = (fy - fly) * amask
            dfz = (fz - flz) * amask
            sf_sum += tl.sum(dfx * dfx + dfy * dfy + dfz * dfz)
            tl.store(out_gf + rn * 3 + 0, c_gf * dfx, mask=nm)
            tl.store(out_gf + rn * 3 + 1, c_gf * dfy, mask=nm)
            tl.store(out_gf + rn * 3 + 2, c_gf * dfz, mask=nm)

        tl.store(out_e_pred, e_pred)
        e_lbl = tl.load(e_lbl_ptr)
        inv_ne = tl.load(inv_ne_ptr)
        inv_n = tl.load(inv_n_ptr)
        fe = tl.load(fe_ptr)
        pe = tl.load(pe_ptr)

        de = e_pred - e_lbl
        se = de * de
        loss_e = fe * pe * se * inv_ne
        alpha_e = 2.0 * fe * pe * inv_ne * de
        sf = sf_sum * inv_3n
        loss_f = ff * pf * sf

        tl.store(out_alpha_e, alpha_e)
        tl.store(out_loss, loss_e + loss_f)
        tl.store(out_mse_e, se * inv_n * inv_n)
        tl.store(out_mse_f, sf)

    @triton.jit(do_not_specialize=("N_PAD", "E_PAD"))
    def k7_edge_jvp_csr(
        fi_ptr,
        all_row_ptr,  # (M, N_PAD + 1)
        all_inv_div0,  # (M, N_PAD)
        all_inv_divp,  # (M, N_PAD)
        all_src,  # (M, E_PAD)
        all_cp,  # (M, E_PAD)
        all_inv_r,  # (M, E_PAD)
        all_ux,  # (M, E_PAD)
        all_uy,  # (M, E_PAD)
        all_uz,  # (M, E_PAD)
        all_chi,  # (M, E_PAD)
        all_dchi,  # (M, E_PAD)
        buf_rad,  # (E_PAD, C)
        buf_drad,  # (E_PAD, C)
        scale_ptr,  # (P_PAD, C)
        shift_ptr,  # (P_PAD, C)
        moments_ptr,  # (N_PAD, MOMENT_W)
        gf_ptr,  # (N_PAD, 3)
        out_dot_M,  # (N_PAD, MOMENT_W)
        out_dot_D,  # (N_PAD, 2)
        N_PAD,
        E_PAD,
        BLOCK_E: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        MOMENT_W: tl.constexpr,
        N_RADIAL: tl.constexpr,
        RAD_HID: tl.constexpr,
        RAD_GATE: tl.constexpr,
        NR_PAD: tl.constexpr,
        RH_PAD: tl.constexpr,
        C_PAD: tl.constexpr,
    ):
        """Exact CSR JVP of (moments, divisors) along edge tangent v_e = G_F[dst] - G_F[src]."""
        atom_i = tl.program_id(0)
        fi = tl.load(fi_ptr).to(tl.int64)
        rp_base = fi * (N_PAD + 1)
        n_base = fi * N_PAD
        e_base = fi * E_PAD
        e_start = tl.load(all_row_ptr + rp_base + atom_i)
        e_end = tl.load(all_row_ptr + rp_base + atom_i + 1)

        gfx_i = tl.load(gf_ptr + atom_i * 3 + 0)
        gfy_i = tl.load(gf_ptr + atom_i * 3 + 1)
        gfz_i = tl.load(gf_ptr + atom_i * 3 + 2)

        acc_dot_S = tl.zeros((16, C_PAD), dtype=tl.float32)
        acc_dot_d0 = 0.0
        acc_dot_dp = 0.0

        re = tl.arange(0, BLOCK_E)
        row16 = tl.arange(0, 16)
        rc = tl.arange(0, C_PAD)
        cmC = rc < C

        for e_off in range(e_start, e_end, BLOCK_E):
            e_idx = e_off + re
            em = e_idx < e_end
            g_e = e_base + tl.where(em, e_idx, 0)

            src = tl.load(all_src + g_e, mask=em, other=0)
            cp = tl.load(all_cp + g_e, mask=em, other=0)
            inv_r = tl.load(all_inv_r + g_e, mask=em, other=1.0)
            ux = tl.load(all_ux + g_e, mask=em, other=0.0)
            uy = tl.load(all_uy + g_e, mask=em, other=0.0)
            uz = tl.load(all_uz + g_e, mask=em, other=0.0)
            chi = tl.load(all_chi + g_e, mask=em, other=0.0)
            dchi = tl.load(all_dchi + g_e, mask=em, other=0.0)

            vx = gfx_i - tl.load(gf_ptr + src * 3 + 0, mask=em, other=0.0)
            vy = gfy_i - tl.load(gf_ptr + src * 3 + 1, mask=em, other=0.0)
            vz = gfz_i - tl.load(gf_ptr + src * 3 + 2, mask=em, other=0.0)

            dot_r = vx * ux + vy * uy + vz * uz
            dux = (vx - dot_r * ux) * inv_r
            duy = (vy - dot_r * uy) * inv_r
            duz = (vz - dot_r * uz) * inv_r
            dot_chi = dchi * dot_r

            acc_dot_d0 += tl.sum(tl.where(em, 2.0 * chi * dot_chi, 0.0))
            acc_dot_dp += tl.sum(tl.where(em, 4.0 * chi * chi * chi * dot_chi, 0.0))

            rad = tl.load(
                buf_rad + e_idx[:, None] * C + rc[None, :],
                mask=em[:, None] & cmC[None, :],
                other=0.0,
            )
            drad = tl.load(
                buf_drad + e_idx[:, None] * C + rc[None, :],
                mask=em[:, None] & cmC[None, :],
                other=0.0,
            )
            sc = tl.load(
                scale_ptr + cp[:, None] * C + rc[None, :],
                mask=em[:, None] & cmC[None, :],
                other=0.0,
            )
            sh = tl.load(
                shift_ptr + cp[:, None] * C + rc[None, :],
                mask=em[:, None] & cmC[None, :],
                other=0.0,
            )

            amp_raw = rad * sc + sh
            phi = tl.where(em[:, None] & cmC[None, :], amp_raw * chi[:, None], 0.0)
            dot_phi = tl.where(
                em[:, None] & cmC[None, :],
                (chi[:, None] * sc * drad + dchi[:, None] * amp_raw) * dot_r[:, None],
                0.0,
            )

            sqn = ux * ux + uy * uy + uz * uz
            b2_0 = _SQRT3 * ux * uy
            b2_1 = _SQRT3 * uy * uz
            b2_2 = 0.5 * (3.0 * uz * uz - sqn)
            b2_3 = _SQRT3 * ux * uz
            b2_4 = (0.5 * _SQRT3) * (ux * ux - uy * uy)

            dot_sqn_half = ux * dux + uy * duy + uz * duz
            db2_0 = _SQRT3 * (dux * uy + ux * duy)
            db2_1 = _SQRT3 * (duy * uz + uy * duz)
            db2_2 = 3.0 * uz * duz - dot_sqn_half
            db2_3 = _SQRT3 * (dux * uz + ux * duz)
            db2_4 = _SQRT3 * (ux * dux - uy * duy)

            r_col = row16[:, None]
            H = tl.where(r_col == 0, 1.0, 0.0)
            H = tl.where(r_col == 1, chi[None, :] * ux[None, :], H)
            H = tl.where(r_col == 2, chi[None, :] * uy[None, :], H)
            H = tl.where(r_col == 3, chi[None, :] * uz[None, :], H)
            H = tl.where(r_col == 4, chi[None, :] * b2_0[None, :], H)
            H = tl.where(r_col == 5, chi[None, :] * b2_1[None, :], H)
            H = tl.where(r_col == 6, chi[None, :] * b2_2[None, :], H)
            H = tl.where(r_col == 7, chi[None, :] * b2_3[None, :], H)
            H = tl.where(r_col == 8, chi[None, :] * b2_4[None, :], H)
            H = tl.where(em[None, :], H, 0.0)

            dH = tl.zeros((16, BLOCK_E), dtype=tl.float32)
            dH = tl.where(r_col == 1, (dot_chi * ux + chi * dux)[None, :], dH)
            dH = tl.where(r_col == 2, (dot_chi * uy + chi * duy)[None, :], dH)
            dH = tl.where(r_col == 3, (dot_chi * uz + chi * duz)[None, :], dH)
            dH = tl.where(r_col == 4, (dot_chi * b2_0 + chi * db2_0)[None, :], dH)
            dH = tl.where(r_col == 5, (dot_chi * b2_1 + chi * db2_1)[None, :], dH)
            dH = tl.where(r_col == 6, (dot_chi * b2_2 + chi * db2_2)[None, :], dH)
            dH = tl.where(r_col == 7, (dot_chi * b2_3 + chi * db2_3)[None, :], dH)
            dH = tl.where(r_col == 8, (dot_chi * b2_4 + chi * db2_4)[None, :], dH)
            dH = tl.where(em[None, :], dH, 0.0)

            acc_dot_S += tl.dot(H, dot_phi, input_precision="ieee") + tl.dot(
                dH, phi, input_precision="ieee"
            )

        inv_d0 = tl.load(all_inv_div0 + n_base + atom_i)
        inv_dp = tl.load(all_inv_divp + n_base + atom_i)
        dot_D0 = 0.5 * acc_dot_d0 * inv_d0
        dot_Dp = 0.5 * acc_dot_dp * inv_dp
        tl.store(out_dot_D + atom_i * 2 + 0, dot_D0)
        tl.store(out_dot_D + atom_i * 2 + 1, dot_Dp)

        # dot_M = (dot_S - M * dot_D) * inv_div
        m_base = moments_ptr + atom_i * MOMENT_W
        dm_base = out_dot_M + atom_i * MOMENT_W
        r_m = row16[:, None]
        c_m = rc[None, :]

        # scalar block: row 0, cols 0..C-1
        m_scalar = tl.load(m_base + r_m * 0 + c_m, mask=(r_m == 0) & (c_m < C), other=0.0)
        # degree-1 block: rows 1..3 (harmonics h = r_m - 1), cols 0..C1-1
        m_d1 = tl.load(
            m_base + (C + (r_m - 1) * C1 + c_m),
            mask=(r_m >= 1) & (r_m <= 3) & (c_m < C1),
            other=0.0,
        )
        # degree-2 block: rows 4..8 (harmonics h = r_m - 4), cols 0..C2-1
        m_d2 = tl.load(
            m_base + (C + 3 * C1 + (r_m - 4) * C2 + c_m),
            mask=(r_m >= 4) & (r_m <= 8) & (c_m < C2),
            other=0.0,
        )
        m_mat = tl.where(r_m == 0, m_scalar, tl.where((r_m >= 1) & (r_m <= 3), m_d1, m_d2))

        dD_row = tl.where(row16 == 0, dot_D0, dot_Dp)
        inv_row = tl.where(row16 == 0, inv_d0, inv_dp)
        dot_M_mat = (acc_dot_S - m_mat * dD_row[:, None]) * inv_row[:, None]

        tl.store(dm_base + r_m * 0 + c_m, dot_M_mat, mask=(r_m == 0) & (c_m < C))
        tl.store(
            dm_base + (C + (r_m - 1) * C1 + c_m),
            dot_M_mat,
            mask=(r_m >= 1) & (r_m <= 3) & (c_m < C1),
        )
        tl.store(
            dm_base + (C + 3 * C1 + (r_m - 4) * C2 + c_m),
            dot_M_mat,
            mask=(r_m >= 4) & (r_m <= 8) & (c_m < C2),
        )

    @triton.jit(do_not_specialize=("N_PAD",))
    def k8a_readout_jvp(
        moments_ptr,  # (N_PAD, MOMENT_W)
        dot_M_ptr,  # (N_PAD, MOMENT_W)
        dot_D_ptr,  # (N_PAD, 2)
        a1_ptr,  # (C1, C1)
        a2_ptr,  # (C2, C2)
        p2_ptr,  # (C2, K2)
        p1_ptr,  # (C1, K1) degree-1 probe matrix (or 1-elem dummy)
        inv_std_ptr,  # (DIM_OUT,)
        out_dot_df,  # (N_PAD, DIM_OUT)
        out_P,  # (N_PAD, 5 * K2)  saved degree-2 P for k9a/k9b
        out_dP,  # (N_PAD, 5 * K2)  saved degree-2 dP for k9a/k9b
        N_PAD,
        BLOCK_N: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        MOMENT_W: tl.constexpr,
        DIM_OUT: tl.constexpr,
        HAS_P1: tl.constexpr,
        GRAM1_OFF: tl.constexpr,
        GRAM1_SIZE: tl.constexpr,
        GRAM2_OFF: tl.constexpr,
        GRAM2_SIZE: tl.constexpr,
        BISPEC_OFF: tl.constexpr,
        QUARTIC_OFF: tl.constexpr,
        DIV_OFF: tl.constexpr,
        TEBD_OFF: tl.constexpr,
        V_PAD: tl.constexpr,
        K_PAD: tl.constexpr,
    ):
        """Atom-local exact forward-mode JVP of InvariantReadout: (dot_M, dot_D) -> dot_df."""
        pid = tl.program_id(0)
        ri = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = ri < N_PAD
        m_off = ri * MOMENT_W
        df_off = ri * DIM_OUT

        # Cols 0..C-1: scalar moments
        for c in tl.static_range(C):
            dv = tl.load(dot_M_ptr + m_off + c, mask=nm, other=0.0)
            tl.store(out_dot_df + df_off + c, dv * tl.load(inv_std_ptr + c), mask=nm)

        # V = M1 @ (I+A1), dV = dot_M1 @ (I+A1)
        rC1 = tl.arange(0, V_PAD)
        cm1 = rC1 < C1
        vx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        vy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        vz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        dvx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        dvy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        dvz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        for k in tl.static_range(C1):
            mx = tl.load(moments_ptr + m_off + C + k, mask=nm, other=0.0)
            my = tl.load(moments_ptr + m_off + C + C1 + k, mask=nm, other=0.0)
            mz = tl.load(moments_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)
            dmx = tl.load(dot_M_ptr + m_off + C + k, mask=nm, other=0.0)
            dmy = tl.load(dot_M_ptr + m_off + C + C1 + k, mask=nm, other=0.0)
            dmz = tl.load(dot_M_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)
            wr = tl.load(a1_ptr + k * C1 + rC1, mask=cm1, other=0.0) + tl.where(rC1 == k, 1.0, 0.0)
            vx += mx[:, None] * wr[None, :]
            vy += my[:, None] * wr[None, :]
            vz += mz[:, None] * wr[None, :]
            dvx += dmx[:, None] * wr[None, :]
            dvy += dmy[:, None] * wr[None, :]
            dvz += dmz[:, None] * wr[None, :]

        # Cols GRAM1_OFF..: Gram1 JVP over all C1 aligned vectors
        for a in tl.static_range(C1):
            va_x = tl.sum(tl.where(rC1 == a, vx, 0.0), axis=1)
            va_y = tl.sum(tl.where(rC1 == a, vy, 0.0), axis=1)
            va_z = tl.sum(tl.where(rC1 == a, vz, 0.0), axis=1)
            dva_x = tl.sum(tl.where(rC1 == a, dvx, 0.0), axis=1)
            dva_y = tl.sum(tl.where(rC1 == a, dvy, 0.0), axis=1)
            dva_z = tl.sum(tl.where(rC1 == a, dvz, 0.0), axis=1)
            for b in tl.static_range(a, C1):
                fidx = a * C1 - a * (a - 1) // 2 + (b - a)
                vb_x = tl.sum(tl.where(rC1 == b, vx, 0.0), axis=1)
                vb_y = tl.sum(tl.where(rC1 == b, vy, 0.0), axis=1)
                vb_z = tl.sum(tl.where(rC1 == b, vz, 0.0), axis=1)
                dvb_x = tl.sum(tl.where(rC1 == b, dvx, 0.0), axis=1)
                dvb_y = tl.sum(tl.where(rC1 == b, dvy, 0.0), axis=1)
                dvb_z = tl.sum(tl.where(rC1 == b, dvz, 0.0), axis=1)
                if a == b:
                    gval = 2.0 * (va_x * dva_x + va_y * dva_y + va_z * dva_z)
                else:
                    gval = _SQRT2 * (
                        dva_x * vb_x
                        + dva_y * vb_y
                        + dva_z * vb_z
                        + va_x * dvb_x
                        + va_y * dvb_y
                        + va_z * dvb_z
                    )
                tl.store(
                    out_dot_df + df_off + GRAM1_OFF + fidx,
                    gval * tl.load(inv_std_ptr + GRAM1_OFF + fidx),
                    mask=nm,
                )

        # Probes: degree-1 probe JVP
        if HAS_P1:
            pc = tl.load(p1_ptr + rC1 * K1 + 0, mask=cm1, other=0.0)
            pr0x = tl.sum(vx * pc[None, :], axis=1)
            pr0y = tl.sum(vy * pc[None, :], axis=1)
            pr0z = tl.sum(vz * pc[None, :], axis=1)
            dpr0x = tl.sum(dvx * pc[None, :], axis=1)
            dpr0y = tl.sum(dvy * pc[None, :], axis=1)
            dpr0z = tl.sum(dvz * pc[None, :], axis=1)
            pc = tl.load(p1_ptr + rC1 * K1 + 1, mask=cm1, other=0.0)
            pr1x = tl.sum(vx * pc[None, :], axis=1)
            pr1y = tl.sum(vy * pc[None, :], axis=1)
            pr1z = tl.sum(vz * pc[None, :], axis=1)
            dpr1x = tl.sum(dvx * pc[None, :], axis=1)
            dpr1y = tl.sum(dvy * pc[None, :], axis=1)
            dpr1z = tl.sum(dvz * pc[None, :], axis=1)
            pc = tl.load(p1_ptr + rC1 * K1 + 2, mask=cm1, other=0.0)
            pr2x = tl.sum(vx * pc[None, :], axis=1)
            pr2y = tl.sum(vy * pc[None, :], axis=1)
            pr2z = tl.sum(vz * pc[None, :], axis=1)
            dpr2x = tl.sum(dvx * pc[None, :], axis=1)
            dpr2y = tl.sum(dvy * pc[None, :], axis=1)
            dpr2z = tl.sum(dvz * pc[None, :], axis=1)
            pc = tl.load(p1_ptr + rC1 * K1 + 3, mask=cm1, other=0.0)
            pr3x = tl.sum(vx * pc[None, :], axis=1)
            pr3y = tl.sum(vy * pc[None, :], axis=1)
            pr3z = tl.sum(vz * pc[None, :], axis=1)
            dpr3x = tl.sum(dvx * pc[None, :], axis=1)
            dpr3y = tl.sum(dvy * pc[None, :], axis=1)
            dpr3z = tl.sum(dvz * pc[None, :], axis=1)
        else:
            pr0x = tl.sum(tl.where(rC1 == 0, vx, 0.0), axis=1)
            pr0y = tl.sum(tl.where(rC1 == 0, vy, 0.0), axis=1)
            pr0z = tl.sum(tl.where(rC1 == 0, vz, 0.0), axis=1)
            pr1x = tl.sum(tl.where(rC1 == 1, vx, 0.0), axis=1)
            pr1y = tl.sum(tl.where(rC1 == 1, vy, 0.0), axis=1)
            pr1z = tl.sum(tl.where(rC1 == 1, vz, 0.0), axis=1)
            pr2x = tl.sum(tl.where(rC1 == 2, vx, 0.0), axis=1)
            pr2y = tl.sum(tl.where(rC1 == 2, vy, 0.0), axis=1)
            pr2z = tl.sum(tl.where(rC1 == 2, vz, 0.0), axis=1)
            pr3x = tl.sum(tl.where(rC1 == 3, vx, 0.0), axis=1)
            pr3y = tl.sum(tl.where(rC1 == 3, vy, 0.0), axis=1)
            pr3z = tl.sum(tl.where(rC1 == 3, vz, 0.0), axis=1)
            dpr0x = tl.sum(tl.where(rC1 == 0, dvx, 0.0), axis=1)
            dpr0y = tl.sum(tl.where(rC1 == 0, dvy, 0.0), axis=1)
            dpr0z = tl.sum(tl.where(rC1 == 0, dvz, 0.0), axis=1)
            dpr1x = tl.sum(tl.where(rC1 == 1, dvx, 0.0), axis=1)
            dpr1y = tl.sum(tl.where(rC1 == 1, dvy, 0.0), axis=1)
            dpr1z = tl.sum(tl.where(rC1 == 1, dvz, 0.0), axis=1)
            dpr2x = tl.sum(tl.where(rC1 == 2, dvx, 0.0), axis=1)
            dpr2y = tl.sum(tl.where(rC1 == 2, dvy, 0.0), axis=1)
            dpr2z = tl.sum(tl.where(rC1 == 2, dvz, 0.0), axis=1)
            dpr3x = tl.sum(tl.where(rC1 == 3, dvx, 0.0), axis=1)
            dpr3y = tl.sum(tl.where(rC1 == 3, dvy, 0.0), axis=1)
            dpr3z = tl.sum(tl.where(rC1 == 3, dvz, 0.0), axis=1)

        # T, dT -> Gram2 JVP + degree-2 P, dP
        dg2_00 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_01 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_02 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_03 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_11 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_12 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_13 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_22 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_23 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dg2_33 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        p0_0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p0_1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p0_2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p0_3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p0_4 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p1_4 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp0_0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp1_0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp0_1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp1_1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp0_2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp1_2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp0_3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp1_3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp0_4 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dp1_4 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        p2_00 = tl.load(p2_ptr + 0)
        p2_01 = tl.load(p2_ptr + 1)
        p2_10 = tl.load(p2_ptr + 2)
        p2_11 = tl.load(p2_ptr + 3)
        p2_20 = tl.load(p2_ptr + 4)
        p2_21 = tl.load(p2_ptr + 5)
        p2_30 = tl.load(p2_ptr + 6)
        p2_31 = tl.load(p2_ptr + 7)

        a2_00 = 1.0 + tl.load(a2_ptr + 0)
        a2_10 = tl.load(a2_ptr + 4)
        a2_20 = tl.load(a2_ptr + 8)
        a2_30 = tl.load(a2_ptr + 12)
        a2_01 = tl.load(a2_ptr + 1)
        a2_11 = 1.0 + tl.load(a2_ptr + 5)
        a2_21 = tl.load(a2_ptr + 9)
        a2_31 = tl.load(a2_ptr + 13)
        a2_02 = tl.load(a2_ptr + 2)
        a2_12 = tl.load(a2_ptr + 6)
        a2_22 = 1.0 + tl.load(a2_ptr + 10)
        a2_32 = tl.load(a2_ptr + 14)
        a2_03 = tl.load(a2_ptr + 3)
        a2_13 = tl.load(a2_ptr + 7)
        a2_23 = tl.load(a2_ptr + 11)
        a2_33 = 1.0 + tl.load(a2_ptr + 15)

        for m_idx in tl.static_range(5):
            b2 = m_off + C + 3 * C1 + m_idx * C2
            m0 = tl.load(moments_ptr + b2 + 0, mask=nm, other=0.0)
            dm0 = tl.load(dot_M_ptr + b2 + 0, mask=nm, other=0.0)
            m1 = tl.load(moments_ptr + b2 + 1, mask=nm, other=0.0)
            dm1 = tl.load(dot_M_ptr + b2 + 1, mask=nm, other=0.0)
            m2 = tl.load(moments_ptr + b2 + 2, mask=nm, other=0.0)
            dm2 = tl.load(dot_M_ptr + b2 + 2, mask=nm, other=0.0)
            m3 = tl.load(moments_ptr + b2 + 3, mask=nm, other=0.0)
            dm3 = tl.load(dot_M_ptr + b2 + 3, mask=nm, other=0.0)

            t0 = m0 * a2_00 + m1 * a2_10 + m2 * a2_20 + m3 * a2_30
            dt0 = dm0 * a2_00 + dm1 * a2_10 + dm2 * a2_20 + dm3 * a2_30
            t1 = m0 * a2_01 + m1 * a2_11 + m2 * a2_21 + m3 * a2_31
            dt1 = dm0 * a2_01 + dm1 * a2_11 + dm2 * a2_21 + dm3 * a2_31
            t2 = m0 * a2_02 + m1 * a2_12 + m2 * a2_22 + m3 * a2_32
            dt2 = dm0 * a2_02 + dm1 * a2_12 + dm2 * a2_22 + dm3 * a2_32
            t3 = m0 * a2_03 + m1 * a2_13 + m2 * a2_23 + m3 * a2_33
            dt3 = dm0 * a2_03 + dm1 * a2_13 + dm2 * a2_23 + dm3 * a2_33

            dg2_00 += 2.0 * t0 * dt0
            dg2_01 += dt0 * t1 + t0 * dt1
            dg2_02 += dt0 * t2 + t0 * dt2
            dg2_03 += dt0 * t3 + t0 * dt3
            dg2_11 += 2.0 * t1 * dt1
            dg2_12 += dt1 * t2 + t1 * dt2
            dg2_13 += dt1 * t3 + t1 * dt3
            dg2_22 += 2.0 * t2 * dt2
            dg2_23 += dt2 * t3 + t2 * dt3
            dg2_33 += 2.0 * t3 * dt3

            pb0 = t0 * p2_00 + t1 * p2_10 + t2 * p2_20 + t3 * p2_30
            dpb0 = dt0 * p2_00 + dt1 * p2_10 + dt2 * p2_20 + dt3 * p2_30
            pb1 = t0 * p2_01 + t1 * p2_11 + t2 * p2_21 + t3 * p2_31
            dpb1 = dt0 * p2_01 + dt1 * p2_11 + dt2 * p2_21 + dt3 * p2_31
            if m_idx == 0:
                p0_0 = pb0
                p1_0 = pb1
                dp0_0 = dpb0
                dp1_0 = dpb1
            elif m_idx == 1:
                p0_1 = pb0
                p1_1 = pb1
                dp0_1 = dpb0
                dp1_1 = dpb1
            elif m_idx == 2:
                p0_2 = pb0
                p1_2 = pb1
                dp0_2 = dpb0
                dp1_2 = dpb1
            elif m_idx == 3:
                p0_3 = pb0
                p1_3 = pb1
                dp0_3 = dpb0
                dp1_3 = dpb1
            else:
                p0_4 = pb0
                p1_4 = pb1
                dp0_4 = dpb0
                dp1_4 = dpb1

        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 0,
            dg2_00 * tl.load(inv_std_ptr + GRAM2_OFF + 0),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 1,
            (_SQRT2 * dg2_01) * tl.load(inv_std_ptr + GRAM2_OFF + 1),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 2,
            (_SQRT2 * dg2_02) * tl.load(inv_std_ptr + GRAM2_OFF + 2),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 3,
            (_SQRT2 * dg2_03) * tl.load(inv_std_ptr + GRAM2_OFF + 3),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 4,
            dg2_11 * tl.load(inv_std_ptr + GRAM2_OFF + 4),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 5,
            (_SQRT2 * dg2_12) * tl.load(inv_std_ptr + GRAM2_OFF + 5),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 6,
            (_SQRT2 * dg2_13) * tl.load(inv_std_ptr + GRAM2_OFF + 6),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 7,
            dg2_22 * tl.load(inv_std_ptr + GRAM2_OFF + 7),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 8,
            (_SQRT2 * dg2_23) * tl.load(inv_std_ptr + GRAM2_OFF + 8),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + GRAM2_OFF + 9,
            dg2_33 * tl.load(inv_std_ptr + GRAM2_OFF + 9),
            mask=nm,
        )

        # Save degree-2 P & dP (N_PAD, 5 * K2) for k9a/k9b
        p_off = ri * (5 * K2)
        tl.store(out_P + p_off + 0, p0_0, mask=nm)
        tl.store(out_P + p_off + 1, p0_1, mask=nm)
        tl.store(out_P + p_off + 2, p0_2, mask=nm)
        tl.store(out_P + p_off + 3, p0_3, mask=nm)
        tl.store(out_P + p_off + 4, p0_4, mask=nm)
        tl.store(out_P + p_off + 5, p1_0, mask=nm)
        tl.store(out_P + p_off + 6, p1_1, mask=nm)
        tl.store(out_P + p_off + 7, p1_2, mask=nm)
        tl.store(out_P + p_off + 8, p1_3, mask=nm)
        tl.store(out_P + p_off + 9, p1_4, mask=nm)
        tl.store(out_dP + p_off + 0, dp0_0, mask=nm)
        tl.store(out_dP + p_off + 1, dp0_1, mask=nm)
        tl.store(out_dP + p_off + 2, dp0_2, mask=nm)
        tl.store(out_dP + p_off + 3, dp0_3, mask=nm)
        tl.store(out_dP + p_off + 4, dp0_4, mask=nm)
        tl.store(out_dP + p_off + 5, dp1_0, mask=nm)
        tl.store(out_dP + p_off + 6, dp1_1, mask=nm)
        tl.store(out_dP + p_off + 7, dp1_2, mask=nm)
        tl.store(out_dP + p_off + 8, dp1_3, mask=nm)
        tl.store(out_dP + p_off + 9, dp1_4, mask=nm)

        # STF Q0, Q1, dQ0, dQ1
        q0_xy = p0_0 * _INV_SQRT2
        q0_yz = p0_1 * _INV_SQRT2
        q0_xz = p0_3 * _INV_SQRT2
        q0_xx = -p0_2 * _INV_SQRT6 + p0_4 * _INV_SQRT2
        q0_yy = -p0_2 * _INV_SQRT6 - p0_4 * _INV_SQRT2
        q0_zz = 2.0 * p0_2 * _INV_SQRT6
        q1_xy = p1_0 * _INV_SQRT2
        q1_yz = p1_1 * _INV_SQRT2
        q1_xz = p1_3 * _INV_SQRT2
        q1_xx = -p1_2 * _INV_SQRT6 + p1_4 * _INV_SQRT2
        q1_yy = -p1_2 * _INV_SQRT6 - p1_4 * _INV_SQRT2
        q1_zz = 2.0 * p1_2 * _INV_SQRT6

        dq0_xy = dp0_0 * _INV_SQRT2
        dq0_yz = dp0_1 * _INV_SQRT2
        dq0_xz = dp0_3 * _INV_SQRT2
        dq0_xx = -dp0_2 * _INV_SQRT6 + dp0_4 * _INV_SQRT2
        dq0_yy = -dp0_2 * _INV_SQRT6 - dp0_4 * _INV_SQRT2
        dq0_zz = 2.0 * dp0_2 * _INV_SQRT6
        dq1_xy = dp1_0 * _INV_SQRT2
        dq1_yz = dp1_1 * _INV_SQRT2
        dq1_xz = dp1_3 * _INV_SQRT2
        dq1_xx = -dp1_2 * _INV_SQRT6 + dp1_4 * _INV_SQRT2
        dq1_yy = -dp1_2 * _INV_SQRT6 - dp1_4 * _INV_SQRT2
        dq1_zz = 2.0 * dp1_2 * _INV_SQRT6

        # u[b,a] = Q_b probe_a, du[b,a] = dQ_b probe_a + Q_b dprobe_a
        u00x = q0_xx * pr0x + q0_xy * pr0y + q0_xz * pr0z
        u00y = q0_xy * pr0x + q0_yy * pr0y + q0_yz * pr0z
        u00z = q0_xz * pr0x + q0_yz * pr0y + q0_zz * pr0z
        u01x = q0_xx * pr1x + q0_xy * pr1y + q0_xz * pr1z
        u01y = q0_xy * pr1x + q0_yy * pr1y + q0_yz * pr1z
        u01z = q0_xz * pr1x + q0_yz * pr1y + q0_zz * pr1z
        u02x = q0_xx * pr2x + q0_xy * pr2y + q0_xz * pr2z
        u02y = q0_xy * pr2x + q0_yy * pr2y + q0_yz * pr2z
        u02z = q0_xz * pr2x + q0_yz * pr2y + q0_zz * pr2z
        u03x = q0_xx * pr3x + q0_xy * pr3y + q0_xz * pr3z
        u03y = q0_xy * pr3x + q0_yy * pr3y + q0_yz * pr3z
        u03z = q0_xz * pr3x + q0_yz * pr3y + q0_zz * pr3z

        u10x = q1_xx * pr0x + q1_xy * pr0y + q1_xz * pr0z
        u10y = q1_xy * pr0x + q1_yy * pr0y + q1_yz * pr0z
        u10z = q1_xz * pr0x + q1_yz * pr0y + q1_zz * pr0z
        u11x = q1_xx * pr1x + q1_xy * pr1y + q1_xz * pr1z
        u11y = q1_xy * pr1x + q1_yy * pr1y + q1_yz * pr1z
        u11z = q1_xz * pr1x + q1_yz * pr1y + q1_zz * pr1z
        u12x = q1_xx * pr2x + q1_xy * pr2y + q1_xz * pr2z
        u12y = q1_xy * pr2x + q1_yy * pr2y + q1_yz * pr2z
        u12z = q1_xz * pr2x + q1_yz * pr2y + q1_zz * pr2z
        u13x = q1_xx * pr3x + q1_xy * pr3y + q1_xz * pr3z
        u13y = q1_xy * pr3x + q1_yy * pr3y + q1_yz * pr3z
        u13z = q1_xz * pr3x + q1_yz * pr3y + q1_zz * pr3z

        du00x = (
            dq0_xx * pr0x
            + dq0_xy * pr0y
            + dq0_xz * pr0z
            + q0_xx * dpr0x
            + q0_xy * dpr0y
            + q0_xz * dpr0z
        )
        du00y = (
            dq0_xy * pr0x
            + dq0_yy * pr0y
            + dq0_yz * pr0z
            + q0_xy * dpr0x
            + q0_yy * dpr0y
            + q0_yz * dpr0z
        )
        du00z = (
            dq0_xz * pr0x
            + dq0_yz * pr0y
            + dq0_zz * pr0z
            + q0_xz * dpr0x
            + q0_yz * dpr0y
            + q0_zz * dpr0z
        )
        du01x = (
            dq0_xx * pr1x
            + dq0_xy * pr1y
            + dq0_xz * pr1z
            + q0_xx * dpr1x
            + q0_xy * dpr1y
            + q0_xz * dpr1z
        )
        du01y = (
            dq0_xy * pr1x
            + dq0_yy * pr1y
            + dq0_yz * pr1z
            + q0_xy * dpr1x
            + q0_yy * dpr1y
            + q0_yz * dpr1z
        )
        du01z = (
            dq0_xz * pr1x
            + dq0_yz * pr1y
            + dq0_zz * pr1z
            + q0_xz * dpr1x
            + q0_yz * dpr1y
            + q0_zz * dpr1z
        )
        du02x = (
            dq0_xx * pr2x
            + dq0_xy * pr2y
            + dq0_xz * pr2z
            + q0_xx * dpr2x
            + q0_xy * dpr2y
            + q0_xz * dpr2z
        )
        du02y = (
            dq0_xy * pr2x
            + dq0_yy * pr2y
            + dq0_yz * pr2z
            + q0_xy * dpr2x
            + q0_yy * dpr2y
            + q0_yz * dpr2z
        )
        du02z = (
            dq0_xz * pr2x
            + dq0_yz * pr2y
            + dq0_zz * pr2z
            + q0_xz * dpr2x
            + q0_yz * dpr2y
            + q0_zz * dpr2z
        )
        du03x = (
            dq0_xx * pr3x
            + dq0_xy * pr3y
            + dq0_xz * pr3z
            + q0_xx * dpr3x
            + q0_xy * dpr3y
            + q0_xz * dpr3z
        )
        du03y = (
            dq0_xy * pr3x
            + dq0_yy * pr3y
            + dq0_yz * pr3z
            + q0_xy * dpr3x
            + q0_yy * dpr3y
            + q0_yz * dpr3z
        )
        du03z = (
            dq0_xz * pr3x
            + dq0_yz * pr3y
            + dq0_zz * pr3z
            + q0_xz * dpr3x
            + q0_yz * dpr3y
            + q0_zz * dpr3z
        )

        du10x = (
            dq1_xx * pr0x
            + dq1_xy * pr0y
            + dq1_xz * pr0z
            + q1_xx * dpr0x
            + q1_xy * dpr0y
            + q1_xz * dpr0z
        )
        du10y = (
            dq1_xy * pr0x
            + dq1_yy * pr0y
            + dq1_yz * pr0z
            + q1_xy * dpr0x
            + q1_yy * dpr0y
            + q1_yz * dpr0z
        )
        du10z = (
            dq1_xz * pr0x
            + dq1_yz * pr0y
            + dq1_zz * pr0z
            + q1_xz * dpr0x
            + q1_yz * dpr0y
            + q1_zz * dpr0z
        )
        du11x = (
            dq1_xx * pr1x
            + dq1_xy * pr1y
            + dq1_xz * pr1z
            + q1_xx * dpr1x
            + q1_xy * dpr1y
            + q1_xz * dpr1z
        )
        du11y = (
            dq1_xy * pr1x
            + dq1_yy * pr1y
            + dq1_yz * pr1z
            + q1_xy * dpr1x
            + q1_yy * dpr1y
            + q1_yz * dpr1z
        )
        du11z = (
            dq1_xz * pr1x
            + dq1_yz * pr1y
            + dq1_zz * pr1z
            + q1_xz * dpr1x
            + q1_yz * dpr1y
            + q1_zz * dpr1z
        )
        du12x = (
            dq1_xx * pr2x
            + dq1_xy * pr2y
            + dq1_xz * pr2z
            + q1_xx * dpr2x
            + q1_xy * dpr2y
            + q1_xz * dpr2z
        )
        du12y = (
            dq1_xy * pr2x
            + dq1_yy * pr2y
            + dq1_yz * pr2z
            + q1_xy * dpr2x
            + q1_yy * dpr2y
            + q1_yz * dpr2z
        )
        du12z = (
            dq1_xz * pr2x
            + dq1_yz * pr2y
            + dq1_zz * pr2z
            + q1_xz * dpr2x
            + q1_yz * dpr2y
            + q1_zz * dpr2z
        )
        du13x = (
            dq1_xx * pr3x
            + dq1_xy * pr3y
            + dq1_xz * pr3z
            + q1_xx * dpr3x
            + q1_xy * dpr3y
            + q1_xz * dpr3z
        )
        du13y = (
            dq1_xy * pr3x
            + dq1_yy * pr3y
            + dq1_yz * pr3z
            + q1_xy * dpr3x
            + q1_yy * dpr3y
            + q1_yz * dpr3z
        )
        du13z = (
            dq1_xz * pr3x
            + dq1_yz * pr3y
            + dq1_zz * pr3z
            + q1_xz * dpr3x
            + q1_yz * dpr3y
            + q1_zz * dpr3z
        )

        # Cols BISPEC_OFF..+19: B112 JVP
        c_diag = -_INV_SQRT5
        c_off = -_INV_SQRT5 * _SQRT2
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 0,
            c_diag
            * (
                dpr0x * u00x
                + dpr0y * u00y
                + dpr0z * u00z
                + pr0x * du00x
                + pr0y * du00y
                + pr0z * du00z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 0),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 1,
            c_diag
            * (
                dpr0x * u10x
                + dpr0y * u10y
                + dpr0z * u10z
                + pr0x * du10x
                + pr0y * du10y
                + pr0z * du10z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 1),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 2,
            c_off
            * (
                dpr0x * u01x
                + dpr0y * u01y
                + dpr0z * u01z
                + pr0x * du01x
                + pr0y * du01y
                + pr0z * du01z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 2),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 3,
            c_off
            * (
                dpr0x * u11x
                + dpr0y * u11y
                + dpr0z * u11z
                + pr0x * du11x
                + pr0y * du11y
                + pr0z * du11z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 3),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 4,
            c_off
            * (
                dpr0x * u02x
                + dpr0y * u02y
                + dpr0z * u02z
                + pr0x * du02x
                + pr0y * du02y
                + pr0z * du02z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 4),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 5,
            c_off
            * (
                dpr0x * u12x
                + dpr0y * u12y
                + dpr0z * u12z
                + pr0x * du12x
                + pr0y * du12y
                + pr0z * du12z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 5),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 6,
            c_off
            * (
                dpr0x * u03x
                + dpr0y * u03y
                + dpr0z * u03z
                + pr0x * du03x
                + pr0y * du03y
                + pr0z * du03z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 6),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 7,
            c_off
            * (
                dpr0x * u13x
                + dpr0y * u13y
                + dpr0z * u13z
                + pr0x * du13x
                + pr0y * du13y
                + pr0z * du13z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 7),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 8,
            c_diag
            * (
                dpr1x * u01x
                + dpr1y * u01y
                + dpr1z * u01z
                + pr1x * du01x
                + pr1y * du01y
                + pr1z * du01z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 8),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 9,
            c_diag
            * (
                dpr1x * u11x
                + dpr1y * u11y
                + dpr1z * u11z
                + pr1x * du11x
                + pr1y * du11y
                + pr1z * du11z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 9),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 10,
            c_off
            * (
                dpr1x * u02x
                + dpr1y * u02y
                + dpr1z * u02z
                + pr1x * du02x
                + pr1y * du02y
                + pr1z * du02z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 10),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 11,
            c_off
            * (
                dpr1x * u12x
                + dpr1y * u12y
                + dpr1z * u12z
                + pr1x * du12x
                + pr1y * du12y
                + pr1z * du12z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 11),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 12,
            c_off
            * (
                dpr1x * u03x
                + dpr1y * u03y
                + dpr1z * u03z
                + pr1x * du03x
                + pr1y * du03y
                + pr1z * du03z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 12),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 13,
            c_off
            * (
                dpr1x * u13x
                + dpr1y * u13y
                + dpr1z * u13z
                + pr1x * du13x
                + pr1y * du13y
                + pr1z * du13z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 13),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 14,
            c_diag
            * (
                dpr2x * u02x
                + dpr2y * u02y
                + dpr2z * u02z
                + pr2x * du02x
                + pr2y * du02y
                + pr2z * du02z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 14),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 15,
            c_diag
            * (
                dpr2x * u12x
                + dpr2y * u12y
                + dpr2z * u12z
                + pr2x * du12x
                + pr2y * du12y
                + pr2z * du12z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 15),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 16,
            c_off
            * (
                dpr2x * u03x
                + dpr2y * u03y
                + dpr2z * u03z
                + pr2x * du03x
                + pr2y * du03y
                + pr2z * du03z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 16),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 17,
            c_off
            * (
                dpr2x * u13x
                + dpr2y * u13y
                + dpr2z * u13z
                + pr2x * du13x
                + pr2y * du13y
                + pr2z * du13z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 17),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 18,
            c_diag
            * (
                dpr3x * u03x
                + dpr3y * u03y
                + dpr3z * u03z
                + pr3x * du03x
                + pr3y * du03y
                + pr3z * du03z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 18),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 19,
            c_diag
            * (
                dpr3x * u13x
                + dpr3y * u13y
                + dpr3z * u13z
                + pr3x * du13x
                + pr3y * du13y
                + pr3z * du13z
            )
            * tl.load(inv_std_ptr + BISPEC_OFF + 19),
            mask=nm,
        )

        # Cols BISPEC_OFF+20..+23: B222 JVP
        s00_xx = q0_xx * q0_xx + q0_xy * q0_xy + q0_xz * q0_xz
        s00_yy = q0_xy * q0_xy + q0_yy * q0_yy + q0_yz * q0_yz
        s00_zz = q0_xz * q0_xz + q0_yz * q0_yz + q0_zz * q0_zz
        s00_xy = q0_xx * q0_xy + q0_xy * q0_yy + q0_xz * q0_yz
        s00_xz = q0_xx * q0_xz + q0_xy * q0_yz + q0_xz * q0_zz
        s00_yz = q0_xy * q0_xz + q0_yy * q0_yz + q0_yz * q0_zz
        s11_xx = q1_xx * q1_xx + q1_xy * q1_xy + q1_xz * q1_xz
        s11_yy = q1_xy * q1_xy + q1_yy * q1_yy + q1_yz * q1_yz
        s11_zz = q1_xz * q1_xz + q1_yz * q1_yz + q1_zz * q1_zz
        s11_xy = q1_xx * q1_xy + q1_xy * q1_yy + q1_xz * q1_yz
        s11_xz = q1_xx * q1_xz + q1_xy * q1_yz + q1_xz * q1_zz
        s11_yz = q1_xy * q1_xz + q1_yy * q1_yz + q1_yz * q1_zz
        s01_xx = 2.0 * (q0_xx * q1_xx + q0_xy * q1_xy + q0_xz * q1_xz)
        s01_yy = 2.0 * (q0_xy * q1_xy + q0_yy * q1_yy + q0_yz * q1_yz)
        s01_zz = 2.0 * (q0_xz * q1_xz + q0_yz * q1_yz + q0_zz * q1_zz)
        s01_xy = (q0_xx * q1_xy + q0_xy * q1_yy + q0_xz * q1_yz) + (
            q1_xx * q0_xy + q1_xy * q0_yy + q1_xz * q0_yz
        )
        s01_xz = (q0_xx * q1_xz + q0_xy * q1_yz + q0_xz * q1_zz) + (
            q1_xx * q0_xz + q1_xy * q0_yz + q1_xz * q0_zz
        )
        s01_yz = (q0_xy * q1_xz + q0_yy * q1_yz + q0_yz * q1_zz) + (
            q1_xy * q0_xz + q1_yy * q0_yz + q1_yz * q0_zz
        )

        dtr000 = 3.0 * (
            s00_xx * dq0_xx
            + s00_yy * dq0_yy
            + s00_zz * dq0_zz
            + 2.0 * (s00_xy * dq0_xy + s00_xz * dq0_xz + s00_yz * dq0_yz)
        )
        dtr001 = (
            s00_xx * dq1_xx
            + s00_yy * dq1_yy
            + s00_zz * dq1_zz
            + 2.0 * (s00_xy * dq1_xy + s00_xz * dq1_xz + s00_yz * dq1_yz)
        ) + (
            s01_xx * dq0_xx
            + s01_yy * dq0_yy
            + s01_zz * dq0_zz
            + 2.0 * (s01_xy * dq0_xy + s01_xz * dq0_xz + s01_yz * dq0_yz)
        )
        dtr011 = (
            s11_xx * dq0_xx
            + s11_yy * dq0_yy
            + s11_zz * dq0_zz
            + 2.0 * (s11_xy * dq0_xy + s11_xz * dq0_xz + s11_yz * dq0_yz)
        ) + (
            s01_xx * dq1_xx
            + s01_yy * dq1_yy
            + s01_zz * dq1_zz
            + 2.0 * (s01_xy * dq1_xy + s01_xz * dq1_xz + s01_yz * dq1_yz)
        )
        dtr111 = 3.0 * (
            s11_xx * dq1_xx
            + s11_yy * dq1_yy
            + s11_zz * dq1_zz
            + 2.0 * (s11_xy * dq1_xy + s11_xz * dq1_xz + s11_yz * dq1_yz)
        )

        c222_1 = _C222_SCALE
        c222_3 = _C222_SCALE * _SQRT3
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 20,
            (c222_1 * dtr000) * tl.load(inv_std_ptr + BISPEC_OFF + 20),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 21,
            (c222_3 * dtr001) * tl.load(inv_std_ptr + BISPEC_OFF + 21),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 22,
            (c222_3 * dtr011) * tl.load(inv_std_ptr + BISPEC_OFF + 22),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + BISPEC_OFF + 23,
            (c222_1 * dtr111) * tl.load(inv_std_ptr + BISPEC_OFF + 23),
            mask=nm,
        )

        # Cols QUARTIC_OFF..+7: Quartic JVP
        tl.store(
            out_dot_df + df_off + QUARTIC_OFF + 0,
            2.0
            * (u00x * du00x + u00y * du00y + u00z * du00z)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 0),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + QUARTIC_OFF + 1,
            2.0
            * (u01x * du01x + u01y * du01y + u01z * du01z)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 1),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + QUARTIC_OFF + 2,
            2.0
            * (u02x * du02x + u02y * du02y + u02z * du02z)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 2),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + QUARTIC_OFF + 3,
            2.0
            * (u03x * du03x + u03y * du03y + u03z * du03z)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 3),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + QUARTIC_OFF + 4,
            2.0
            * (u10x * du10x + u10y * du10y + u10z * du10z)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 4),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + QUARTIC_OFF + 5,
            2.0
            * (u11x * du11x + u11y * du11y + u11z * du11z)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 5),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + QUARTIC_OFF + 6,
            2.0
            * (u12x * du12x + u12y * du12y + u12z * du12z)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 6),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + QUARTIC_OFF + 7,
            2.0
            * (u13x * du13x + u13y * du13y + u13z * du13z)
            * tl.load(inv_std_ptr + QUARTIC_OFF + 7),
            mask=nm,
        )

        # Cols DIV_OFF, DIV_OFF+1: Divisors JVP; Cols TEBD_OFF..+C-1: TypeEbd JVP = 0
        tl.store(
            out_dot_df + df_off + DIV_OFF,
            tl.load(dot_D_ptr + ri * 2 + 0, mask=nm, other=0.0) * tl.load(inv_std_ptr + DIV_OFF),
            mask=nm,
        )
        tl.store(
            out_dot_df + df_off + DIV_OFF + 1,
            tl.load(dot_D_ptr + ri * 2 + 1, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + DIV_OFF + 1),
            mask=nm,
        )
        z0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c in tl.static_range(C):
            tl.store(out_dot_df + df_off + TEBD_OFF + c, z0, mask=nm)

    @triton.jit(do_not_specialize=("N_PAD",))
    def k8b1_fit_jvp(
        dot_df_ptr,  # (N_PAD, DIM_OUT)
        z1_ptr,
        z2_ptr,
        z3_ptr,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        w0_ptr,
        w1_ptr,
        w2_ptr,  # (DIM_OUT, N0), (N0, N1), (N1, N2)
        out_tz1,
        out_tz2,
        out_tz3,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        out_th1,
        out_th2,
        out_th3,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        N_PAD,
        BLOCK_N: tl.constexpr,
        DIM_OUT: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        N2: tl.constexpr,
    ):
        """Zero-spill FMA forward-tangent JVP through the 4-layer resnet SiLU fitting_net."""
        pid = tl.program_id(0)
        rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = rn < N_PAD
        r32 = tl.arange(0, 32)

        # Layer 0: dot_df (DIM_OUT) -> tz1 (N0), th1 = ds1 * tz1
        for oc in tl.static_range(0, N0, 32):
            cmv = (oc + r32) < N0
            cm = cmv[None, :]
            tz = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for ic in tl.static_range(0, DIM_OUT, 32):
                rmv = (ic + r32) < DIM_OUT
                th = tl.load(
                    dot_df_ptr + rn[:, None] * DIM_OUT + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w0_ptr + (ic + r32)[:, None] * N0 + (oc + r32)[None, :],
                    mask=rmv[:, None] & cm,
                    other=0.0,
                )
                if ic == 0:
                    tz = tl.dot(th, w, input_precision="ieee")
                else:
                    tz = tl.dot(th, w, acc=tz, input_precision="ieee")
            tl.store(out_tz1 + rn[:, None] * N0 + (oc + r32)[None, :], tz, mask=nm[:, None] & cm)
            z = tl.load(
                z1_ptr + rn[:, None] * N0 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            s = tl.sigmoid(z)
            th1 = tz * (s * (1.0 + z * (1.0 - s)))
            tl.store(out_th1 + rn[:, None] * N0 + (oc + r32)[None, :], th1, mask=nm[:, None] & cm)

        # Layer 1: th1 (N0) -> tz2 (N1), th2 = ds2 * tz2 + th1
        for oc in tl.static_range(0, N1, 32):
            cmv = (oc + r32) < N1
            cm = cmv[None, :]
            tz = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for ic in tl.static_range(0, N0, 32):
                rmv = (ic + r32) < N0
                th = tl.load(
                    out_th1 + rn[:, None] * N0 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w1_ptr + (ic + r32)[:, None] * N1 + (oc + r32)[None, :],
                    mask=rmv[:, None] & cm,
                    other=0.0,
                )
                if ic == 0:
                    tz = tl.dot(th, w, input_precision="ieee")
                else:
                    tz = tl.dot(th, w, acc=tz, input_precision="ieee")
            tl.store(out_tz2 + rn[:, None] * N1 + (oc + r32)[None, :], tz, mask=nm[:, None] & cm)
            z = tl.load(
                z2_ptr + rn[:, None] * N1 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            s = tl.sigmoid(z)
            th1c = tl.load(
                out_th1 + rn[:, None] * N0 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            th2 = tz * (s * (1.0 + z * (1.0 - s))) + th1c
            tl.store(out_th2 + rn[:, None] * N1 + (oc + r32)[None, :], th2, mask=nm[:, None] & cm)

        # Layer 2: th2 (N1) -> tz3 (N2), th3 = ds3 * tz3 + th2
        for oc in tl.static_range(0, N2, 32):
            cmv = (oc + r32) < N2
            cm = cmv[None, :]
            tz = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for ic in tl.static_range(0, N1, 32):
                rmv = (ic + r32) < N1
                th = tl.load(
                    out_th2 + rn[:, None] * N1 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w2_ptr + (ic + r32)[:, None] * N2 + (oc + r32)[None, :],
                    mask=rmv[:, None] & cm,
                    other=0.0,
                )
                if ic == 0:
                    tz = tl.dot(th, w, input_precision="ieee")
                else:
                    tz = tl.dot(th, w, acc=tz, input_precision="ieee")
            tl.store(out_tz3 + rn[:, None] * N2 + (oc + r32)[None, :], tz, mask=nm[:, None] & cm)
            z = tl.load(
                z3_ptr + rn[:, None] * N2 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            s = tl.sigmoid(z)
            th2c = tl.load(
                out_th2 + rn[:, None] * N1 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            tl.store(
                out_th3 + rn[:, None] * N2 + (oc + r32)[None, :],
                tz * (s * (1.0 + z * (1.0 - s))) + th2c,
                mask=nm[:, None] & cm,
            )

    @triton.jit(do_not_specialize=("N_PAD",))
    def k8b2_fit_2nd_bwd(
        fi_ptr,
        all_amask,  # (M, N_PAD)
        alpha_e_ptr,  # (1,)
        z1_ptr,
        z2_ptr,
        z3_ptr,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        tz1_ptr,
        tz2_ptr,
        tz3_ptr,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        gz2_ptr,
        gz3_ptr,  # (N_PAD, N1), (N_PAD, N2)
        w0_ptr,
        w1_ptr,
        w2_ptr,
        w3_ptr,  # (DIM_OUT, N0), (N0, N1), (N1, N2), (N2,)
        out_bar_df,  # (N_PAD, DIM_OUT)
        out_bz1,
        out_bz2,
        out_bz3,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        N_PAD,
        BLOCK_N: tl.constexpr,
        DIM_OUT: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        N2: tl.constexpr,
    ):
        """Zero-spill FMA 2nd-order reverse pass through the 4-layer resnet SiLU fitting_net."""
        pid = tl.program_id(0)
        rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = rn < N_PAD
        fi = tl.load(fi_ptr).to(tl.int64)
        amask = tl.load(all_amask + fi * N_PAD + rn, mask=nm, other=0.0)
        alpha_e = tl.load(alpha_e_ptr)
        r32 = tl.arange(0, 32)

        # Layer 3 -> bz3
        for oc in tl.static_range(0, N2, 32):
            cmv = (oc + r32) < N2
            cm = cmv[None, :]
            gh3 = amask[:, None] * tl.load(w3_ptr + (oc + r32), mask=cmv, other=0.0)[None, :]
            bh3 = alpha_e * gh3
            z = tl.load(
                z3_ptr + rn[:, None] * N2 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            s = tl.sigmoid(z)
            tz3 = tl.load(
                tz3_ptr + rn[:, None] * N2 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            bz3 = (
                bh3 * (s * (1.0 + z * (1.0 - s)))
                + gh3 * (s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))) * tz3
            )
            tl.store(out_bz3 + rn[:, None] * N2 + (oc + r32)[None, :], bz3, mask=nm[:, None] & cm)

        # Layer 2 -> gh2, bh2, bz2 (all N1 chunks first so Layer 1 can read every chunk)
        for oc in tl.static_range(0, N1, 32):
            cm1v = (oc + r32) < N1
            cm1 = cm1v
            gh3 = amask[:, None] * tl.load(w3_ptr + (oc + r32), mask=cm1v, other=0.0)[None, :]
            bh3 = alpha_e * gh3
            gh2 = gh3
            bh2 = bh3
            for ic in tl.static_range(0, N2, 32):
                rmv = (ic + r32) < N2
                gz3 = tl.load(
                    gz3_ptr + rn[:, None] * N2 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                bz3 = tl.load(
                    out_bz3 + rn[:, None] * N2 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w2_ptr + (oc + r32)[None, :] * N2 + (ic + r32)[:, None],
                    mask=cm1[None, :] & rmv[:, None],
                    other=0.0,
                )
                gh2 = tl.dot(gz3, w, acc=gh2, input_precision="ieee")
                bh2 = tl.dot(bz3, w, acc=bh2, input_precision="ieee")
            z = tl.load(
                z2_ptr + rn[:, None] * N1 + (oc + r32)[None, :], mask=nm[:, None] & cm1, other=0.0
            )
            s = tl.sigmoid(z)
            tz2 = tl.load(
                tz2_ptr + rn[:, None] * N1 + (oc + r32)[None, :], mask=nm[:, None] & cm1, other=0.0
            )
            bz2 = (
                bh2 * (s * (1.0 + z * (1.0 - s)))
                + gh2 * (s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))) * tz2
            )
            tl.store(out_bz2 + rn[:, None] * N1 + (oc + r32)[None, :], bz2, mask=nm[:, None] & cm1)

        # Layer 1 -> gh1, bh1, bz1 (residual accumulator is the layer-2 gradient at this chunk)
        for oc in tl.static_range(0, N1, 32):
            cm1v = (oc + r32) < N1
            cm1 = cm1v
            gh3 = amask[:, None] * tl.load(w3_ptr + (oc + r32), mask=cm1v, other=0.0)[None, :]
            bh3 = alpha_e * gh3
            gh1 = gh3
            bh1 = bh3
            for ic in tl.static_range(0, N2, 32):
                rmv = (ic + r32) < N2
                gz3 = tl.load(
                    gz3_ptr + rn[:, None] * N2 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                bz3 = tl.load(
                    out_bz3 + rn[:, None] * N2 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w2_ptr + (oc + r32)[None, :] * N2 + (ic + r32)[:, None],
                    mask=cm1[None, :] & rmv[:, None],
                    other=0.0,
                )
                gh1 = tl.dot(gz3, w, acc=gh1, input_precision="ieee")
                bh1 = tl.dot(bz3, w, acc=bh1, input_precision="ieee")
            for ic in tl.static_range(0, N1, 32):
                rmv = (ic + r32) < N1
                gz2 = tl.load(
                    gz2_ptr + rn[:, None] * N1 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                bz2c = tl.load(
                    out_bz2 + rn[:, None] * N1 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w1_ptr + (oc + r32)[None, :] * N1 + (ic + r32)[:, None],
                    mask=cm1[None, :] & rmv[:, None],
                    other=0.0,
                )
                gh1 = tl.dot(gz2, w, acc=gh1, input_precision="ieee")
                bh1 = tl.dot(bz2c, w, acc=bh1, input_precision="ieee")
            z = tl.load(
                z1_ptr + rn[:, None] * N0 + (oc + r32)[None, :], mask=nm[:, None] & cm1, other=0.0
            )
            s = tl.sigmoid(z)
            tz1 = tl.load(
                tz1_ptr + rn[:, None] * N0 + (oc + r32)[None, :], mask=nm[:, None] & cm1, other=0.0
            )
            bz1 = (
                bh1 * (s * (1.0 + z * (1.0 - s)))
                + gh1 * (s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))) * tz1
            )
            tl.store(out_bz1 + rn[:, None] * N0 + (oc + r32)[None, :], bz1, mask=nm[:, None] & cm1)

        # Layer 0 -> bar_df = bz1 @ W0^T
        for oc in tl.static_range(0, DIM_OUT, 32):
            rm_o = (oc + r32) < DIM_OUT
            bdf = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for ic in tl.static_range(0, N0, 32):
                rmv = (ic + r32) < N0
                bz1 = tl.load(
                    out_bz1 + rn[:, None] * N0 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w0_ptr + (oc + r32)[None, :] * N0 + (ic + r32)[:, None],
                    mask=rm_o[None, :] & rmv[:, None],
                    other=0.0,
                )
                if ic == 0:
                    bdf = tl.dot(bz1, w, input_precision="ieee")
                else:
                    bdf = tl.dot(bz1, w, acc=bdf, input_precision="ieee")
            tl.store(
                out_bar_df + rn[:, None] * DIM_OUT + (oc + r32)[None, :],
                bdf,
                mask=nm[:, None] & rm_o[None, :],
            )

    @triton.jit(do_not_specialize=("N_PAD",))
    def k8b_fit_jvp_2nd_bwd_fused(
        fi_ptr,
        all_amask,  # (M, N_PAD)
        alpha_e_ptr,  # (1,)
        dot_df_ptr,  # (N_PAD, DIM_OUT)
        z1_ptr,
        z2_ptr,
        z3_ptr,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        gz2_ptr,
        gz3_ptr,  # (N_PAD, N1), (N_PAD, N2)
        w0_ptr,
        w1_ptr,
        w2_ptr,
        w3_ptr,  # (DIM_OUT, N0), (N0, N1), (N1, N2), (N2,)
        out_tz1,
        out_tz2,
        out_tz3,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        out_th1,
        out_th2,
        out_th3,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        out_bar_df,  # (N_PAD, DIM_OUT)
        out_bz1,
        out_bz2,
        out_bz3,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        N_PAD,
        BLOCK_N: tl.constexpr,
        DIM_OUT: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        N2: tl.constexpr,
    ):
        """Fused forward JVP + 2nd-order reverse pass through 4-layer resnet SiLU fitting_net."""
        pid = tl.program_id(0)
        rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = rn < N_PAD
        r32 = tl.arange(0, 32)

        # --- Forward-tangent JVP (k8b1 body) ---
        # Layer 0: dot_df (DIM_OUT) -> tz1 (N0), th1 = ds1 * tz1
        for oc in tl.static_range(0, N0, 32):
            cmv = (oc + r32) < N0
            cm = cmv[None, :]
            tz = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for ic in tl.static_range(0, DIM_OUT, 32):
                rmv = (ic + r32) < DIM_OUT
                th = tl.load(
                    dot_df_ptr + rn[:, None] * DIM_OUT + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w0_ptr + (ic + r32)[:, None] * N0 + (oc + r32)[None, :],
                    mask=rmv[:, None] & cm,
                    other=0.0,
                )
                if ic == 0:
                    tz = tl.dot(th, w, input_precision="ieee")
                else:
                    tz = tl.dot(th, w, acc=tz, input_precision="ieee")
            tl.store(out_tz1 + rn[:, None] * N0 + (oc + r32)[None, :], tz, mask=nm[:, None] & cm)
            z = tl.load(
                z1_ptr + rn[:, None] * N0 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            s = tl.sigmoid(z)
            th1 = tz * (s * (1.0 + z * (1.0 - s)))
            tl.store(out_th1 + rn[:, None] * N0 + (oc + r32)[None, :], th1, mask=nm[:, None] & cm)

        # Layer 1: th1 (N0) -> tz2 (N1), th2 = ds2 * tz2 + th1
        for oc in tl.static_range(0, N1, 32):
            cmv = (oc + r32) < N1
            cm = cmv[None, :]
            tz = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for ic in tl.static_range(0, N0, 32):
                rmv = (ic + r32) < N0
                th = tl.load(
                    out_th1 + rn[:, None] * N0 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w1_ptr + (ic + r32)[:, None] * N1 + (oc + r32)[None, :],
                    mask=rmv[:, None] & cm,
                    other=0.0,
                )
                if ic == 0:
                    tz = tl.dot(th, w, input_precision="ieee")
                else:
                    tz = tl.dot(th, w, acc=tz, input_precision="ieee")
            tl.store(out_tz2 + rn[:, None] * N1 + (oc + r32)[None, :], tz, mask=nm[:, None] & cm)
            z = tl.load(
                z2_ptr + rn[:, None] * N1 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            s = tl.sigmoid(z)
            th1c = tl.load(
                out_th1 + rn[:, None] * N0 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            th2 = tz * (s * (1.0 + z * (1.0 - s))) + th1c
            tl.store(out_th2 + rn[:, None] * N1 + (oc + r32)[None, :], th2, mask=nm[:, None] & cm)

        # Layer 2: th2 (N1) -> tz3 (N2), th3 = ds3 * tz3 + th2
        for oc in tl.static_range(0, N2, 32):
            cmv = (oc + r32) < N2
            cm = cmv[None, :]
            tz = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for ic in tl.static_range(0, N1, 32):
                rmv = (ic + r32) < N1
                th = tl.load(
                    out_th2 + rn[:, None] * N1 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w2_ptr + (ic + r32)[:, None] * N2 + (oc + r32)[None, :],
                    mask=rmv[:, None] & cm,
                    other=0.0,
                )
                if ic == 0:
                    tz = tl.dot(th, w, input_precision="ieee")
                else:
                    tz = tl.dot(th, w, acc=tz, input_precision="ieee")
            tl.store(out_tz3 + rn[:, None] * N2 + (oc + r32)[None, :], tz, mask=nm[:, None] & cm)
            z = tl.load(
                z3_ptr + rn[:, None] * N2 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            s = tl.sigmoid(z)
            th2c = tl.load(
                out_th2 + rn[:, None] * N1 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            tl.store(
                out_th3 + rn[:, None] * N2 + (oc + r32)[None, :],
                tz * (s * (1.0 + z * (1.0 - s))) + th2c,
                mask=nm[:, None] & cm,
            )

        # --- 2nd-order reverse pass (k8b2 body) ---
        fi = tl.load(fi_ptr).to(tl.int64)
        amask = tl.load(all_amask + fi * N_PAD + rn, mask=nm, other=0.0)
        alpha_e = tl.load(alpha_e_ptr)

        # Layer 3 -> bz3
        for oc in tl.static_range(0, N2, 32):
            cmv = (oc + r32) < N2
            cm = cmv[None, :]
            gh3 = amask[:, None] * tl.load(w3_ptr + (oc + r32), mask=cmv, other=0.0)[None, :]
            bh3 = alpha_e * gh3
            z = tl.load(
                z3_ptr + rn[:, None] * N2 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            s = tl.sigmoid(z)
            tz3 = tl.load(
                out_tz3 + rn[:, None] * N2 + (oc + r32)[None, :], mask=nm[:, None] & cm, other=0.0
            )
            bz3 = (
                bh3 * (s * (1.0 + z * (1.0 - s)))
                + gh3 * (s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))) * tz3
            )
            tl.store(out_bz3 + rn[:, None] * N2 + (oc + r32)[None, :], bz3, mask=nm[:, None] & cm)

        # Layer 2 -> gh2, bh2, bz2 (all N1 chunks first so Layer 1 can read every chunk)
        for oc in tl.static_range(0, N1, 32):
            cm1v = (oc + r32) < N1
            cm1 = cm1v
            gh3 = amask[:, None] * tl.load(w3_ptr + (oc + r32), mask=cm1v, other=0.0)[None, :]
            bh3 = alpha_e * gh3
            gh2 = gh3
            bh2 = bh3
            for ic in tl.static_range(0, N2, 32):
                rmv = (ic + r32) < N2
                gz3 = tl.load(
                    gz3_ptr + rn[:, None] * N2 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                bz3 = tl.load(
                    out_bz3 + rn[:, None] * N2 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w2_ptr + (oc + r32)[None, :] * N2 + (ic + r32)[:, None],
                    mask=cm1[None, :] & rmv[:, None],
                    other=0.0,
                )
                gh2 = tl.dot(gz3, w, acc=gh2, input_precision="ieee")
                bh2 = tl.dot(bz3, w, acc=bh2, input_precision="ieee")
            z = tl.load(
                z2_ptr + rn[:, None] * N1 + (oc + r32)[None, :], mask=nm[:, None] & cm1, other=0.0
            )
            s = tl.sigmoid(z)
            tz2 = tl.load(
                out_tz2 + rn[:, None] * N1 + (oc + r32)[None, :], mask=nm[:, None] & cm1, other=0.0
            )
            bz2 = (
                bh2 * (s * (1.0 + z * (1.0 - s)))
                + gh2 * (s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))) * tz2
            )
            tl.store(out_bz2 + rn[:, None] * N1 + (oc + r32)[None, :], bz2, mask=nm[:, None] & cm1)

        # Layer 1 -> gh1, bh1, bz1 (residual accumulator is the layer-2 gradient at this chunk)
        for oc in tl.static_range(0, N1, 32):
            cm1v = (oc + r32) < N1
            cm1 = cm1v
            gh3 = amask[:, None] * tl.load(w3_ptr + (oc + r32), mask=cm1v, other=0.0)[None, :]
            bh3 = alpha_e * gh3
            gh1 = gh3
            bh1 = bh3
            for ic in tl.static_range(0, N2, 32):
                rmv = (ic + r32) < N2
                gz3 = tl.load(
                    gz3_ptr + rn[:, None] * N2 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                bz3 = tl.load(
                    out_bz3 + rn[:, None] * N2 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w2_ptr + (oc + r32)[None, :] * N2 + (ic + r32)[:, None],
                    mask=cm1[None, :] & rmv[:, None],
                    other=0.0,
                )
                gh1 = tl.dot(gz3, w, acc=gh1, input_precision="ieee")
                bh1 = tl.dot(bz3, w, acc=bh1, input_precision="ieee")
            for ic in tl.static_range(0, N1, 32):
                rmv = (ic + r32) < N1
                gz2 = tl.load(
                    gz2_ptr + rn[:, None] * N1 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                bz2c = tl.load(
                    out_bz2 + rn[:, None] * N1 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w1_ptr + (oc + r32)[None, :] * N1 + (ic + r32)[:, None],
                    mask=cm1[None, :] & rmv[:, None],
                    other=0.0,
                )
                gh1 = tl.dot(gz2, w, acc=gh1, input_precision="ieee")
                bh1 = tl.dot(bz2c, w, acc=bh1, input_precision="ieee")
            z = tl.load(
                z1_ptr + rn[:, None] * N0 + (oc + r32)[None, :], mask=nm[:, None] & cm1, other=0.0
            )
            s = tl.sigmoid(z)
            tz1 = tl.load(
                out_tz1 + rn[:, None] * N0 + (oc + r32)[None, :], mask=nm[:, None] & cm1, other=0.0
            )
            bz1 = (
                bh1 * (s * (1.0 + z * (1.0 - s)))
                + gh1 * (s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))) * tz1
            )
            tl.store(out_bz1 + rn[:, None] * N0 + (oc + r32)[None, :], bz1, mask=nm[:, None] & cm1)

        # Layer 0 -> bar_df = bz1 @ W0^T
        for oc in tl.static_range(0, DIM_OUT, 32):
            rm_o = (oc + r32) < DIM_OUT
            bdf = tl.zeros((BLOCK_N, 32), dtype=tl.float32)
            for ic in tl.static_range(0, N0, 32):
                rmv = (ic + r32) < N0
                bz1 = tl.load(
                    out_bz1 + rn[:, None] * N0 + (ic + r32)[None, :],
                    mask=nm[:, None] & rmv[None, :],
                    other=0.0,
                )
                w = tl.load(
                    w0_ptr + (oc + r32)[None, :] * N0 + (ic + r32)[:, None],
                    mask=rm_o[None, :] & rmv[:, None],
                    other=0.0,
                )
                if ic == 0:
                    bdf = tl.dot(bz1, w, input_precision="ieee")
                else:
                    bdf = tl.dot(bz1, w, acc=bdf, input_precision="ieee")
            tl.store(
                out_bar_df + rn[:, None] * DIM_OUT + (oc + r32)[None, :],
                bdf,
                mask=nm[:, None] & rm_o[None, :],
            )

    @triton.jit(do_not_specialize=("N_PAD",))
    def k8c_fit_weight_grads(
        fi_ptr,
        all_amask,  # (M, N_PAD)
        alpha_e_ptr,  # (1,)
        df_ptr,
        dot_df_ptr,  # (N_PAD, DIM_OUT)
        h1_ptr,
        h2_ptr,
        h3_ptr,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        th1_ptr,
        th2_ptr,
        th3_ptr,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        gz1_ptr,
        gz2_ptr,
        gz3_ptr,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        bz1_ptr,
        bz2_ptr,
        bz3_ptr,  # (N_PAD, N0), (N_PAD, N1), (N_PAD, N2)
        gw0_ptr,
        gb0_ptr,  # (DIM_OUT, N0), (N0,)
        gw1_ptr,
        gb1_ptr,  # (N0, N1), (N1,)
        gw2_ptr,
        gb2_ptr,  # (N1, N2), (N2,)
        gw3_ptr,
        gb3_ptr,  # (N2, 1), (1,)
        N_PAD,
        BLOCK_K: tl.constexpr,
        DIM_OUT: tl.constexpr,
        N0: tl.constexpr,
        N1: tl.constexpr,
        N2: tl.constexpr,
    ):
        """Single-launch grid kernel writing ALL 8 fitting_net param grads directly into flat_g."""
        pid = tl.program_id(0)
        r32 = tl.arange(0, 32)
        rk = tl.arange(0, BLOCK_K)

        r0 = (DIM_OUT + 31) // 32
        c0 = (N0 + 31) // 32
        r1 = (N0 + 31) // 32
        c1 = (N1 + 31) // 32
        r2 = (N1 + 31) // 32
        c2 = (N2 + 31) // 32
        nb0 = r0 * c0
        nb1 = r1 * c1
        nb2 = r2 * c2

        if pid < nb0:
            # W0 tiles (DIM_OUT x N0) + b0 on the tr==0 tiles
            idx = pid
            tr = (idx // c0) * 32
            tc = (idx % c0) * 32
            rows = tr + r32
            cols = tc + r32
            rm = rows < DIM_OUT
            cm = cols < N0
            acc_w = tl.zeros((32, 32), dtype=tl.float32)
            acc_b = tl.zeros((32,), dtype=tl.float32)
            for n0 in range(0, N_PAD, BLOCK_K):
                rn = n0 + rk
                nm = rn < N_PAD
                x = tl.load(
                    df_ptr + rn[None, :] * DIM_OUT + rows[:, None],
                    mask=rm[:, None] & nm[None, :],
                    other=0.0,
                )
                tx = tl.load(
                    dot_df_ptr + rn[None, :] * DIM_OUT + rows[:, None],
                    mask=rm[:, None] & nm[None, :],
                    other=0.0,
                )
                bz = tl.load(
                    bz1_ptr + rn[:, None] * N0 + cols[None, :],
                    mask=nm[:, None] & cm[None, :],
                    other=0.0,
                )
                gz = tl.load(
                    gz1_ptr + rn[:, None] * N0 + cols[None, :],
                    mask=nm[:, None] & cm[None, :],
                    other=0.0,
                )
                acc_w += tl.dot(x, bz, input_precision="ieee") + tl.dot(
                    tx, gz, input_precision="ieee"
                )
                if tr == 0:
                    acc_b += tl.sum(bz, axis=0)
            tl.store(
                gw0_ptr + rows[:, None] * N0 + cols[None, :], acc_w, mask=rm[:, None] & cm[None, :]
            )
            if tr == 0:
                tl.store(gb0_ptr + cols, acc_b, mask=cm)
        elif pid < nb0 + nb1:
            # W1 tiles (N0 x N1) + b1
            q = pid - nb0
            tr = (q // c1) * 32
            tc = (q % c1) * 32
            rows = tr + r32
            cols = tc + r32
            rm = rows < N0
            cm = cols < N1
            acc_w = tl.zeros((32, 32), dtype=tl.float32)
            acc_b = tl.zeros((32,), dtype=tl.float32)
            for n0 in range(0, N_PAD, BLOCK_K):
                rn = n0 + rk
                nm = rn < N_PAD
                x = tl.load(
                    h1_ptr + rn[None, :] * N0 + rows[:, None],
                    mask=rm[:, None] & nm[None, :],
                    other=0.0,
                )
                tx = tl.load(
                    th1_ptr + rn[None, :] * N0 + rows[:, None],
                    mask=rm[:, None] & nm[None, :],
                    other=0.0,
                )
                bz = tl.load(
                    bz2_ptr + rn[:, None] * N1 + cols[None, :],
                    mask=nm[:, None] & cm[None, :],
                    other=0.0,
                )
                gz = tl.load(
                    gz2_ptr + rn[:, None] * N1 + cols[None, :],
                    mask=nm[:, None] & cm[None, :],
                    other=0.0,
                )
                acc_w += tl.dot(x, bz, input_precision="ieee") + tl.dot(
                    tx, gz, input_precision="ieee"
                )
                if tr == 0:
                    acc_b += tl.sum(bz, axis=0)
            tl.store(
                gw1_ptr + rows[:, None] * N1 + cols[None, :], acc_w, mask=rm[:, None] & cm[None, :]
            )
            if tr == 0:
                tl.store(gb1_ptr + cols, acc_b, mask=cm)
        elif pid < nb0 + nb1 + nb2:
            # W2 tiles (N1 x N2) + b2
            q = pid - nb0 - nb1
            tr = (q // c2) * 32
            tc = (q % c2) * 32
            rows = tr + r32
            cols = tc + r32
            rm = rows < N1
            cm = cols < N2
            acc_w = tl.zeros((32, 32), dtype=tl.float32)
            acc_b = tl.zeros((32,), dtype=tl.float32)
            for n0 in range(0, N_PAD, BLOCK_K):
                rn = n0 + rk
                nm = rn < N_PAD
                x = tl.load(
                    h2_ptr + rn[None, :] * N1 + rows[:, None],
                    mask=rm[:, None] & nm[None, :],
                    other=0.0,
                )
                tx = tl.load(
                    th2_ptr + rn[None, :] * N1 + rows[:, None],
                    mask=rm[:, None] & nm[None, :],
                    other=0.0,
                )
                bz = tl.load(
                    bz3_ptr + rn[:, None] * N2 + cols[None, :],
                    mask=nm[:, None] & cm[None, :],
                    other=0.0,
                )
                gz = tl.load(
                    gz3_ptr + rn[:, None] * N2 + cols[None, :],
                    mask=nm[:, None] & cm[None, :],
                    other=0.0,
                )
                acc_w += tl.dot(x, bz, input_precision="ieee") + tl.dot(
                    tx, gz, input_precision="ieee"
                )
                if tr == 0:
                    acc_b += tl.sum(bz, axis=0)
            tl.store(
                gw2_ptr + rows[:, None] * N2 + cols[None, :], acc_w, mask=rm[:, None] & cm[None, :]
            )
            if tr == 0:
                tl.store(gb2_ptr + cols, acc_b, mask=cm)
        else:
            # W3 (N2,) and b3 (1,), 128-wide chunks over N2
            fi = tl.load(fi_ptr).to(tl.int64)
            alpha_e = tl.load(alpha_e_ptr)
            r128 = tl.arange(0, 128)
            for oc0 in tl.static_range(0, N2, 128):
                m = (oc0 + r128) < N2
                acc_w3 = tl.zeros((128,), dtype=tl.float32)
                acc_b3 = 0.0
                for n0 in range(0, N_PAD, BLOCK_K):
                    rn = n0 + rk
                    nm = rn < N_PAD
                    am = tl.load(all_amask + fi * N_PAD + rn, mask=nm, other=0.0)
                    h3 = tl.load(
                        h3_ptr + rn[:, None] * N2 + (oc0 + r128)[None, :],
                        mask=nm[:, None] & m[None, :],
                        other=0.0,
                    )
                    th3 = tl.load(
                        th3_ptr + rn[:, None] * N2 + (oc0 + r128)[None, :],
                        mask=nm[:, None] & m[None, :],
                        other=0.0,
                    )
                    acc_w3 += tl.sum((alpha_e * h3 + th3) * am[:, None], axis=0)
                    acc_b3 += alpha_e * tl.sum(am)
                tl.store(gw3_ptr + (oc0 + r128), acc_w3, mask=m)
                tl.store(gb3_ptr, acc_b3)

    @triton.jit(do_not_specialize=("N_PAD", "U"))
    def k9a_ro_2nd_l1(
        fi_ptr,
        all_ctype,  # (M, N_PAD)
        all_inv_div0,  # (M, N_PAD)
        all_inv_divp,  # (M, N_PAD)
        moments_ptr,  # (N_PAD, MOMENT_W)
        dot_M_ptr,  # (N_PAD, MOMENT_W)
        dot_D_ptr,  # (N_PAD, 2)
        gM_ptr,  # (N_PAD, MOMENT_W)
        g_df_ptr,  # (N_PAD, DIM_OUT)
        bar_df_ptr,  # (N_PAD, DIM_OUT)
        inv_std_ptr,  # (DIM_OUT,)
        a1_ptr,  # (C1, C1)
        P_ptr,  # (N_PAD, 5*K2)
        dP_ptr,  # (N_PAD, 5*K2)
        p1_ptr,  # (C1, K1) degree-1 probe matrix (dummy 1-elem when not HAS_P1)
        out_bar_S,  # (N_PAD, MOMENT_W)  writes cols 0 .. C+3*C1-1
        out_part_dA1,  # (N_BLK, C1*C1)
        out_part_dP1,  # (N_BLK, K1*C1)  (HAS_P1 only)
        out_part_dctebd,  # (N_BLK, U_PAD, C)
        out_gQ,  # (N_PAD, K2*6)  [gq_b (6) per degree-2 probe b]
        out_bQ,  # (N_PAD, K2*6)  [bq_b (6) per degree-2 probe b]
        N_PAD,
        BLOCK_N: tl.constexpr,
        U,
        U_PAD: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        MOMENT_W: tl.constexpr,
        DIM_OUT: tl.constexpr,
        HAS_P1: tl.constexpr,
        GRAM1_OFF: tl.constexpr,
        GRAM1_SIZE: tl.constexpr,
        GRAM2_OFF: tl.constexpr,
        GRAM2_SIZE: tl.constexpr,
        BISPEC_OFF: tl.constexpr,
        QUARTIC_OFF: tl.constexpr,
        DIV_OFF: tl.constexpr,
        TEBD_OFF: tl.constexpr,
        V_PAD: tl.constexpr,
        K_PAD: tl.constexpr,
    ):
        """Low-register L0+L1 2nd-order backward of InvariantReadout (b=0 then b=1 sequential)."""
        pid = tl.program_id(0)
        ri = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = ri < N_PAD
        fi = tl.load(fi_ptr).to(tl.int64)
        n_base = fi * N_PAD
        m_off = ri * MOMENT_W
        df_off = ri * DIM_OUT
        p_off = ri * 10
        q_off = ri * 12

        inv_d0 = tl.load(all_inv_div0 + n_base + ri, mask=nm, other=2.0)
        inv_dp = tl.load(all_inv_divp + n_base + ri, mask=nm, other=2.0)
        dD0 = tl.load(dot_D_ptr + ri * 2 + 0, mask=nm, other=0.0)
        dDp = tl.load(dot_D_ptr + ri * 2 + 1, mask=nm, other=0.0)

        # 1. Scalar moments bar_S0 (cols 0..C-1)
        for c in tl.static_range(C):
            bM = tl.load(bar_df_ptr + df_off + c, mask=nm, other=0.0) * tl.load(inv_std_ptr + c)
            gM = tl.load(gM_ptr + m_off + c, mask=nm, other=0.0)
            tl.store(out_bar_S + m_off + c, (bM - gM * dD0 * inv_d0) * inv_d0, mask=nm)

        # 2. Center type embedding partials (cols TEBD_OFF .. TEBD_OFF+C-1)
        ct = tl.load(all_ctype + n_base + ri, mask=nm, other=0)
        for u_idx in range(U):
            um = nm & (ct == u_idx)
            for c in tl.static_range(C):
                g_c = tl.load(bar_df_ptr + df_off + TEBD_OFF + c, mask=um, other=0.0) * tl.load(
                    inv_std_ptr + TEBD_OFF + c
                )
                tl.store(
                    out_part_dctebd + (pid * U_PAD + u_idx) * C + c, tl.sum(tl.where(um, g_c, 0.0))
                )

        # 3. Compute V, dV (C1 aligned vectors) as (BLOCK_N, V_PAD) tiles
        rd = tl.arange(0, V_PAD)
        vx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        vy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        vz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        dvx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        dvy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        dvz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        for k in tl.static_range(C1):
            mx = tl.load(moments_ptr + m_off + C + 0 * C1 + k, mask=nm, other=0.0)
            dmx = tl.load(dot_M_ptr + m_off + C + 0 * C1 + k, mask=nm, other=0.0)
            my = tl.load(moments_ptr + m_off + C + 1 * C1 + k, mask=nm, other=0.0)
            dmy = tl.load(dot_M_ptr + m_off + C + 1 * C1 + k, mask=nm, other=0.0)
            mz = tl.load(moments_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)
            dmz = tl.load(dot_M_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)
            a1_row = tl.load(a1_ptr + k * C1 + rd, mask=rd < C1, other=0.0)
            wrow = a1_row + tl.where(rd == k, 1.0, 0.0)
            vx += mx[:, None] * wrow[None, :]
            vy += my[:, None] * wrow[None, :]
            vz += mz[:, None] * wrow[None, :]
            dvx += dmx[:, None] * wrow[None, :]
            dvy += dmy[:, None] * wrow[None, :]
            dvz += dmz[:, None] * wrow[None, :]

        # 4. Initialize gv, bv from Gram1 (cols GRAM1_OFF .. GRAM1_OFF+GRAM1_SIZE-1)
        gvx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        gvy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        gvz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        bvx = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        bvy = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        bvz = tl.zeros((BLOCK_N, V_PAD), dtype=tl.float32)
        for m in tl.static_range(C1):
            gxm = tl.zeros((BLOCK_N,), dtype=tl.float32)
            gym = tl.zeros((BLOCK_N,), dtype=tl.float32)
            gzm = tl.zeros((BLOCK_N,), dtype=tl.float32)
            baxm = tl.zeros((BLOCK_N,), dtype=tl.float32)
            baym = tl.zeros((BLOCK_N,), dtype=tl.float32)
            bazm = tl.zeros((BLOCK_N,), dtype=tl.float32)
            bbxm = tl.zeros((BLOCK_N,), dtype=tl.float32)
            bbym = tl.zeros((BLOCK_N,), dtype=tl.float32)
            bbzm = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for l in tl.static_range(C1):
                lo = m if m <= l else l
                hi = l if m <= l else m
                tri = lo * C1 - lo * (lo - 1) // 2 + (hi - lo)
                fac = 2.0 if m == l else _SQRT2
                gg = (
                    fac
                    * tl.load(g_df_ptr + df_off + GRAM1_OFF + tri, mask=nm, other=0.0)
                    * tl.load(inv_std_ptr + GRAM1_OFF + tri)
                )
                bg = (
                    fac
                    * tl.load(bar_df_ptr + df_off + GRAM1_OFF + tri, mask=nm, other=0.0)
                    * tl.load(inv_std_ptr + GRAM1_OFF + tri)
                )
                vlx = tl.sum(tl.where(rd[None, :] == l, vx, 0.0), axis=1)
                vly = tl.sum(tl.where(rd[None, :] == l, vy, 0.0), axis=1)
                vlz = tl.sum(tl.where(rd[None, :] == l, vz, 0.0), axis=1)
                dvlx = tl.sum(tl.where(rd[None, :] == l, dvx, 0.0), axis=1)
                dvly = tl.sum(tl.where(rd[None, :] == l, dvy, 0.0), axis=1)
                dvlz = tl.sum(tl.where(rd[None, :] == l, dvz, 0.0), axis=1)
                gxm = gxm + gg * vlx
                gym = gym + gg * vly
                gzm = gzm + gg * vlz
                baxm = baxm + bg * vlx
                baym = baym + bg * vly
                bazm = bazm + bg * vlz
                bbxm = bbxm + gg * dvlx
                bbym = bbym + gg * dvly
                bbzm = bbzm + gg * dvlz
            gvx = tl.where(rd[None, :] == m, gxm[:, None], gvx)
            gvy = tl.where(rd[None, :] == m, gym[:, None], gvy)
            gvz = tl.where(rd[None, :] == m, gzm[:, None], gvz)
            bvx = tl.where(rd[None, :] == m, (baxm + bbxm)[:, None], bvx)
            bvy = tl.where(rd[None, :] == m, (baym + bbym)[:, None], bvy)
            bvz = tl.where(rd[None, :] == m, (bazm + bbzm)[:, None], bvz)

        # 4b. Degree-1 probes pr_a = V @ P1; when not HAS_P1 (C1 == K1) aligned vectors are probes.
        if HAS_P1:
            pr0x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr0y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr0z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr1x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr1y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr1z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr2x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr2y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr2z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr3x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr3y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            pr3z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr0x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr0y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr0z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr1x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr1y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr1z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr2x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr2y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr2z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr3x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr3y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            dpr3z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for c in tl.static_range(C1):
                vcx = tl.sum(tl.where(rd[None, :] == c, vx, 0.0), axis=1)
                vcy = tl.sum(tl.where(rd[None, :] == c, vy, 0.0), axis=1)
                vcz = tl.sum(tl.where(rd[None, :] == c, vz, 0.0), axis=1)
                dvcx = tl.sum(tl.where(rd[None, :] == c, dvx, 0.0), axis=1)
                dvcy = tl.sum(tl.where(rd[None, :] == c, dvy, 0.0), axis=1)
                dvcz = tl.sum(tl.where(rd[None, :] == c, dvz, 0.0), axis=1)
                w0 = tl.load(p1_ptr + c * K1 + 0)
                w1 = tl.load(p1_ptr + c * K1 + 1)
                w2 = tl.load(p1_ptr + c * K1 + 2)
                w3 = tl.load(p1_ptr + c * K1 + 3)
                pr0x += w0 * vcx
                pr0y += w0 * vcy
                pr0z += w0 * vcz
                pr1x += w1 * vcx
                pr1y += w1 * vcy
                pr1z += w1 * vcz
                pr2x += w2 * vcx
                pr2y += w2 * vcy
                pr2z += w2 * vcz
                pr3x += w3 * vcx
                pr3y += w3 * vcy
                pr3z += w3 * vcz
                dpr0x += w0 * dvcx
                dpr0y += w0 * dvcy
                dpr0z += w0 * dvcz
                dpr1x += w1 * dvcx
                dpr1y += w1 * dvcy
                dpr1z += w1 * dvcz
                dpr2x += w2 * dvcx
                dpr2y += w2 * dvcy
                dpr2z += w2 * dvcz
                dpr3x += w3 * dvcx
                dpr3y += w3 * dvcy
                dpr3z += w3 * dvcz
        else:
            pr0x = tl.sum(tl.where(rd[None, :] == 0, vx, 0.0), axis=1)
            pr0y = tl.sum(tl.where(rd[None, :] == 0, vy, 0.0), axis=1)
            pr0z = tl.sum(tl.where(rd[None, :] == 0, vz, 0.0), axis=1)
            pr1x = tl.sum(tl.where(rd[None, :] == 1, vx, 0.0), axis=1)
            pr1y = tl.sum(tl.where(rd[None, :] == 1, vy, 0.0), axis=1)
            pr1z = tl.sum(tl.where(rd[None, :] == 1, vz, 0.0), axis=1)
            pr2x = tl.sum(tl.where(rd[None, :] == 2, vx, 0.0), axis=1)
            pr2y = tl.sum(tl.where(rd[None, :] == 2, vy, 0.0), axis=1)
            pr2z = tl.sum(tl.where(rd[None, :] == 2, vz, 0.0), axis=1)
            pr3x = tl.sum(tl.where(rd[None, :] == 3, vx, 0.0), axis=1)
            pr3y = tl.sum(tl.where(rd[None, :] == 3, vy, 0.0), axis=1)
            pr3z = tl.sum(tl.where(rd[None, :] == 3, vz, 0.0), axis=1)
            dpr0x = tl.sum(tl.where(rd[None, :] == 0, dvx, 0.0), axis=1)
            dpr0y = tl.sum(tl.where(rd[None, :] == 0, dvy, 0.0), axis=1)
            dpr0z = tl.sum(tl.where(rd[None, :] == 0, dvz, 0.0), axis=1)
            dpr1x = tl.sum(tl.where(rd[None, :] == 1, dvx, 0.0), axis=1)
            dpr1y = tl.sum(tl.where(rd[None, :] == 1, dvy, 0.0), axis=1)
            dpr1z = tl.sum(tl.where(rd[None, :] == 1, dvz, 0.0), axis=1)
            dpr2x = tl.sum(tl.where(rd[None, :] == 2, dvx, 0.0), axis=1)
            dpr2y = tl.sum(tl.where(rd[None, :] == 2, dvy, 0.0), axis=1)
            dpr2z = tl.sum(tl.where(rd[None, :] == 2, dvz, 0.0), axis=1)
            dpr3x = tl.sum(tl.where(rd[None, :] == 3, dvx, 0.0), axis=1)
            dpr3y = tl.sum(tl.where(rd[None, :] == 3, dvy, 0.0), axis=1)
            dpr3z = tl.sum(tl.where(rd[None, :] == 3, dvz, 0.0), axis=1)

        # 5. Process probe b = 0 then b = 1 (runtime loop keeps live registers low).
        c_d = -_INV_SQRT5
        c_o = -_INV_SQRT5 * _SQRT2
        if HAS_P1:
            Gpr0x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr0y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr0z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr1x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr1y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr1z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr2x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr2y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr2z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr3x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr3y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gpr3z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr0x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr0y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr0z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr1x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr1y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr1z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr2x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr2y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr2z = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr3x = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr3y = tl.zeros((BLOCK_N,), dtype=tl.float32)
            Gbr3z = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for b_idx in range(2):
            pb = p_off + b_idx * 5
            p0 = tl.load(P_ptr + pb + 0, mask=nm, other=0.0)
            dp0 = tl.load(dP_ptr + pb + 0, mask=nm, other=0.0)
            p1 = tl.load(P_ptr + pb + 1, mask=nm, other=0.0)
            dp1 = tl.load(dP_ptr + pb + 1, mask=nm, other=0.0)
            p2 = tl.load(P_ptr + pb + 2, mask=nm, other=0.0)
            dp2 = tl.load(dP_ptr + pb + 2, mask=nm, other=0.0)
            p3 = tl.load(P_ptr + pb + 3, mask=nm, other=0.0)
            dp3 = tl.load(dP_ptr + pb + 3, mask=nm, other=0.0)
            p4 = tl.load(P_ptr + pb + 4, mask=nm, other=0.0)
            dp4 = tl.load(dP_ptr + pb + 4, mask=nm, other=0.0)

            q_xy = p0 * _INV_SQRT2
            q_yz = p1 * _INV_SQRT2
            q_xz = p3 * _INV_SQRT2
            q_xx = -p2 * _INV_SQRT6 + p4 * _INV_SQRT2
            q_yy = -p2 * _INV_SQRT6 - p4 * _INV_SQRT2
            q_zz = 2.0 * p2 * _INV_SQRT6
            dq_xy = dp0 * _INV_SQRT2
            dq_yz = dp1 * _INV_SQRT2
            dq_xz = dp3 * _INV_SQRT2
            dq_xx = -dp2 * _INV_SQRT6 + dp4 * _INV_SQRT2
            dq_yy = -dp2 * _INV_SQRT6 - dp4 * _INV_SQRT2
            dq_zz = 2.0 * dp2 * _INV_SQRT6

            u0x = q_xx * pr0x + q_xy * pr0y + q_xz * pr0z
            u0y = q_xy * pr0x + q_yy * pr0y + q_yz * pr0z
            u0z = q_xz * pr0x + q_yz * pr0y + q_zz * pr0z
            u1x = q_xx * pr1x + q_xy * pr1y + q_xz * pr1z
            u1y = q_xy * pr1x + q_yy * pr1y + q_yz * pr1z
            u1z = q_xz * pr1x + q_yz * pr1y + q_zz * pr1z
            u2x = q_xx * pr2x + q_xy * pr2y + q_xz * pr2z
            u2y = q_xy * pr2x + q_yy * pr2y + q_yz * pr2z
            u2z = q_xz * pr2x + q_yz * pr2y + q_zz * pr2z
            u3x = q_xx * pr3x + q_xy * pr3y + q_xz * pr3z
            u3y = q_xy * pr3x + q_yy * pr3y + q_yz * pr3z
            u3z = q_xz * pr3x + q_yz * pr3y + q_zz * pr3z

            du0x = (
                dq_xx * pr0x
                + dq_xy * pr0y
                + dq_xz * pr0z
                + q_xx * dpr0x
                + q_xy * dpr0y
                + q_xz * dpr0z
            )
            du0y = (
                dq_xy * pr0x
                + dq_yy * pr0y
                + dq_yz * pr0z
                + q_xy * dpr0x
                + q_yy * dpr0y
                + q_yz * dpr0z
            )
            du0z = (
                dq_xz * pr0x
                + dq_yz * pr0y
                + dq_zz * pr0z
                + q_xz * dpr0x
                + q_yz * dpr0y
                + q_zz * dpr0z
            )
            du1x = (
                dq_xx * pr1x
                + dq_xy * pr1y
                + dq_xz * pr1z
                + q_xx * dpr1x
                + q_xy * dpr1y
                + q_xz * dpr1z
            )
            du1y = (
                dq_xy * pr1x
                + dq_yy * pr1y
                + dq_yz * pr1z
                + q_xy * dpr1x
                + q_yy * dpr1y
                + q_yz * dpr1z
            )
            du1z = (
                dq_xz * pr1x
                + dq_yz * pr1y
                + dq_zz * pr1z
                + q_xz * dpr1x
                + q_yz * dpr1y
                + q_zz * dpr1z
            )
            du2x = (
                dq_xx * pr2x
                + dq_xy * pr2y
                + dq_xz * pr2z
                + q_xx * dpr2x
                + q_xy * dpr2y
                + q_xz * dpr2z
            )
            du2y = (
                dq_xy * pr2x
                + dq_yy * pr2y
                + dq_yz * pr2z
                + q_xy * dpr2x
                + q_yy * dpr2y
                + q_yz * dpr2z
            )
            du2z = (
                dq_xz * pr2x
                + dq_yz * pr2y
                + dq_zz * pr2z
                + q_xz * dpr2x
                + q_yz * dpr2y
                + q_zz * dpr2z
            )
            du3x = (
                dq_xx * pr3x
                + dq_xy * pr3y
                + dq_xz * pr3z
                + q_xx * dpr3x
                + q_xy * dpr3y
                + q_xz * dpr3z
            )
            du3y = (
                dq_xy * pr3x
                + dq_yy * pr3y
                + dq_yz * pr3z
                + q_xy * dpr3x
                + q_yy * dpr3y
                + q_yz * dpr3z
            )
            du3z = (
                dq_xz * pr3x
                + dq_yz * pr3y
                + dq_zz * pr3z
                + q_xz * dpr3x
                + q_yz * dpr3y
                + q_zz * dpr3z
            )

            qb = QUARTIC_OFF + b_idx * K1
            gq0 = (
                2.0
                * tl.load(g_df_ptr + df_off + qb + 0, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + qb + 0)
            )
            bq0 = (
                2.0
                * tl.load(bar_df_ptr + df_off + qb + 0, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + qb + 0)
            )
            gq1 = (
                2.0
                * tl.load(g_df_ptr + df_off + qb + 1, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + qb + 1)
            )
            bq1 = (
                2.0
                * tl.load(bar_df_ptr + df_off + qb + 1, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + qb + 1)
            )
            gq2 = (
                2.0
                * tl.load(g_df_ptr + df_off + qb + 2, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + qb + 2)
            )
            bq2 = (
                2.0
                * tl.load(bar_df_ptr + df_off + qb + 2, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + qb + 2)
            )
            gq3 = (
                2.0
                * tl.load(g_df_ptr + df_off + qb + 3, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + qb + 3)
            )
            bq3 = (
                2.0
                * tl.load(bar_df_ptr + df_off + qb + 3, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + qb + 3)
            )

            g00 = (
                c_d
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 0 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 0 + b_idx)
            )
            B00 = (
                c_d
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 0 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 0 + b_idx)
            )
            g01 = (
                c_o
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 2 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 2 + b_idx)
            )
            B01 = (
                c_o
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 2 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 2 + b_idx)
            )
            g02 = (
                c_o
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 4 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 4 + b_idx)
            )
            B02 = (
                c_o
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 4 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 4 + b_idx)
            )
            g03 = (
                c_o
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 6 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 6 + b_idx)
            )
            B03 = (
                c_o
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 6 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 6 + b_idx)
            )
            g11 = (
                c_d
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 8 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 8 + b_idx)
            )
            B11 = (
                c_d
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 8 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 8 + b_idx)
            )
            g12 = (
                c_o
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 10 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 10 + b_idx)
            )
            B12 = (
                c_o
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 10 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 10 + b_idx)
            )
            g13 = (
                c_o
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 12 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 12 + b_idx)
            )
            B13 = (
                c_o
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 12 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 12 + b_idx)
            )
            g22 = (
                c_d
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 14 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 14 + b_idx)
            )
            B22 = (
                c_d
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 14 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 14 + b_idx)
            )
            g23 = (
                c_o
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 16 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 16 + b_idx)
            )
            B23 = (
                c_o
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 16 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 16 + b_idx)
            )
            g33 = (
                c_d
                * tl.load(g_df_ptr + df_off + BISPEC_OFF + 18 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 18 + b_idx)
            )
            B33 = (
                c_d
                * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 18 + b_idx, mask=nm, other=0.0)
                * tl.load(inv_std_ptr + BISPEC_OFF + 18 + b_idx)
            )

            gu0x = gq0 * u0x + g00 * pr0x
            gu0y = gq0 * u0y + g00 * pr0y
            gu0z = gq0 * u0z + g00 * pr0z
            gu1x = gq1 * u1x + g01 * pr0x + g11 * pr1x
            gu1y = gq1 * u1y + g01 * pr0y + g11 * pr1y
            gu1z = gq1 * u1z + g01 * pr0z + g11 * pr1z
            gu2x = gq2 * u2x + g02 * pr0x + g12 * pr1x + g22 * pr2x
            gu2y = gq2 * u2y + g02 * pr0y + g12 * pr1y + g22 * pr2y
            gu2z = gq2 * u2z + g02 * pr0z + g12 * pr1z + g22 * pr2z
            gu3x = gq3 * u3x + g03 * pr0x + g13 * pr1x + g23 * pr2x + g33 * pr3x
            gu3y = gq3 * u3y + g03 * pr0y + g13 * pr1y + g23 * pr2y + g33 * pr3y
            gu3z = gq3 * u3z + g03 * pr0z + g13 * pr1z + g23 * pr2z + g33 * pr3z

            bu0x = bq0 * u0x + gq0 * du0x + B00 * pr0x + g00 * dpr0x
            bu0y = bq0 * u0y + gq0 * du0y + B00 * pr0y + g00 * dpr0y
            bu0z = bq0 * u0z + gq0 * du0z + B00 * pr0z + g00 * dpr0z
            bu1x = bq1 * u1x + gq1 * du1x + B01 * pr0x + B11 * pr1x + g01 * dpr0x + g11 * dpr1x
            bu1y = bq1 * u1y + gq1 * du1y + B01 * pr0y + B11 * pr1y + g01 * dpr0y + g11 * dpr1y
            bu1z = bq1 * u1z + gq1 * du1z + B01 * pr0z + B11 * pr1z + g01 * dpr0z + g11 * dpr1z
            bu2x = (
                bq2 * u2x
                + gq2 * du2x
                + B02 * pr0x
                + B12 * pr1x
                + B22 * pr2x
                + g02 * dpr0x
                + g12 * dpr1x
                + g22 * dpr2x
            )
            bu2y = (
                bq2 * u2y
                + gq2 * du2y
                + B02 * pr0y
                + B12 * pr1y
                + B22 * pr2y
                + g02 * dpr0y
                + g12 * dpr1y
                + g22 * dpr2y
            )
            bu2z = (
                bq2 * u2z
                + gq2 * du2z
                + B02 * pr0z
                + B12 * pr1z
                + B22 * pr2z
                + g02 * dpr0z
                + g12 * dpr1z
                + g22 * dpr2z
            )
            bu3x = (
                bq3 * u3x
                + gq3 * du3x
                + B03 * pr0x
                + B13 * pr1x
                + B23 * pr2x
                + B33 * pr3x
                + g03 * dpr0x
                + g13 * dpr1x
                + g23 * dpr2x
                + g33 * dpr3x
            )
            bu3y = (
                bq3 * u3y
                + gq3 * du3y
                + B03 * pr0y
                + B13 * pr1y
                + B23 * pr2y
                + B33 * pr3y
                + g03 * dpr0y
                + g13 * dpr1y
                + g23 * dpr2y
                + g33 * dpr3y
            )
            bu3z = (
                bq3 * u3z
                + gq3 * du3z
                + B03 * pr0z
                + B13 * pr1z
                + B23 * pr2z
                + B33 * pr3z
                + g03 * dpr0z
                + g13 * dpr1z
                + g23 * dpr2z
                + g33 * dpr3z
            )

            # Store gQ_b, bQ_b from u/du for k9b (probe vectors pr_a)
            qo = q_off + b_idx * 6
            tl.store(
                out_gQ + qo + 0, gu0x * pr0x + gu1x * pr1x + gu2x * pr2x + gu3x * pr3x, mask=nm
            )
            tl.store(
                out_gQ + qo + 1, gu0y * pr0y + gu1y * pr1y + gu2y * pr2y + gu3y * pr3y, mask=nm
            )
            tl.store(
                out_gQ + qo + 2, gu0z * pr0z + gu1z * pr1z + gu2z * pr2z + gu3z * pr3z, mask=nm
            )
            tl.store(
                out_gQ + qo + 3,
                (gu0x * pr0y + gu0y * pr0x)
                + (gu1x * pr1y + gu1y * pr1x)
                + (gu2x * pr2y + gu2y * pr2x)
                + (gu3x * pr3y + gu3y * pr3x),
                mask=nm,
            )
            tl.store(
                out_gQ + qo + 4,
                (gu0x * pr0z + gu0z * pr0x)
                + (gu1x * pr1z + gu1z * pr1x)
                + (gu2x * pr2z + gu2z * pr2x)
                + (gu3x * pr3z + gu3z * pr3x),
                mask=nm,
            )
            tl.store(
                out_gQ + qo + 5,
                (gu0y * pr0z + gu0z * pr0y)
                + (gu1y * pr1z + gu1z * pr1y)
                + (gu2y * pr2z + gu2z * pr2y)
                + (gu3y * pr3z + gu3z * pr3y),
                mask=nm,
            )

            tl.store(
                out_bQ + qo + 0,
                (bu0x * pr0x + bu1x * pr1x + bu2x * pr2x + bu3x * pr3x)
                + (gu0x * dpr0x + gu1x * dpr1x + gu2x * dpr2x + gu3x * dpr3x),
                mask=nm,
            )
            tl.store(
                out_bQ + qo + 1,
                (bu0y * pr0y + bu1y * pr1y + bu2y * pr2y + bu3y * pr3y)
                + (gu0y * dpr0y + gu1y * dpr1y + gu2y * dpr2y + gu3y * dpr3y),
                mask=nm,
            )
            tl.store(
                out_bQ + qo + 2,
                (bu0z * pr0z + bu1z * pr1z + bu2z * pr2z + bu3z * pr3z)
                + (gu0z * dpr0z + gu1z * dpr1z + gu2z * dpr2z + gu3z * dpr3z),
                mask=nm,
            )
            tl.store(
                out_bQ + qo + 3,
                (bu0x * pr0y + bu0y * pr0x)
                + (bu1x * pr1y + bu1y * pr1x)
                + (bu2x * pr2y + bu2y * pr2x)
                + (bu3x * pr3y + bu3y * pr3x)
                + (gu0x * dpr0y + gu0y * dpr0x)
                + (gu1x * dpr1y + gu1y * dpr1x)
                + (gu2x * dpr2y + gu2y * dpr2x)
                + (gu3x * dpr3y + gu3y * dpr3x),
                mask=nm,
            )
            tl.store(
                out_bQ + qo + 4,
                (bu0x * pr0z + bu0z * pr0x)
                + (bu1x * pr1z + bu1z * pr1x)
                + (bu2x * pr2z + bu2z * pr2x)
                + (bu3x * pr3z + bu3z * pr3x)
                + (gu0x * dpr0z + gu0z * dpr0x)
                + (gu1x * dpr1z + gu1z * dpr1x)
                + (gu2x * dpr2z + gu2z * dpr2x)
                + (gu3x * dpr3z + gu3z * dpr3x),
                mask=nm,
            )
            tl.store(
                out_bQ + qo + 5,
                (bu0y * pr0z + bu0z * pr0y)
                + (bu1y * pr1z + bu1z * pr1y)
                + (bu2y * pr2z + bu2z * pr2y)
                + (bu3y * pr3z + bu3z * pr3y)
                + (gu0y * dpr0z + gu0z * dpr0y)
                + (gu1y * dpr1z + gu1z * dpr1y)
                + (gu2y * dpr2z + gu2z * dpr2y)
                + (gu3y * dpr3z + gu3z * dpr3y),
                mask=nm,
            )

            # Probe-side adjoints (route through P1 when HAS_P1)
            gpr0x = (
                g00 * u0x
                + g01 * u1x
                + g02 * u2x
                + g03 * u3x
                + (q_xx * gu0x + q_xy * gu0y + q_xz * gu0z)
            )
            gpr0y = (
                g00 * u0y
                + g01 * u1y
                + g02 * u2y
                + g03 * u3y
                + (q_xy * gu0x + q_yy * gu0y + q_yz * gu0z)
            )
            gpr0z = (
                g00 * u0z
                + g01 * u1z
                + g02 * u2z
                + g03 * u3z
                + (q_xz * gu0x + q_yz * gu0y + q_zz * gu0z)
            )
            gpr1x = g11 * u1x + g12 * u2x + g13 * u3x + (q_xx * gu1x + q_xy * gu1y + q_xz * gu1z)
            gpr1y = g11 * u1y + g12 * u2y + g13 * u3y + (q_xy * gu1x + q_yy * gu1y + q_yz * gu1z)
            gpr1z = g11 * u1z + g12 * u2z + g13 * u3z + (q_xz * gu1x + q_yz * gu1y + q_zz * gu1z)
            gpr2x = g22 * u2x + g23 * u3x + (q_xx * gu2x + q_xy * gu2y + q_xz * gu2z)
            gpr2y = g22 * u2y + g23 * u3y + (q_xy * gu2x + q_yy * gu2y + q_yz * gu2z)
            gpr2z = g22 * u2z + g23 * u3z + (q_xz * gu2x + q_yz * gu2y + q_zz * gu2z)
            gpr3x = g33 * u3x + (q_xx * gu3x + q_xy * gu3y + q_xz * gu3z)
            gpr3y = g33 * u3y + (q_xy * gu3x + q_yy * gu3y + q_yz * gu3z)
            gpr3z = g33 * u3z + (q_xz * gu3x + q_yz * gu3y + q_zz * gu3z)

            bpr0x = (
                (B00 * u0x + B01 * u1x + B02 * u2x + B03 * u3x)
                + (g00 * du0x + g01 * du1x + g02 * du2x + g03 * du3x)
                + (q_xx * bu0x + q_xy * bu0y + q_xz * bu0z)
                + (dq_xx * gu0x + dq_xy * gu0y + dq_xz * gu0z)
            )
            bpr0y = (
                (B00 * u0y + B01 * u1y + B02 * u2y + B03 * u3y)
                + (g00 * du0y + g01 * du1y + g02 * du2y + g03 * du3y)
                + (q_xy * bu0x + q_yy * bu0y + q_yz * bu0z)
                + (dq_xy * gu0x + dq_yy * gu0y + dq_yz * gu0z)
            )
            bpr0z = (
                (B00 * u0z + B01 * u1z + B02 * u2z + B03 * u3z)
                + (g00 * du0z + g01 * du1z + g02 * du2z + g03 * du3z)
                + (q_xz * bu0x + q_yz * bu0y + q_zz * bu0z)
                + (dq_xz * gu0x + dq_yz * gu0y + dq_zz * gu0z)
            )
            bpr1x = (
                (B11 * u1x + B12 * u2x + B13 * u3x)
                + (g11 * du1x + g12 * du2x + g13 * du3x)
                + (q_xx * bu1x + q_xy * bu1y + q_xz * bu1z)
                + (dq_xx * gu1x + dq_xy * gu1y + dq_xz * gu1z)
            )
            bpr1y = (
                (B11 * u1y + B12 * u2y + B13 * u3y)
                + (g11 * du1y + g12 * du2y + g13 * du3y)
                + (q_xy * bu1x + q_yy * bu1y + q_yz * bu1z)
                + (dq_xy * gu1x + dq_yy * gu1y + dq_yz * gu1z)
            )
            bpr1z = (
                (B11 * u1z + B12 * u2z + B13 * u3z)
                + (g11 * du1z + g12 * du2z + g13 * du3z)
                + (q_xz * bu1x + q_yz * bu1y + q_zz * bu1z)
                + (dq_xz * gu1x + dq_yz * gu1y + dq_zz * gu1z)
            )
            bpr2x = (
                (B22 * u2x + B23 * u3x)
                + (g22 * du2x + g23 * du3x)
                + (q_xx * bu2x + q_xy * bu2y + q_xz * bu2z)
                + (dq_xx * gu2x + dq_xy * gu2y + dq_xz * gu2z)
            )
            bpr2y = (
                (B22 * u2y + B23 * u3y)
                + (g22 * du2y + g23 * du3y)
                + (q_xy * bu2x + q_yy * bu2y + q_yz * bu2z)
                + (dq_xy * gu2x + dq_yy * gu2y + dq_yz * gu2z)
            )
            bpr2z = (
                (B22 * u2z + B23 * u3z)
                + (g22 * du2z + g23 * du3z)
                + (q_xz * bu2x + q_yz * bu2y + q_zz * bu2z)
                + (dq_xz * gu2x + dq_yz * gu2y + dq_zz * gu2z)
            )
            bpr3x = (
                (B33 * u3x + g33 * du3x)
                + (q_xx * bu3x + q_xy * bu3y + q_xz * bu3z)
                + (dq_xx * gu3x + dq_xy * gu3y + dq_xz * gu3z)
            )
            bpr3y = (
                (B33 * u3y + g33 * du3y)
                + (q_xy * bu3x + q_yy * bu3y + q_yz * bu3z)
                + (dq_xy * gu3x + dq_yy * gu3y + dq_yz * gu3z)
            )
            bpr3z = (
                (B33 * u3z + g33 * du3z)
                + (q_xz * bu3x + q_yz * bu3y + q_zz * bu3z)
                + (dq_xz * gu3x + dq_yz * gu3y + dq_zz * gu3z)
            )

            if HAS_P1:
                for c in tl.static_range(C1):
                    w0 = tl.load(p1_ptr + c * K1 + 0)
                    w1 = tl.load(p1_ptr + c * K1 + 1)
                    w2 = tl.load(p1_ptr + c * K1 + 2)
                    w3 = tl.load(p1_ptr + c * K1 + 3)
                    cgx = w0 * gpr0x + w1 * gpr1x + w2 * gpr2x + w3 * gpr3x
                    cgy = w0 * gpr0y + w1 * gpr1y + w2 * gpr2y + w3 * gpr3y
                    cgz = w0 * gpr0z + w1 * gpr1z + w2 * gpr2z + w3 * gpr3z
                    cbx = w0 * bpr0x + w1 * bpr1x + w2 * bpr2x + w3 * bpr3x
                    cby = w0 * bpr0y + w1 * bpr1y + w2 * bpr2y + w3 * bpr3y
                    cbz = w0 * bpr0z + w1 * bpr1z + w2 * bpr2z + w3 * bpr3z
                    gvx += tl.where(rd[None, :] == c, cgx[:, None], 0.0)
                    gvy += tl.where(rd[None, :] == c, cgy[:, None], 0.0)
                    gvz += tl.where(rd[None, :] == c, cgz[:, None], 0.0)
                    bvx += tl.where(rd[None, :] == c, cbx[:, None], 0.0)
                    bvy += tl.where(rd[None, :] == c, cby[:, None], 0.0)
                    bvz += tl.where(rd[None, :] == c, cbz[:, None], 0.0)
                Gpr0x += gpr0x
                Gpr0y += gpr0y
                Gpr0z += gpr0z
                Gpr1x += gpr1x
                Gpr1y += gpr1y
                Gpr1z += gpr1z
                Gpr2x += gpr2x
                Gpr2y += gpr2y
                Gpr2z += gpr2z
                Gpr3x += gpr3x
                Gpr3y += gpr3y
                Gpr3z += gpr3z
                Gbr0x += bpr0x
                Gbr0y += bpr0y
                Gbr0z += bpr0z
                Gbr1x += bpr1x
                Gbr1y += bpr1y
                Gbr1z += bpr1z
                Gbr2x += bpr2x
                Gbr2y += bpr2y
                Gbr2z += bpr2z
                Gbr3x += bpr3x
                Gbr3y += bpr3y
                Gbr3z += bpr3z
            else:
                gvx += tl.where(rd[None, :] == 0, gpr0x[:, None], 0.0)
                gvy += tl.where(rd[None, :] == 0, gpr0y[:, None], 0.0)
                gvz += tl.where(rd[None, :] == 0, gpr0z[:, None], 0.0)
                gvx += tl.where(rd[None, :] == 1, gpr1x[:, None], 0.0)
                gvy += tl.where(rd[None, :] == 1, gpr1y[:, None], 0.0)
                gvz += tl.where(rd[None, :] == 1, gpr1z[:, None], 0.0)
                gvx += tl.where(rd[None, :] == 2, gpr2x[:, None], 0.0)
                gvy += tl.where(rd[None, :] == 2, gpr2y[:, None], 0.0)
                gvz += tl.where(rd[None, :] == 2, gpr2z[:, None], 0.0)
                gvx += tl.where(rd[None, :] == 3, gpr3x[:, None], 0.0)
                gvy += tl.where(rd[None, :] == 3, gpr3y[:, None], 0.0)
                gvz += tl.where(rd[None, :] == 3, gpr3z[:, None], 0.0)
                bvx += tl.where(rd[None, :] == 0, bpr0x[:, None], 0.0)
                bvy += tl.where(rd[None, :] == 0, bpr0y[:, None], 0.0)
                bvz += tl.where(rd[None, :] == 0, bpr0z[:, None], 0.0)
                bvx += tl.where(rd[None, :] == 1, bpr1x[:, None], 0.0)
                bvy += tl.where(rd[None, :] == 1, bpr1y[:, None], 0.0)
                bvz += tl.where(rd[None, :] == 1, bpr1z[:, None], 0.0)
                bvx += tl.where(rd[None, :] == 2, bpr2x[:, None], 0.0)
                bvy += tl.where(rd[None, :] == 2, bpr2y[:, None], 0.0)
                bvz += tl.where(rd[None, :] == 2, bpr2z[:, None], 0.0)
                bvx += tl.where(rd[None, :] == 3, bpr3x[:, None], 0.0)
                bvy += tl.where(rd[None, :] == 3, bpr3y[:, None], 0.0)
                bvz += tl.where(rd[None, :] == 3, bpr3z[:, None], 0.0)

        # 5b. Degree-1 probe-matrix gradient dP1[c, a] = sum_n (V_c . bar(pr_a) + dV_c . grad(pr_a))
        #     (same value*bar + dot*grad pairing the reference uses for out_part_dP2)
        if HAS_P1:
            for c in tl.static_range(C1):
                vcx = tl.sum(tl.where(rd[None, :] == c, vx, 0.0), axis=1)
                vcy = tl.sum(tl.where(rd[None, :] == c, vy, 0.0), axis=1)
                vcz = tl.sum(tl.where(rd[None, :] == c, vz, 0.0), axis=1)
                dvcx = tl.sum(tl.where(rd[None, :] == c, dvx, 0.0), axis=1)
                dvcy = tl.sum(tl.where(rd[None, :] == c, dvy, 0.0), axis=1)
                dvcz = tl.sum(tl.where(rd[None, :] == c, dvz, 0.0), axis=1)
                tl.store(
                    out_part_dP1 + pid * (C1 * K1) + c * K1 + 0,
                    tl.sum(
                        tl.where(
                            nm,
                            vcx * Gbr0x
                            + vcy * Gbr0y
                            + vcz * Gbr0z
                            + dvcx * Gpr0x
                            + dvcy * Gpr0y
                            + dvcz * Gpr0z,
                            0.0,
                        )
                    ),
                )
                tl.store(
                    out_part_dP1 + pid * (C1 * K1) + c * K1 + 1,
                    tl.sum(
                        tl.where(
                            nm,
                            vcx * Gbr1x
                            + vcy * Gbr1y
                            + vcz * Gbr1z
                            + dvcx * Gpr1x
                            + dvcy * Gpr1y
                            + dvcz * Gpr1z,
                            0.0,
                        )
                    ),
                )
                tl.store(
                    out_part_dP1 + pid * (C1 * K1) + c * K1 + 2,
                    tl.sum(
                        tl.where(
                            nm,
                            vcx * Gbr2x
                            + vcy * Gbr2y
                            + vcz * Gbr2z
                            + dvcx * Gpr2x
                            + dvcy * Gpr2y
                            + dvcz * Gpr2z,
                            0.0,
                        )
                    ),
                )
                tl.store(
                    out_part_dP1 + pid * (C1 * K1) + c * K1 + 3,
                    tl.sum(
                        tl.where(
                            nm,
                            vcx * Gbr3x
                            + vcy * Gbr3y
                            + vcz * Gbr3z
                            + dvcx * Gpr3x
                            + dvcy * Gpr3y
                            + dvcz * Gpr3z,
                            0.0,
                        )
                    ),
                )

        # 6. dA1 & bar_S1 (cols C .. C+3*C1-1)
        for k in tl.static_range(C1):
            mx = tl.load(moments_ptr + m_off + C + 0 * C1 + k, mask=nm, other=0.0)
            dmx = tl.load(dot_M_ptr + m_off + C + 0 * C1 + k, mask=nm, other=0.0)
            my = tl.load(moments_ptr + m_off + C + 1 * C1 + k, mask=nm, other=0.0)
            dmy = tl.load(dot_M_ptr + m_off + C + 1 * C1 + k, mask=nm, other=0.0)
            mz = tl.load(moments_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)
            dmz = tl.load(dot_M_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0)
            for j in tl.static_range(C1):
                bvjx = tl.sum(tl.where(rd[None, :] == j, bvx, 0.0), axis=1)
                bvjy = tl.sum(tl.where(rd[None, :] == j, bvy, 0.0), axis=1)
                bvjz = tl.sum(tl.where(rd[None, :] == j, bvz, 0.0), axis=1)
                gvjx = tl.sum(tl.where(rd[None, :] == j, gvx, 0.0), axis=1)
                gvjy = tl.sum(tl.where(rd[None, :] == j, gvy, 0.0), axis=1)
                gvjz = tl.sum(tl.where(rd[None, :] == j, gvz, 0.0), axis=1)
                tl.store(
                    out_part_dA1 + pid * (C1 * C1) + k * C1 + j,
                    tl.sum(
                        tl.where(
                            nm,
                            mx * bvjx
                            + my * bvjy
                            + mz * bvjz
                            + dmx * gvjx
                            + dmy * gvjy
                            + dmz * gvjz,
                            0.0,
                        )
                    ),
                )
            bmx = tl.zeros((BLOCK_N,), dtype=tl.float32)
            bmy = tl.zeros((BLOCK_N,), dtype=tl.float32)
            bmz = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for cidx in tl.static_range(C1):
                wc = tl.load(a1_ptr + k * C1 + cidx) + (1.0 if cidx == k else 0.0)
                bvxx = tl.sum(tl.where(rd[None, :] == cidx, bvx, 0.0), axis=1)
                bvyy = tl.sum(tl.where(rd[None, :] == cidx, bvy, 0.0), axis=1)
                bvzz = tl.sum(tl.where(rd[None, :] == cidx, bvz, 0.0), axis=1)
                bmx = bmx + bvxx * wc
                bmy = bmy + bvyy * wc
                bmz = bmz + bvzz * wc
            tl.store(
                out_bar_S + m_off + C + 0 * C1 + k,
                (bmx - tl.load(gM_ptr + m_off + C + 0 * C1 + k, mask=nm, other=0.0) * dDp * inv_dp)
                * inv_dp,
                mask=nm,
            )
            tl.store(
                out_bar_S + m_off + C + 1 * C1 + k,
                (bmy - tl.load(gM_ptr + m_off + C + 1 * C1 + k, mask=nm, other=0.0) * dDp * inv_dp)
                * inv_dp,
                mask=nm,
            )
            tl.store(
                out_bar_S + m_off + C + 2 * C1 + k,
                (bmz - tl.load(gM_ptr + m_off + C + 2 * C1 + k, mask=nm, other=0.0) * dDp * inv_dp)
                * inv_dp,
                mask=nm,
            )

    @triton.jit(do_not_specialize=("N_PAD",))
    def k9b_ro_2nd_l2(
        fi_ptr,
        all_inv_divp,  # (M, N_PAD)
        moments_ptr,  # (N_PAD, MOMENT_W)
        dot_M_ptr,  # (N_PAD, MOMENT_W)
        dot_D_ptr,  # (N_PAD, 2)
        gM_ptr,  # (N_PAD, MOMENT_W)
        g_df_ptr,  # (N_PAD, DIM_OUT)
        bar_df_ptr,  # (N_PAD, DIM_OUT)
        inv_std_ptr,  # (DIM_OUT,)
        a2_ptr,  # (C2, C2)
        p2_ptr,  # (C2, K2)
        P_ptr,  # (N_PAD, 5*K2)
        dP_ptr,  # (N_PAD, 5*K2)
        gQ_in,  # (N_PAD, 12)
        bQ_in,  # (N_PAD, 12)
        out_bar_S,  # (N_PAD, MOMENT_W)  writes cols C+3*C1 .. MOMENT_W-1
        out_part_dA2,  # (N_BLK, C2*C2)
        out_part_dP2,  # (N_BLK, C2*K2)
        N_PAD,
        BLOCK_N: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        K2: tl.constexpr,
        MOMENT_W: tl.constexpr,
        DIM_OUT: tl.constexpr,
        GRAM2_OFF: tl.constexpr,
        BISPEC_OFF: tl.constexpr,
        QUARTIC_OFF: tl.constexpr,
        DIV_OFF: tl.constexpr,
    ):
        """Low-register L2 (B222 + Gram2 + P2 + A2) 2nd-order backward of InvariantReadout."""
        pid = tl.program_id(0)
        ri = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = ri < N_PAD
        fi = tl.load(fi_ptr).to(tl.int64)
        inv_dp = tl.load(all_inv_divp + fi * N_PAD + ri, mask=nm, other=2.0)
        dDp = tl.load(dot_D_ptr + ri * 2 + 1, mask=nm, other=0.0)
        m_off = ri * MOMENT_W
        df_off = ri * DIM_OUT
        p_off = ri * 10
        q_off = ri * 12

        # 1. Load P, dP -> Q0, Q1, dQ0, dQ1
        p0_0 = tl.load(P_ptr + p_off + 0, mask=nm, other=0.0)
        p0_1 = tl.load(P_ptr + p_off + 1, mask=nm, other=0.0)
        p0_2 = tl.load(P_ptr + p_off + 2, mask=nm, other=0.0)
        p0_3 = tl.load(P_ptr + p_off + 3, mask=nm, other=0.0)
        p0_4 = tl.load(P_ptr + p_off + 4, mask=nm, other=0.0)
        p1_0 = tl.load(P_ptr + p_off + 5, mask=nm, other=0.0)
        p1_1 = tl.load(P_ptr + p_off + 6, mask=nm, other=0.0)
        p1_2 = tl.load(P_ptr + p_off + 7, mask=nm, other=0.0)
        p1_3 = tl.load(P_ptr + p_off + 8, mask=nm, other=0.0)
        p1_4 = tl.load(P_ptr + p_off + 9, mask=nm, other=0.0)
        dp0_0 = tl.load(dP_ptr + p_off + 0, mask=nm, other=0.0)
        dp0_1 = tl.load(dP_ptr + p_off + 1, mask=nm, other=0.0)
        dp0_2 = tl.load(dP_ptr + p_off + 2, mask=nm, other=0.0)
        dp0_3 = tl.load(dP_ptr + p_off + 3, mask=nm, other=0.0)
        dp0_4 = tl.load(dP_ptr + p_off + 4, mask=nm, other=0.0)
        dp1_0 = tl.load(dP_ptr + p_off + 5, mask=nm, other=0.0)
        dp1_1 = tl.load(dP_ptr + p_off + 6, mask=nm, other=0.0)
        dp1_2 = tl.load(dP_ptr + p_off + 7, mask=nm, other=0.0)
        dp1_3 = tl.load(dP_ptr + p_off + 8, mask=nm, other=0.0)
        dp1_4 = tl.load(dP_ptr + p_off + 9, mask=nm, other=0.0)

        q0_xy = p0_0 * _INV_SQRT2
        q0_yz = p0_1 * _INV_SQRT2
        q0_xz = p0_3 * _INV_SQRT2
        q0_xx = -p0_2 * _INV_SQRT6 + p0_4 * _INV_SQRT2
        q0_yy = -p0_2 * _INV_SQRT6 - p0_4 * _INV_SQRT2
        q0_zz = 2.0 * p0_2 * _INV_SQRT6
        q1_xy = p1_0 * _INV_SQRT2
        q1_yz = p1_1 * _INV_SQRT2
        q1_xz = p1_3 * _INV_SQRT2
        q1_xx = -p1_2 * _INV_SQRT6 + p1_4 * _INV_SQRT2
        q1_yy = -p1_2 * _INV_SQRT6 - p1_4 * _INV_SQRT2
        q1_zz = 2.0 * p1_2 * _INV_SQRT6

        dq0_xy = dp0_0 * _INV_SQRT2
        dq0_yz = dp0_1 * _INV_SQRT2
        dq0_xz = dp0_3 * _INV_SQRT2
        dq0_xx = -dp0_2 * _INV_SQRT6 + dp0_4 * _INV_SQRT2
        dq0_yy = -dp0_2 * _INV_SQRT6 - dp0_4 * _INV_SQRT2
        dq0_zz = 2.0 * dp0_2 * _INV_SQRT6
        dq1_xy = dp1_0 * _INV_SQRT2
        dq1_yz = dp1_1 * _INV_SQRT2
        dq1_xz = dp1_3 * _INV_SQRT2
        dq1_xx = -dp1_2 * _INV_SQRT6 + dp1_4 * _INV_SQRT2
        dq1_yy = -dp1_2 * _INV_SQRT6 - dp1_4 * _INV_SQRT2
        dq1_zz = 2.0 * dp1_2 * _INV_SQRT6

        # 2. Load gQ, bQ from k9a and add B222 1st & 2nd order terms
        gq0_xx = tl.load(gQ_in + q_off + 0, mask=nm, other=0.0)
        gq0_yy = tl.load(gQ_in + q_off + 1, mask=nm, other=0.0)
        gq0_zz = tl.load(gQ_in + q_off + 2, mask=nm, other=0.0)
        gq0_xy = tl.load(gQ_in + q_off + 3, mask=nm, other=0.0)
        gq0_xz = tl.load(gQ_in + q_off + 4, mask=nm, other=0.0)
        gq0_yz = tl.load(gQ_in + q_off + 5, mask=nm, other=0.0)
        gq1_xx = tl.load(gQ_in + q_off + 6, mask=nm, other=0.0)
        gq1_yy = tl.load(gQ_in + q_off + 7, mask=nm, other=0.0)
        gq1_zz = tl.load(gQ_in + q_off + 8, mask=nm, other=0.0)
        gq1_xy = tl.load(gQ_in + q_off + 9, mask=nm, other=0.0)
        gq1_xz = tl.load(gQ_in + q_off + 10, mask=nm, other=0.0)
        gq1_yz = tl.load(gQ_in + q_off + 11, mask=nm, other=0.0)
        bq0_xx = tl.load(bQ_in + q_off + 0, mask=nm, other=0.0)
        bq0_yy = tl.load(bQ_in + q_off + 1, mask=nm, other=0.0)
        bq0_zz = tl.load(bQ_in + q_off + 2, mask=nm, other=0.0)
        bq0_xy = tl.load(bQ_in + q_off + 3, mask=nm, other=0.0)
        bq0_xz = tl.load(bQ_in + q_off + 4, mask=nm, other=0.0)
        bq0_yz = tl.load(bQ_in + q_off + 5, mask=nm, other=0.0)
        bq1_xx = tl.load(bQ_in + q_off + 6, mask=nm, other=0.0)
        bq1_yy = tl.load(bQ_in + q_off + 7, mask=nm, other=0.0)
        bq1_zz = tl.load(bQ_in + q_off + 8, mask=nm, other=0.0)
        bq1_xy = tl.load(bQ_in + q_off + 9, mask=nm, other=0.0)
        bq1_xz = tl.load(bQ_in + q_off + 10, mask=nm, other=0.0)
        bq1_yz = tl.load(bQ_in + q_off + 11, mask=nm, other=0.0)

        s00_xx = q0_xx * q0_xx + q0_xy * q0_xy + q0_xz * q0_xz
        s00_yy = q0_xy * q0_xy + q0_yy * q0_yy + q0_yz * q0_yz
        s00_zz = q0_xz * q0_xz + q0_yz * q0_yz + q0_zz * q0_zz
        s00_xy = q0_xx * q0_xy + q0_xy * q0_yy + q0_xz * q0_yz
        s00_xz = q0_xx * q0_xz + q0_xy * q0_yz + q0_xz * q0_zz
        s00_yz = q0_xy * q0_xz + q0_yy * q0_yz + q0_yz * q0_zz
        s11_xx = q1_xx * q1_xx + q1_xy * q1_xy + q1_xz * q1_xz
        s11_yy = q1_xy * q1_xy + q1_yy * q1_yy + q1_yz * q1_yz
        s11_zz = q1_xz * q1_xz + q1_yz * q1_yz + q1_zz * q1_zz
        s11_xy = q1_xx * q1_xy + q1_xy * q1_yy + q1_xz * q1_yz
        s11_xz = q1_xx * q1_xz + q1_xy * q1_yz + q1_xz * q1_zz
        s11_yz = q1_xy * q1_xz + q1_yy * q1_yz + q1_yz * q1_zz
        s01_xx = 2.0 * (q0_xx * q1_xx + q0_xy * q1_xy + q0_xz * q1_xz)
        s01_yy = 2.0 * (q0_xy * q1_xy + q0_yy * q1_yy + q0_yz * q1_yz)
        s01_zz = 2.0 * (q0_xz * q1_xz + q0_yz * q1_yz + q0_zz * q1_zz)
        s01_xy = (q0_xx * q1_xy + q0_xy * q1_yy + q0_xz * q1_yz) + (
            q1_xx * q0_xy + q1_xy * q0_yy + q1_xz * q0_yz
        )
        s01_xz = (q0_xx * q1_xz + q0_xy * q1_yz + q0_xz * q1_zz) + (
            q1_xx * q0_xz + q1_xy * q0_yz + q1_xz * q0_zz
        )
        s01_yz = (q0_xy * q1_xz + q0_yy * q1_yz + q0_yz * q1_zz) + (
            q1_xy * q0_xz + q1_yy * q0_yz + q1_yz * q0_zz
        )

        d00_xx = 2.0 * (q0_xx * dq0_xx + q0_xy * dq0_xy + q0_xz * dq0_xz)
        d00_yy = 2.0 * (q0_xy * dq0_xy + q0_yy * dq0_yy + q0_yz * dq0_yz)
        d00_zz = 2.0 * (q0_xz * dq0_xz + q0_yz * dq0_yz + q0_zz * dq0_zz)
        d00_xy = (q0_xx * dq0_xy + q0_xy * dq0_yy + q0_xz * dq0_yz) + (
            dq0_xx * q0_xy + dq0_xy * q0_yy + dq0_xz * q0_yz
        )
        d00_xz = (q0_xx * dq0_xz + q0_xy * dq0_yz + q0_xz * dq0_zz) + (
            dq0_xx * q0_xz + dq0_xy * q0_yz + dq0_xz * q0_zz
        )
        d00_yz = (q0_xy * dq0_xz + q0_yy * dq0_yz + q0_yz * dq0_zz) + (
            dq0_xy * q0_xz + dq0_yy * q0_yz + dq0_yz * q0_zz
        )
        d11_xx = 2.0 * (q1_xx * dq1_xx + q1_xy * dq1_xy + q1_xz * dq1_xz)
        d11_yy = 2.0 * (q1_xy * dq1_xy + q1_yy * dq1_yy + q1_yz * dq1_yz)
        d11_zz = 2.0 * (q1_xz * dq1_xz + q1_yz * dq1_yz + q1_zz * dq1_zz)
        d11_xy = (q1_xx * dq1_xy + q1_xy * dq1_yy + q1_xz * dq1_yz) + (
            dq1_xx * q1_xy + dq1_xy * q1_yy + dq1_xz * q1_yz
        )
        d11_xz = (q1_xx * dq1_xz + q1_xy * dq1_yz + q1_xz * dq1_zz) + (
            dq1_xx * q1_xz + dq1_xy * q1_yz + dq1_xz * q1_zz
        )
        d11_yz = (q1_xy * dq1_xz + q1_yy * dq1_yz + q1_yz * dq1_zz) + (
            dq1_xy * q1_xz + dq1_yy * q1_yz + dq1_yz * q1_zz
        )
        d01_xx = 2.0 * (
            q0_xx * dq1_xx
            + q0_xy * dq1_xy
            + q0_xz * dq1_xz
            + q1_xx * dq0_xx
            + q1_xy * dq0_xy
            + q1_xz * dq0_xz
        )
        d01_yy = 2.0 * (
            q0_xy * dq1_xy
            + q0_yy * dq1_yy
            + q0_yz * dq1_yz
            + q1_xy * dq0_xy
            + q1_yy * dq0_yy
            + q1_yz * dq0_yz
        )
        d01_zz = 2.0 * (
            q0_xz * dq1_xz
            + q0_yz * dq1_yz
            + q0_zz * dq1_zz
            + q1_xz * dq0_xz
            + q1_yz * dq0_yz
            + q1_zz * dq0_zz
        )
        d01_xy = (
            (q0_xx * dq1_xy + q0_xy * dq1_yy + q0_xz * dq1_yz)
            + (dq1_xx * q0_xy + dq1_xy * q0_yy + dq1_xz * q0_yz)
            + (q1_xx * dq0_xy + q1_xy * dq0_yy + q1_xz * dq0_yz)
            + (dq0_xx * q1_xy + dq0_xy * q1_yy + dq0_xz * q1_yz)
        )
        d01_xz = (
            (q0_xx * dq1_xz + q0_xy * dq1_yz + q0_xz * dq1_zz)
            + (dq1_xx * q0_xz + dq1_xy * q0_yz + dq1_xz * q0_zz)
            + (q1_xx * dq0_xz + q1_xy * dq0_yz + q1_xz * dq0_zz)
            + (dq0_xx * q1_xz + dq0_xy * q1_yz + dq0_xz * q1_zz)
        )
        d01_yz = (
            (q0_xy * dq1_xz + q0_yy * dq1_yz + q0_yz * dq1_zz)
            + (dq1_xy * q0_xz + dq1_yy * q0_yz + dq1_yz * q0_zz)
            + (q1_xy * dq0_xz + q1_yy * dq0_yz + q1_yz * dq0_zz)
            + (dq0_xy * q1_xz + dq0_yy * q1_yz + dq0_yz * q1_zz)
        )

        c222_1 = _C222_SCALE
        c222_3 = _C222_SCALE * _SQRT3
        g000 = (
            c222_1
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 20, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 20)
        )
        B000 = (
            c222_1
            * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 20, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 20)
        )
        g001 = (
            c222_3
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 21, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 21)
        )
        B001 = (
            c222_3
            * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 21, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 21)
        )
        g011 = (
            c222_3
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 22, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 22)
        )
        B011 = (
            c222_3
            * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 22, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 22)
        )
        g111 = (
            c222_1
            * tl.load(g_df_ptr + df_off + BISPEC_OFF + 23, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 23)
        )
        B111 = (
            c222_1
            * tl.load(bar_df_ptr + df_off + BISPEC_OFF + 23, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + BISPEC_OFF + 23)
        )

        gq0_xx += 3.0 * g000 * s00_xx + g001 * s01_xx + g011 * s11_xx
        gq0_yy += 3.0 * g000 * s00_yy + g001 * s01_yy + g011 * s11_yy
        gq0_zz += 3.0 * g000 * s00_zz + g001 * s01_zz + g011 * s11_zz
        gq0_xy += 2.0 * (3.0 * g000 * s00_xy + g001 * s01_xy + g011 * s11_xy)
        gq0_xz += 2.0 * (3.0 * g000 * s00_xz + g001 * s01_xz + g011 * s11_xz)
        gq0_yz += 2.0 * (3.0 * g000 * s00_yz + g001 * s01_yz + g011 * s11_yz)
        gq1_xx += g001 * s00_xx + g011 * s01_xx + 3.0 * g111 * s11_xx
        gq1_yy += g001 * s00_yy + g011 * s01_yy + 3.0 * g111 * s11_yy
        gq1_zz += g001 * s00_zz + g011 * s01_zz + 3.0 * g111 * s11_zz
        gq1_xy += 2.0 * (g001 * s00_xy + g011 * s01_xy + 3.0 * g111 * s11_xy)
        gq1_xz += 2.0 * (g001 * s00_xz + g011 * s01_xz + 3.0 * g111 * s11_xz)
        gq1_yz += 2.0 * (g001 * s00_yz + g011 * s01_yz + 3.0 * g111 * s11_yz)

        bq0_xx += (3.0 * B000 * s00_xx + B001 * s01_xx + B011 * s11_xx) + (
            3.0 * g000 * d00_xx + g001 * d01_xx + g011 * d11_xx
        )
        bq0_yy += (3.0 * B000 * s00_yy + B001 * s01_yy + B011 * s11_yy) + (
            3.0 * g000 * d00_yy + g001 * d01_yy + g011 * d11_yy
        )
        bq0_zz += (3.0 * B000 * s00_zz + B001 * s01_zz + B011 * s11_zz) + (
            3.0 * g000 * d00_zz + g001 * d01_zz + g011 * d11_zz
        )
        bq0_xy += 2.0 * (
            (3.0 * B000 * s00_xy + B001 * s01_xy + B011 * s11_xy)
            + (3.0 * g000 * d00_xy + g001 * d01_xy + g011 * d11_xy)
        )
        bq0_xz += 2.0 * (
            (3.0 * B000 * s00_xz + B001 * s01_xz + B011 * s11_xz)
            + (3.0 * g000 * d00_xz + g001 * d01_xz + g011 * d11_xz)
        )
        bq0_yz += 2.0 * (
            (3.0 * B000 * s00_yz + B001 * s01_yz + B011 * s11_yz)
            + (3.0 * g000 * d00_yz + g001 * d01_yz + g011 * d11_yz)
        )
        bq1_xx += (B001 * s00_xx + B011 * s01_xx + 3.0 * B111 * s11_xx) + (
            g001 * d00_xx + g011 * d01_xx + 3.0 * g111 * d11_xx
        )
        bq1_yy += (B001 * s00_yy + B011 * s01_yy + 3.0 * B111 * s11_yy) + (
            g001 * d00_yy + g011 * d01_yy + 3.0 * g111 * d11_yy
        )
        bq1_zz += (B001 * s00_zz + B011 * s01_zz + 3.0 * B111 * s11_zz) + (
            g001 * d00_zz + g011 * d01_zz + 3.0 * g111 * d11_zz
        )
        bq1_xy += 2.0 * (
            (B001 * s00_xy + B011 * s01_xy + 3.0 * B111 * s11_xy)
            + (g001 * d00_xy + g011 * d01_xy + 3.0 * g111 * d11_xy)
        )
        bq1_xz += 2.0 * (
            (B001 * s00_xz + B011 * s01_xz + 3.0 * B111 * s11_xz)
            + (g001 * d00_xz + g011 * d01_xz + 3.0 * g111 * d11_xz)
        )
        bq1_yz += 2.0 * (
            (B001 * s00_yz + B011 * s01_yz + 3.0 * B111 * s11_yz)
            + (g001 * d00_yz + g011 * d01_yz + 3.0 * g111 * d11_yz)
        )

        # 3. Pull back STF -> packed P (5, 2)
        gp0_0 = gq0_xy * _INV_SQRT2
        gp0_1 = gq0_yz * _INV_SQRT2
        gp0_2 = (-gq0_xx - gq0_yy + 2.0 * gq0_zz) * _INV_SQRT6
        gp0_3 = gq0_xz * _INV_SQRT2
        gp0_4 = (gq0_xx - gq0_yy) * _INV_SQRT2
        gp1_0 = gq1_xy * _INV_SQRT2
        gp1_1 = gq1_yz * _INV_SQRT2
        gp1_2 = (-gq1_xx - gq1_yy + 2.0 * gq1_zz) * _INV_SQRT6
        gp1_3 = gq1_xz * _INV_SQRT2
        gp1_4 = (gq1_xx - gq1_yy) * _INV_SQRT2
        bp0_0 = bq0_xy * _INV_SQRT2
        bp0_1 = bq0_yz * _INV_SQRT2
        bp0_2 = (-bq0_xx - bq0_yy + 2.0 * bq0_zz) * _INV_SQRT6
        bp0_3 = bq0_xz * _INV_SQRT2
        bp0_4 = (bq0_xx - bq0_yy) * _INV_SQRT2
        bp1_0 = bq1_xy * _INV_SQRT2
        bp1_1 = bq1_yz * _INV_SQRT2
        bp1_2 = (-bq1_xx - bq1_yy + 2.0 * bq1_zz) * _INV_SQRT6
        bp1_3 = bq1_xz * _INV_SQRT2
        bp1_4 = (bq1_xx - bq1_yy) * _INV_SQRT2

        gg2_00 = (
            2.0
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 0, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 0)
        )
        bg2_00 = (
            2.0
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 0, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 0)
        )
        gg2_01 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 1, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 1)
        )
        bg2_01 = (
            _SQRT2
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 1, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 1)
        )
        gg2_02 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 2, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 2)
        )
        bg2_02 = (
            _SQRT2
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 2, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 2)
        )
        gg2_03 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 3, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 3)
        )
        bg2_03 = (
            _SQRT2
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 3, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 3)
        )
        gg2_11 = (
            2.0
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 4, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 4)
        )
        bg2_11 = (
            2.0
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 4, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 4)
        )
        gg2_12 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 5, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 5)
        )
        bg2_12 = (
            _SQRT2
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 5, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 5)
        )
        gg2_13 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 6, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 6)
        )
        bg2_13 = (
            _SQRT2
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 6, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 6)
        )
        gg2_22 = (
            2.0
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 7, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 7)
        )
        bg2_22 = (
            2.0
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 7, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 7)
        )
        gg2_23 = (
            _SQRT2
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 8, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 8)
        )
        bg2_23 = (
            _SQRT2
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 8, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 8)
        )
        gg2_33 = (
            2.0
            * tl.load(g_df_ptr + df_off + GRAM2_OFF + 9, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 9)
        )
        bg2_33 = (
            2.0
            * tl.load(bar_df_ptr + df_off + GRAM2_OFF + 9, mask=nm, other=0.0)
            * tl.load(inv_std_ptr + GRAM2_OFF + 9)
        )

        p2_00 = tl.load(p2_ptr + 0)
        p2_01 = tl.load(p2_ptr + 1)
        p2_10 = tl.load(p2_ptr + 2)
        p2_11 = tl.load(p2_ptr + 3)
        p2_20 = tl.load(p2_ptr + 4)
        p2_21 = tl.load(p2_ptr + 5)
        p2_30 = tl.load(p2_ptr + 6)
        p2_31 = tl.load(p2_ptr + 7)
        a00 = 1.0 + tl.load(a2_ptr + 0)
        a10 = tl.load(a2_ptr + 4)
        a20 = tl.load(a2_ptr + 8)
        a30 = tl.load(a2_ptr + 12)
        a01 = tl.load(a2_ptr + 1)
        a11 = 1.0 + tl.load(a2_ptr + 5)
        a21 = tl.load(a2_ptr + 9)
        a31 = tl.load(a2_ptr + 13)
        a02 = tl.load(a2_ptr + 2)
        a12 = tl.load(a2_ptr + 6)
        a22 = 1.0 + tl.load(a2_ptr + 10)
        a32 = tl.load(a2_ptr + 14)
        a03 = tl.load(a2_ptr + 3)
        a13 = tl.load(a2_ptr + 7)
        a23 = tl.load(a2_ptr + 11)
        a33 = 1.0 + tl.load(a2_ptr + 15)

        dp2_00 = 0.0
        dp2_01 = 0.0
        dp2_10 = 0.0
        dp2_11 = 0.0
        dp2_20 = 0.0
        dp2_21 = 0.0
        dp2_30 = 0.0
        dp2_31 = 0.0
        da2_00 = 0.0
        da2_01 = 0.0
        da2_02 = 0.0
        da2_03 = 0.0
        da2_10 = 0.0
        da2_11 = 0.0
        da2_12 = 0.0
        da2_13 = 0.0
        da2_20 = 0.0
        da2_21 = 0.0
        da2_22 = 0.0
        da2_23 = 0.0
        da2_30 = 0.0
        da2_31 = 0.0
        da2_32 = 0.0
        da2_33 = 0.0

        for m_idx in tl.static_range(5):
            b2 = m_off + (C + 3 * C1) + m_idx * C2
            m0 = tl.load(moments_ptr + b2 + 0, mask=nm, other=0.0)
            dm0 = tl.load(dot_M_ptr + b2 + 0, mask=nm, other=0.0)
            m1 = tl.load(moments_ptr + b2 + 1, mask=nm, other=0.0)
            dm1 = tl.load(dot_M_ptr + b2 + 1, mask=nm, other=0.0)
            m2 = tl.load(moments_ptr + b2 + 2, mask=nm, other=0.0)
            dm2 = tl.load(dot_M_ptr + b2 + 2, mask=nm, other=0.0)
            m3 = tl.load(moments_ptr + b2 + 3, mask=nm, other=0.0)
            dm3 = tl.load(dot_M_ptr + b2 + 3, mask=nm, other=0.0)
            t0 = m0 * a00 + m1 * a10 + m2 * a20 + m3 * a30
            dt0 = dm0 * a00 + dm1 * a10 + dm2 * a20 + dm3 * a30
            t1 = m0 * a01 + m1 * a11 + m2 * a21 + m3 * a31
            dt1 = dm0 * a01 + dm1 * a11 + dm2 * a21 + dm3 * a31
            t2 = m0 * a02 + m1 * a12 + m2 * a22 + m3 * a32
            dt2 = dm0 * a02 + dm1 * a12 + dm2 * a22 + dm3 * a32
            t3 = m0 * a03 + m1 * a13 + m2 * a23 + m3 * a33
            dt3 = dm0 * a03 + dm1 * a13 + dm2 * a23 + dm3 * a33

            if m_idx == 0:
                gpb0 = gp0_0
                gpb1 = gp1_0
                bpb0 = bp0_0
                bpb1 = bp1_0
            elif m_idx == 1:
                gpb0 = gp0_1
                gpb1 = gp1_1
                bpb0 = bp0_1
                bpb1 = bp1_1
            elif m_idx == 2:
                gpb0 = gp0_2
                gpb1 = gp1_2
                bpb0 = bp0_2
                bpb1 = bp1_2
            elif m_idx == 3:
                gpb0 = gp0_3
                gpb1 = gp1_3
                bpb0 = bp0_3
                bpb1 = bp1_3
            else:
                gpb0 = gp0_4
                gpb1 = gp1_4
                bpb0 = bp0_4
                bpb1 = bp1_4

            dp2_00 += tl.sum(tl.where(nm, t0 * bpb0 + dt0 * gpb0, 0.0))
            dp2_01 += tl.sum(tl.where(nm, t0 * bpb1 + dt0 * gpb1, 0.0))
            dp2_10 += tl.sum(tl.where(nm, t1 * bpb0 + dt1 * gpb0, 0.0))
            dp2_11 += tl.sum(tl.where(nm, t1 * bpb1 + dt1 * gpb1, 0.0))
            dp2_20 += tl.sum(tl.where(nm, t2 * bpb0 + dt2 * gpb0, 0.0))
            dp2_21 += tl.sum(tl.where(nm, t2 * bpb1 + dt2 * gpb1, 0.0))
            dp2_30 += tl.sum(tl.where(nm, t3 * bpb0 + dt3 * gpb0, 0.0))
            dp2_31 += tl.sum(tl.where(nm, t3 * bpb1 + dt3 * gpb1, 0.0))

            gt0 = (
                gpb0 * p2_00 + gpb1 * p2_01 + gg2_00 * t0 + gg2_01 * t1 + gg2_02 * t2 + gg2_03 * t3
            )
            gt1 = (
                gpb0 * p2_10 + gpb1 * p2_11 + gg2_01 * t0 + gg2_11 * t1 + gg2_12 * t2 + gg2_13 * t3
            )
            gt2 = (
                gpb0 * p2_20 + gpb1 * p2_21 + gg2_02 * t0 + gg2_12 * t1 + gg2_22 * t2 + gg2_23 * t3
            )
            gt3 = (
                gpb0 * p2_30 + gpb1 * p2_31 + gg2_03 * t0 + gg2_13 * t1 + gg2_23 * t2 + gg2_33 * t3
            )
            bt0 = (
                bpb0 * p2_00
                + bpb1 * p2_01
                + (bg2_00 * t0 + bg2_01 * t1 + bg2_02 * t2 + bg2_03 * t3)
                + (gg2_00 * dt0 + gg2_01 * dt1 + gg2_02 * dt2 + gg2_03 * dt3)
            )
            bt1 = (
                bpb0 * p2_10
                + bpb1 * p2_11
                + (bg2_01 * t0 + bg2_11 * t1 + bg2_12 * t2 + bg2_13 * t3)
                + (gg2_01 * dt0 + gg2_11 * dt1 + gg2_12 * dt2 + gg2_13 * dt3)
            )
            bt2 = (
                bpb0 * p2_20
                + bpb1 * p2_21
                + (bg2_02 * t0 + bg2_12 * t1 + bg2_22 * t2 + bg2_23 * t3)
                + (gg2_02 * dt0 + gg2_12 * dt1 + gg2_22 * dt2 + gg2_23 * dt3)
            )
            bt3 = (
                bpb0 * p2_30
                + bpb1 * p2_31
                + (bg2_03 * t0 + bg2_13 * t1 + bg2_23 * t2 + bg2_33 * t3)
                + (gg2_03 * dt0 + gg2_13 * dt1 + gg2_23 * dt2 + gg2_33 * dt3)
            )

            da2_00 += tl.sum(tl.where(nm, m0 * bt0 + dm0 * gt0, 0.0))
            da2_01 += tl.sum(tl.where(nm, m0 * bt1 + dm0 * gt1, 0.0))
            da2_02 += tl.sum(tl.where(nm, m0 * bt2 + dm0 * gt2, 0.0))
            da2_03 += tl.sum(tl.where(nm, m0 * bt3 + dm0 * gt3, 0.0))
            da2_10 += tl.sum(tl.where(nm, m1 * bt0 + dm1 * gt0, 0.0))
            da2_11 += tl.sum(tl.where(nm, m1 * bt1 + dm1 * gt1, 0.0))
            da2_12 += tl.sum(tl.where(nm, m1 * bt2 + dm1 * gt2, 0.0))
            da2_13 += tl.sum(tl.where(nm, m1 * bt3 + dm1 * gt3, 0.0))
            da2_20 += tl.sum(tl.where(nm, m2 * bt0 + dm2 * gt0, 0.0))
            da2_21 += tl.sum(tl.where(nm, m2 * bt1 + dm2 * gt1, 0.0))
            da2_22 += tl.sum(tl.where(nm, m2 * bt2 + dm2 * gt2, 0.0))
            da2_23 += tl.sum(tl.where(nm, m2 * bt3 + dm2 * gt3, 0.0))
            da2_30 += tl.sum(tl.where(nm, m3 * bt0 + dm3 * gt0, 0.0))
            da2_31 += tl.sum(tl.where(nm, m3 * bt1 + dm3 * gt1, 0.0))
            da2_32 += tl.sum(tl.where(nm, m3 * bt2 + dm3 * gt2, 0.0))
            da2_33 += tl.sum(tl.where(nm, m3 * bt3 + dm3 * gt3, 0.0))

            bm0 = bt0 * a00 + bt1 * a01 + bt2 * a02 + bt3 * a03
            bm1 = bt0 * a10 + bt1 * a11 + bt2 * a12 + bt3 * a13
            bm2 = bt0 * a20 + bt1 * a21 + bt2 * a22 + bt3 * a23
            bm3 = bt0 * a30 + bt1 * a31 + bt2 * a32 + bt3 * a33
            tl.store(
                out_bar_S + b2 + 0,
                (bm0 - tl.load(gM_ptr + b2 + 0, mask=nm, other=0.0) * dDp * inv_dp) * inv_dp,
                mask=nm,
            )
            tl.store(
                out_bar_S + b2 + 1,
                (bm1 - tl.load(gM_ptr + b2 + 1, mask=nm, other=0.0) * dDp * inv_dp) * inv_dp,
                mask=nm,
            )
            tl.store(
                out_bar_S + b2 + 2,
                (bm2 - tl.load(gM_ptr + b2 + 2, mask=nm, other=0.0) * dDp * inv_dp) * inv_dp,
                mask=nm,
            )
            tl.store(
                out_bar_S + b2 + 3,
                (bm3 - tl.load(gM_ptr + b2 + 3, mask=nm, other=0.0) * dDp * inv_dp) * inv_dp,
                mask=nm,
            )

        tl.store(out_part_dP2 + pid * (C2 * K2) + 0, dp2_00)
        tl.store(out_part_dP2 + pid * (C2 * K2) + 1, dp2_01)
        tl.store(out_part_dP2 + pid * (C2 * K2) + 2, dp2_10)
        tl.store(out_part_dP2 + pid * (C2 * K2) + 3, dp2_11)
        tl.store(out_part_dP2 + pid * (C2 * K2) + 4, dp2_20)
        tl.store(out_part_dP2 + pid * (C2 * K2) + 5, dp2_21)
        tl.store(out_part_dP2 + pid * (C2 * K2) + 6, dp2_30)
        tl.store(out_part_dP2 + pid * (C2 * K2) + 7, dp2_31)

        tl.store(out_part_dA2 + pid * (C2 * C2) + 0, da2_00)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 1, da2_01)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 2, da2_02)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 3, da2_03)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 4, da2_10)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 5, da2_11)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 6, da2_12)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 7, da2_13)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 8, da2_20)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 9, da2_21)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 10, da2_22)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 11, da2_23)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 12, da2_30)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 13, da2_31)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 14, da2_32)
        tl.store(out_part_dA2 + pid * (C2 * C2) + 15, da2_33)

    @triton.jit(do_not_specialize=("N_PAD", "E_PAD", "U"))
    def k10a_edge_grad_rad_csr(
        fi_ptr,
        all_ctype,  # (M, N_PAD)
        all_row_ptr,  # (M, N_PAD + 1)
        all_src,  # (M, E_PAD)
        all_cp,  # (M, E_PAD)
        all_inv_r,  # (M, E_PAD)
        all_ux,  # (M, E_PAD)
        all_uy,  # (M, E_PAD)
        all_uz,  # (M, E_PAD)
        all_chi,  # (M, E_PAD)
        all_dchi,  # (M, E_PAD)
        buf_rad,  # (E_PAD, C)
        buf_drad,  # (E_PAD, C)
        scale_ptr,  # (P_PAD, C)
        gS_ptr,  # (N_PAD, MOMENT_W)
        bar_S_ptr,  # (N_PAD, MOMENT_W)
        gf_ptr,  # (N_PAD, 3)
        out_buf_wrad,  # (E_PAD, C)
        out_buf_wdrad,  # (E_PAD, C)
        out_part_dscale,  # (N_PAD, U_PAD, C)
        out_part_dshift,  # (N_PAD, U_PAD, C)
        N_PAD,
        E_PAD,
        U,
        U_PAD: tl.constexpr,
        BLOCK_E: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        C2: tl.constexpr,
        MOMENT_W: tl.constexpr,
        N_RADIAL: tl.constexpr,
        RAD_HID: tl.constexpr,
        RAD_GATE: tl.constexpr,
        NR_PAD: tl.constexpr,
        RH_PAD: tl.constexpr,
        C_PAD: tl.constexpr,
    ):
        """Zero-spill CSR 2nd-order edge adjoints: (w_rad, w_drad) per edge + (dscale, dshift)."""
        atom_i = tl.program_id(0)
        fi = tl.load(fi_ptr).to(tl.int64)
        rp_base = fi * (N_PAD + 1)
        e_base = fi * E_PAD
        e_start = tl.load(all_row_ptr + rp_base + atom_i)
        e_end = tl.load(all_row_ptr + rp_base + atom_i + 1)
        dst_c = tl.load(all_ctype + fi * N_PAD + atom_i)
        base_cp = dst_c * U

        gfx_i = tl.load(gf_ptr + atom_i * 3 + 0)
        gfy_i = tl.load(gf_ptr + atom_i * 3 + 1)
        gfz_i = tl.load(gf_ptr + atom_i * 3 + 2)

        rk16 = tl.arange(0, 16)
        ru = tl.arange(0, U_PAD)
        rc = tl.arange(0, C_PAD)
        cmC = rc < C
        cmC1 = rc < C1
        cmC2 = rc < C2

        # Pack gS[atom_i, MOMENT_W] and bar_S[atom_i, MOMENT_W] into (16, C_PAD)
        r_m = rk16[:, None]
        c_m = rc[None, :]
        ang_off = tl.where(r_m <= 3, C + (r_m - 1) * C1 + c_m, C + 3 * C1 + (r_m - 4) * C2 + c_m)
        ang_msk = tl.where(r_m <= 3, cmC1[None, :], cmC2[None, :])
        gs_base = gS_ptr + atom_i * MOMENT_W
        bs_base = bar_S_ptr + atom_i * MOMENT_W
        gS_mat = tl.where(
            r_m == 0,
            tl.load(gs_base + r_m * 0 + c_m, mask=(r_m == 0) & cmC[None, :], other=0.0),
            tl.load(gs_base + ang_off, mask=(r_m >= 1) & (r_m <= 8) & ang_msk, other=0.0),
        )
        bS_mat = tl.where(
            r_m == 0,
            tl.load(bs_base + r_m * 0 + c_m, mask=(r_m == 0) & cmC[None, :], other=0.0),
            tl.load(bs_base + ang_off, mask=(r_m >= 1) & (r_m <= 8) & ang_msk, other=0.0),
        )

        acc_dscale = tl.zeros((U_PAD, C_PAD), dtype=tl.float32)
        acc_dshift = tl.zeros((U_PAD, C_PAD), dtype=tl.float32)
        re = tl.arange(0, BLOCK_E)

        for e_off in range(e_start, e_end, BLOCK_E):
            e_idx = e_off + re
            em = e_idx < e_end
            g_e = e_base + tl.where(em, e_idx, 0)

            src = tl.load(all_src + g_e, mask=em, other=0)
            cp = tl.load(all_cp + g_e, mask=em, other=0)
            inv_r = tl.load(all_inv_r + g_e, mask=em, other=1.0)
            ux = tl.load(all_ux + g_e, mask=em, other=0.0)
            uy = tl.load(all_uy + g_e, mask=em, other=0.0)
            uz = tl.load(all_uz + g_e, mask=em, other=0.0)
            chi = tl.load(all_chi + g_e, mask=em, other=0.0)
            dchi = tl.load(all_dchi + g_e, mask=em, other=0.0)

            vx = gfx_i - tl.load(gf_ptr + src * 3 + 0, mask=em, other=0.0)
            vy = gfy_i - tl.load(gf_ptr + src * 3 + 1, mask=em, other=0.0)
            vz = gfz_i - tl.load(gf_ptr + src * 3 + 2, mask=em, other=0.0)
            dot_r = vx * ux + vy * uy + vz * uz
            dux = (vx - dot_r * ux) * inv_r
            duy = (vy - dot_r * uy) * inv_r
            duz = (vz - dot_r * uz) * inv_r
            dot_chi = dchi * dot_r

            sqn = ux * ux + uy * uy + uz * uz
            b2_0 = _SQRT3 * ux * uy
            b2_1 = _SQRT3 * uy * uz
            b2_2 = 0.5 * (3.0 * uz * uz - sqn)
            b2_3 = _SQRT3 * ux * uz
            b2_4 = (0.5 * _SQRT3) * (ux * ux - uy * uy)

            dot_sqn_half = ux * dux + uy * duy + uz * duz
            db2_0 = _SQRT3 * (dux * uy + ux * duy)
            db2_1 = _SQRT3 * (duy * uz + uy * duz)
            db2_2 = 3.0 * uz * duz - dot_sqn_half
            db2_3 = _SQRT3 * (dux * uz + ux * duz)
            db2_4 = _SQRT3 * (ux * dux - uy * duy)

            c_col = rk16[None, :]
            HT = tl.where(c_col == 0, 1.0, 0.0)
            HT = tl.where(c_col == 1, (chi * ux)[:, None], HT)
            HT = tl.where(c_col == 2, (chi * uy)[:, None], HT)
            HT = tl.where(c_col == 3, (chi * uz)[:, None], HT)
            HT = tl.where(c_col == 4, (chi * b2_0)[:, None], HT)
            HT = tl.where(c_col == 5, (chi * b2_1)[:, None], HT)
            HT = tl.where(c_col == 6, (chi * b2_2)[:, None], HT)
            HT = tl.where(c_col == 7, (chi * b2_3)[:, None], HT)
            HT = tl.where(c_col == 8, (chi * b2_4)[:, None], HT)
            HT = tl.where(em[:, None], HT, 0.0)

            dHT = tl.zeros((BLOCK_E, 16), dtype=tl.float32)
            dHT = tl.where(c_col == 1, (dot_chi * ux + chi * dux)[:, None], dHT)
            dHT = tl.where(c_col == 2, (dot_chi * uy + chi * duy)[:, None], dHT)
            dHT = tl.where(c_col == 3, (dot_chi * uz + chi * duz)[:, None], dHT)
            dHT = tl.where(c_col == 4, (dot_chi * b2_0 + chi * db2_0)[:, None], dHT)
            dHT = tl.where(c_col == 5, (dot_chi * b2_1 + chi * db2_1)[:, None], dHT)
            dHT = tl.where(c_col == 6, (dot_chi * b2_2 + chi * db2_2)[:, None], dHT)
            dHT = tl.where(c_col == 7, (dot_chi * b2_3 + chi * db2_3)[:, None], dHT)
            dHT = tl.where(c_col == 8, (dot_chi * b2_4 + chi * db2_4)[:, None], dHT)
            dHT = tl.where(em[:, None], dHT, 0.0)

            H_gS = tl.dot(HT, gS_mat, input_precision="ieee")
            H_bS = tl.dot(HT, bS_mat, input_precision="ieee")
            dH_gS = tl.dot(dHT, gS_mat, input_precision="ieee")

            em8 = em[:, None] & cmC[None, :]
            w_amp = tl.where(em8, (H_bS + dH_gS) * chi[:, None] + H_gS * dot_chi[:, None], 0.0)
            w_sdrad = tl.where(em8, H_gS * (chi * dot_r)[:, None], 0.0)

            # Reuse cached (buf_rad, buf_drad) from k2!
            rad = tl.load(buf_rad + e_idx[:, None] * C + rc[None, :], mask=em8, other=0.0)
            drad = tl.load(buf_drad + e_idx[:, None] * C + rc[None, :], mask=em8, other=0.0)
            sc = tl.load(scale_ptr + cp[:, None] * C + rc[None, :], mask=em8, other=0.0)

            tl.store(out_buf_wrad + e_idx[:, None] * C + rc[None, :], w_amp * sc, mask=em8)
            tl.store(out_buf_wdrad + e_idx[:, None] * C + rc[None, :], w_sdrad * sc, mask=em8)

            d_sc_e = tl.where(em8, w_amp * rad + w_sdrad * drad, 0.0)
            sc_local = cp - base_cp
            u_oh = tl.where(
                em[None, :] & (ru[:, None] == sc_local[None, :]) & (ru[:, None] < U), 1.0, 0.0
            )
            acc_dscale += tl.dot(u_oh, d_sc_e, input_precision="ieee")
            acc_dshift += tl.dot(u_oh, w_amp, input_precision="ieee")

        um_u = (ru[:, None] < U) & cmC[None, :]
        tl.store(
            out_part_dscale + (atom_i * U_PAD + ru[:, None]) * C + rc[None, :],
            acc_dscale,
            mask=um_u,
        )
        tl.store(
            out_part_dshift + (atom_i * U_PAD + ru[:, None]) * C + rc[None, :],
            acc_dshift,
            mask=um_u,
        )

    @triton.jit(do_not_specialize=("N_PAD", "E_PAD", "N_E_BLK"))
    def k10b_edge_bwd_mlp(
        fi_ptr,
        all_row_ptr,  # (M, N_PAD + 1) -> last entry = e_real!
        all_r,  # (M, E_PAD)
        all_inv_r,  # (M, E_PAD)
        buf_wrad,  # (E_PAD, C)
        buf_wdrad,  # (E_PAD, C)
        freqs_ptr,  # (N_RADIAL,)
        w0_ptr,  # (N_RADIAL, RAD_GATE)
        w1_ptr,  # (RAD_HID, C)
        out_part_freqs,  # (N_E_BLK, N_RADIAL)
        out_part_w0,  # (N_E_BLK, N_RADIAL, RAD_GATE)
        out_part_w1,  # (N_E_BLK, RAD_HID, C)
        N_PAD,
        E_PAD,
        N_E_BLK,
        BLOCK_E: tl.constexpr,
        DIRECT_ATOMIC: tl.constexpr,
        C: tl.constexpr,
        N_RADIAL: tl.constexpr,
        RAD_HID: tl.constexpr,
        RAD_GATE: tl.constexpr,
        NR_PAD: tl.constexpr,
        RH_PAD: tl.constexpr,
        C_PAD: tl.constexpr,
    ):
        """Low-register-pressure edge-parallel 2nd-order backward through radial SwiGLU + Bessel."""
        pid = tl.program_id(0)
        fi = tl.load(fi_ptr).to(tl.int64)
        e_real = tl.load(all_row_ptr + fi * (N_PAD + 1) + N_PAD)
        e_base = fi * E_PAD

        rk = tl.arange(0, NR_PAD)
        rh = tl.arange(0, RH_PAD)
        hm = rh < RAD_HID
        rc = tl.arange(0, C_PAD)
        cmC = rc < C

        freqs = tl.load(freqs_ptr + rk, mask=rk < N_RADIAL, other=0.0)
        m_w0 = (rk[:, None] < N_RADIAL) & hm[None, :]
        w0_g = tl.load(w0_ptr + rk[:, None] * RAD_GATE + rh[None, :], mask=m_w0, other=0.0)
        w0_v = tl.load(
            w0_ptr + rk[:, None] * RAD_GATE + (rh[None, :] + RAD_HID), mask=m_w0, other=0.0
        )
        w1_p = tl.load(
            w1_ptr + rh[:, None] * C + rc[None, :], mask=hm[:, None] & cmC[None, :], other=0.0
        )

        acc_dfreqs = tl.zeros((NR_PAD,), dtype=tl.float32)
        acc_dw0_g = tl.zeros((NR_PAD, RH_PAD), dtype=tl.float32)
        acc_dw0_v = tl.zeros((NR_PAD, RH_PAD), dtype=tl.float32)
        acc_dw1 = tl.zeros((RH_PAD, C_PAD), dtype=tl.float32)

        re = tl.arange(0, BLOCK_E)
        stride = N_E_BLK * BLOCK_E
        for e_off in range(pid * BLOCK_E, e_real, stride):
            e_idx = e_off + re
            em = e_idx < e_real
            g_e = e_base + tl.where(em, e_idx, 0)
            emC = em[:, None] & cmC[None, :]
            emH = em[:, None] & hm[None, :]

            r = tl.load(all_r + g_e, mask=em, other=1.0)
            inv_r = tl.load(all_inv_r + g_e, mask=em, other=1.0)
            w_rad = tl.load(buf_wrad + e_idx[:, None] * C + rc[None, :], mask=emC, other=0.0)
            w_drad = tl.load(buf_wdrad + e_idx[:, None] * C + rc[None, :], mask=emC, other=0.0)

            arg = r[:, None] * freqs[None, :]
            s_arg = tl.sin(arg)
            c_arg = tl.cos(arg)
            rb = tl.where(em[:, None], s_arg * inv_r[:, None], 0.0)
            drb = tl.where(em[:, None], (freqs[None, :] * c_arg - rb) * inv_r[:, None], 0.0)

            gate = tl.dot(rb, w0_g, input_precision="ieee")
            val = tl.dot(rb, w0_v, input_precision="ieee")
            dgate = tl.dot(drb, w0_g, input_precision="ieee")
            dval = tl.dot(drb, w0_v, input_precision="ieee")

            sg = tl.sigmoid(gate)
            silu_g = gate * sg
            dsilu_g = sg * (1.0 + gate * (1.0 - sg))
            d2silu_g = sg * (1.0 - sg) * (2.0 + gate * (1.0 - 2.0 * sg))

            h = tl.where(emH, silu_g * val, 0.0)
            acc_dw1 = tl.dot(tl.trans(h), w_rad, acc=acc_dw1, input_precision="ieee")
            dh = tl.where(emH, dsilu_g * dgate * val + silu_g * dval, 0.0)
            acc_dw1 = tl.dot(tl.trans(dh), w_drad, acc=acc_dw1, input_precision="ieee")

            g_h = tl.dot(w_rad, tl.trans(w1_p), input_precision="ieee")
            g_dh = tl.dot(w_drad, tl.trans(w1_p), input_precision="ieee")

            # Gate branch first (dies before value branch!)
            g_g0 = tl.where(
                emH, g_h * dsilu_g * val + g_dh * (d2silu_g * dgate * val + dsilu_g * dval), 0.0
            )
            acc_dw0_g = tl.dot(tl.trans(rb), g_g0, acc=acc_dw0_g, input_precision="ieee")
            g_rb = tl.dot(g_g0, tl.trans(w0_g), input_precision="ieee")

            g_dg0 = tl.where(emH, g_dh * dsilu_g * val, 0.0)
            acc_dw0_g = tl.dot(tl.trans(drb), g_dg0, acc=acc_dw0_g, input_precision="ieee")
            g_drb = tl.dot(g_dg0, tl.trans(w0_g), input_precision="ieee")

            # Value branch second (accumulates in-place into g_rb, g_drb!)
            g_v0 = tl.where(emH, g_h * silu_g + g_dh * dsilu_g * dgate, 0.0)
            acc_dw0_v = tl.dot(tl.trans(rb), g_v0, acc=acc_dw0_v, input_precision="ieee")
            g_rb = tl.dot(g_v0, tl.trans(w0_v), acc=g_rb, input_precision="ieee")

            g_dv0 = tl.where(emH, g_dh * silu_g, 0.0)
            acc_dw0_v = tl.dot(tl.trans(drb), g_dv0, acc=acc_dw0_v, input_precision="ieee")
            g_drb = tl.dot(g_dv0, tl.trans(w0_v), acc=g_drb, input_precision="ieee")

            acc_dfreqs += tl.sum(
                tl.where(em[:, None], g_rb * c_arg - g_drb * (freqs[None, :] * s_arg), 0.0), axis=0
            )

        if DIRECT_ATOMIC:
            tl.atomic_add(out_part_freqs + rk, acc_dfreqs, mask=rk < N_RADIAL)
            tl.atomic_add(out_part_w0 + rk[:, None] * RAD_GATE + rh[None, :], acc_dw0_g, mask=m_w0)
            tl.atomic_add(
                out_part_w0 + rk[:, None] * RAD_GATE + (rh[None, :] + RAD_HID), acc_dw0_v, mask=m_w0
            )
            tl.atomic_add(
                out_part_w1 + rh[:, None] * C + rc[None, :],
                acc_dw1,
                mask=hm[:, None] & cmC[None, :],
            )
        else:
            tl.store(out_part_freqs + pid * N_RADIAL + rk, acc_dfreqs, mask=rk < N_RADIAL)
            w0_base = out_part_w0 + pid * (N_RADIAL * RAD_GATE)
            tl.store(w0_base + rk[:, None] * RAD_GATE + rh[None, :], acc_dw0_g, mask=m_w0)
            tl.store(
                w0_base + rk[:, None] * RAD_GATE + (rh[None, :] + RAD_HID), acc_dw0_v, mask=m_w0
            )
            w1_base = out_part_w1 + pid * (RAD_HID * C)
            tl.store(
                w1_base + rh[:, None] * C + rc[None, :], acc_dw1, mask=hm[:, None] & cmC[None, :]
            )

    @triton.jit(do_not_specialize=("N_E_BLK",))
    def k11a_reduce_edge_partials(
        part_freqs,  # (N_E_BLK, N_RADIAL)
        part_w0,  # (N_E_BLK, N_RADIAL * RAD_GATE)
        part_w1,  # (N_E_BLK, RAD_HID * C)
        out_gfreqs,  # (N_RADIAL,)
        out_gw0,  # (N_RADIAL * RAD_GATE,)
        out_gw1,  # (RAD_HID * C,)
        N_E_BLK,
        C: tl.constexpr,
        N_RADIAL: tl.constexpr,
        RAD_HID: tl.constexpr,
        RAD_GATE: tl.constexpr,
    ):
        """Parallel grid(8,) reduction of edge-block partials directly into flat_g."""
        pid = tl.program_id(0)
        r128 = tl.arange(0, 128)
        off0 = pid * 128
        W0 = N_RADIAL * RAD_GATE
        W1 = RAD_HID * C

        for o0 in range(0, W0, 8 * 128):
            idx = o0 + off0 + r128
            m0 = idx < W0
            acc = tl.zeros((128,), dtype=tl.float32)
            for i in range(N_E_BLK):
                acc += tl.load(part_w0 + i * W0 + idx, mask=m0, other=0.0)
            tl.store(out_gw0 + idx, acc, mask=m0)

        for o0 in range(0, W1, 8 * 128):
            idx = o0 + off0 + r128
            m1 = idx < W1
            acc = tl.zeros((128,), dtype=tl.float32)
            for i in range(N_E_BLK):
                acc += tl.load(part_w1 + i * W1 + idx, mask=m1, other=0.0)
            tl.store(out_gw1 + idx, acc, mask=m1)

        for o0 in range(0, N_RADIAL, 8 * 128):
            idx = o0 + off0 + r128
            mf = idx < N_RADIAL
            acc = tl.zeros((128,), dtype=tl.float32)
            for i in range(N_E_BLK):
                acc += tl.load(part_freqs + i * N_RADIAL + idx, mask=mf, other=0.0)
            tl.store(out_gfreqs + idx, acc, mask=mf)

    @triton.jit(do_not_specialize=("N_PAD", "N_RO_BLK", "U"))
    def k11b_reduce_ro_and_pair_film_bwd(
        fi_ptr,
        all_ctype,  # (M, N_PAD)
        uniq_ptr,  # (U,) int64
        part_dA1,  # (N_RO_BLK, C1*C1)
        part_dA2,  # (N_RO_BLK, 16)
        part_dP2,  # (N_RO_BLK, 8)
        part_dctebd,  # (N_RO_BLK, U_PAD, C)
        part_dscale,  # (N_PAD, U_PAD, C)
        part_dshift,  # (N_PAD, U_PAD, C)
        part_dP1,  # (N_RO_BLK, C1*K1)
        pf_w0_ptr,  # (PAIR_IN, PAIR_GATE)
        pf_w1_ptr,  # (PAIR_HID, PAIR_IN)
        pf_zin_ptr,  # (P_PAD, PAIR_IN)
        pf_gate_ptr,  # (P_PAD, PAIR_HID)
        pf_val_ptr,  # (P_PAD, PAIR_HID)
        pf_th_ptr,  # (P_PAD, PAIR_IN)
        out_gA1,  # (C1*C1,)
        out_gA2,  # (16,)
        out_gP2,  # (8,)
        out_gpf_w0,  # (PAIR_IN, PAIR_GATE)
        out_gpf_w1,  # (PAIR_HID, PAIR_IN)
        out_gtebd,  # (119, C)
        out_gP1,  # (C1*K1,) or 1-elem dummy
        N_PAD,
        N_RO_BLK,
        U,
        U_PAD: tl.constexpr,
        P_PAD: tl.constexpr,
        C: tl.constexpr,
        C1: tl.constexpr,
        K1: tl.constexpr,
        MOMENT_W: tl.constexpr,
        DIM_OUT: tl.constexpr,
        PAIR_IN: tl.constexpr,
        PAIR_HID: tl.constexpr,
        PAIR_GATE: tl.constexpr,
        PG_PAD: tl.constexpr,
        HAS_P1: tl.constexpr,
    ):
        """Reduction of A1, A2, P2, P1 + pair_film backward + type_embedding grads."""
        fi = tl.load(fi_ptr).to(tl.int64)
        n_base = fi * N_PAD

        # 1. Reduce A1 (C1*C1), A2 (16), P2 (8) and (when HAS_P1) P1 (C1*K1)
        r64 = tl.arange(0, 64)
        WA1 = C1 * C1
        WA2 = 4 * 4
        WP2 = 4 * 2
        acc_a1 = tl.zeros((64,), dtype=tl.float32)
        acc_a2 = tl.zeros((64,), dtype=tl.float32)
        acc_p2 = tl.zeros((64,), dtype=tl.float32)
        for b in range(N_RO_BLK):
            acc_a1 += tl.load(part_dA1 + b * WA1 + r64, mask=r64 < WA1, other=0.0)
            acc_a2 += tl.load(part_dA2 + b * WA2 + r64, mask=r64 < WA2, other=0.0)
            acc_p2 += tl.load(part_dP2 + b * WP2 + r64, mask=r64 < WP2, other=0.0)
        tl.store(out_gA1 + r64, acc_a1, mask=r64 < WA1)
        tl.store(out_gA2 + r64, acc_a2, mask=r64 < WA2)
        tl.store(out_gP2 + r64, acc_p2, mask=r64 < WP2)

        if HAS_P1:
            WP1 = C1 * K1
            acc_p1 = tl.zeros((64,), dtype=tl.float32)
            for b in range(N_RO_BLK):
                acc_p1 += tl.load(part_dP1 + b * WP1 + r64, mask=r64 < WP1, other=0.0)
            tl.store(out_gP1 + r64, acc_p1, mask=r64 < WP1)

        # 2. Reduce dscale & dshift across atoms in vectorized chunks of 16 atoms!
        P = U * U
        rp = tl.arange(0, P_PAD)
        pm = rp < P
        rc = tl.arange(0, PAIR_IN)
        is_s = rc < C
        c_mod = rc & (C - 1)
        a_idx = rp // U
        b_idx = rp % U
        r16 = tl.arange(0, 16)

        d_pair = tl.zeros((P_PAD, PAIR_IN), dtype=tl.float32)
        for i0 in range(0, N_PAD, 16):
            ri = i0 + r16
            nm = ri < N_PAD
            dc = tl.load(all_ctype + n_base + ri, mask=nm, other=-1)  # (16,)
            # Accumulate per src_c u_s = 0..U-1 using a single (P_PAD, 16) @ (16, PAIR_IN) dot!
            for u_s in range(U):
                # Pair p matches atom j iff a_idx[p] == dc[j] and b_idx[p] == u_s
                match = (
                    (pm[:, None])
                    & (b_idx[:, None] == u_s)
                    & (a_idx[:, None] == dc[None, :])
                    & nm[None, :]
                )
                w_m = tl.where(match, 1.0, 0.0)  # (P_PAD, 16)
                qm = nm[:, None] & (rc[None, :] < PAIR_IN)
                ds_blk = tl.load(
                    part_dscale + (ri[:, None] * U_PAD + u_s) * C + c_mod[None, :],
                    mask=qm,
                    other=0.0,
                )
                dh_blk = tl.load(
                    part_dshift + (ri[:, None] * U_PAD + u_s) * C + c_mod[None, :],
                    mask=qm,
                    other=0.0,
                )
                pair_blk = tl.where(is_s[None, :], ds_blk, dh_blk)  # (16, PAIR_IN)
                d_pair += tl.dot(w_m, pair_blk, input_precision="ieee")

        pmt = pm[:, None] & (rc[None, :] < PAIR_IN)
        th = tl.load(pf_th_ptr + rp[:, None] * PAIR_IN + rc[None, :], mask=pmt, other=0.0)
        d_out = tl.where(pmt, 0.1 * d_pair * (1.0 - th * th), 0.0)

        # 3. Backprop through pair_film SwiGLU MLP (pf_w1, pf_w0, pf_zin)
        rh = tl.arange(0, PG_PAD)
        hm = rh < PAIR_HID
        m_ph = pm[:, None] & hm[None, :]
        m_h_in = hm[:, None] & (rc[None, :] < PAIR_IN)
        m_in_h = (rc[:, None] < PAIR_IN) & hm[None, :]
        gate = tl.load(pf_gate_ptr + rp[:, None] * PAIR_HID + rh[None, :], mask=m_ph, other=0.0)
        val = tl.load(pf_val_ptr + rp[:, None] * PAIR_HID + rh[None, :], mask=m_ph, other=0.0)
        sg = tl.sigmoid(gate)
        silu_g = gate * sg
        dsilu_g = sg * (1.0 + gate * (1.0 - sg))
        h = tl.where(m_ph, silu_g * val, 0.0)

        gw1 = tl.dot(tl.trans(h), d_out, input_precision="ieee")
        tl.store(out_gpf_w1 + rh[:, None] * PAIR_IN + rc[None, :], gw1, mask=m_h_in)

        w1 = tl.load(pf_w1_ptr + rh[:, None] * PAIR_IN + rc[None, :], mask=m_h_in, other=0.0)
        g_h = tl.dot(d_out, tl.trans(w1), input_precision="ieee")
        g_gate = tl.where(m_ph, g_h * dsilu_g * val, 0.0)
        g_val = tl.where(m_ph, g_h * silu_g, 0.0)

        zin = tl.load(pf_zin_ptr + rp[:, None] * PAIR_IN + rc[None, :], mask=pmt, other=0.0)
        gw0_g = tl.dot(tl.trans(zin), g_gate, input_precision="ieee")
        gw0_v = tl.dot(tl.trans(zin), g_val, input_precision="ieee")
        tl.store(out_gpf_w0 + rc[:, None] * PAIR_GATE + rh[None, :], gw0_g, mask=m_in_h)
        tl.store(
            out_gpf_w0 + rc[:, None] * PAIR_GATE + (rh[None, :] + PAIR_HID), gw0_v, mask=m_in_h
        )

        w0_g = tl.load(pf_w0_ptr + rc[:, None] * PAIR_GATE + rh[None, :], mask=m_in_h, other=0.0)
        w0_v = tl.load(
            pf_w0_ptr + rc[:, None] * PAIR_GATE + (rh[None, :] + PAIR_HID), mask=m_in_h, other=0.0
        )
        g_zin = tl.dot(g_gate, tl.trans(w0_g), input_precision="ieee") + tl.dot(
            g_val, tl.trans(w0_v), input_precision="ieee"
        )

        # 4. Combine ALL type_embedding gradients for each active element u = 0..U-1
        d_sh_part = tl.where(pm[:, None] & (~is_s[None, :]), d_pair, 0.0)
        rC = tl.arange(0, C)
        for u_idx in range(U):
            orig_u = tl.load(uniq_ptr + u_idx)
            acc_c = tl.zeros((C,), dtype=tl.float32)
            for b in range(N_RO_BLK):
                acc_c += tl.load(part_dctebd + (b * U_PAD + u_idx) * C + rC)

            ma = pm & (a_idx == u_idx)
            mb = pm & (b_idx == u_idx)
            sum_a_zin = tl.sum(tl.where(ma[:, None], g_zin, 0.0), axis=0)
            sum_b_zin = tl.sum(tl.where(mb[:, None], g_zin, 0.0), axis=0)
            sum_ab_sh = tl.sum(
                tl.where(ma[:, None], d_sh_part, 0.0) + tl.where(mb[:, None], d_sh_part, 0.0),
                axis=0,
            )

            lo = tl.where(is_s, sum_a_zin, 0.0)
            hi = tl.where(is_s, 0.0, sum_b_zin + sum_ab_sh)
            pair_u = tl.sum(tl.reshape(lo + hi, (2, C)), axis=0)
            tl.store(out_gtebd + orig_u * C + rC, acc_c + pair_u)


def is_l4_dpa4c_supported(model, u_types):
    """Fail-closed eligibility check for the layout-driven L4 DPA4C engine.

    Thin delegate: the authoritative gate lives next to the layout so that the
    runtime and the layout can never disagree about which grades are served.
    """
    from deepmd_musa_replay.dpa4c_l4 import is_dpa4c_l4_supported

    return is_dpa4c_l4_supported(model, u_types)


class L4BucketRuntime:
    """Layout-driven zero-Inductor L4 Triton-MUSA runtime for one static-padded frame bucket.

    Every intermediate buffer width and every kernel ``tl.constexpr`` is derived
    from the :class:`Dpa4cL4Layout` passed to :meth:`__init__`, so a single
    runtime instance serves the whole ``lmax=2`` grade family (``Nano``/``Mini``/
    ``Neo``).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        layout: "Dpa4cL4Layout",
        ds: dict[str, torch.Tensor],
        uniq_g: torch.Tensor,
        u_types: int,
        n_pad: int,
        e_pad: int,
        flat_p: torch.Tensor,
        flat_g: torch.Tensor,
        flat_m: torch.Tensor,
        flat_v: torch.Tensor,
        fused_adam_kernel: Any,
        sched_fi: torch.Tensor,
        sched_lr: torch.Tensor,
        sched_bc1: torch.Tensor,
        sched_bc2: torch.Tensor,
        sched_pe: torch.Tensor,
        sched_pf: torch.Tensor,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        device: torch.device | None = None,
    ) -> None:
        if not _TRITON_AVAILABLE:
            raise RuntimeError(
                "L4BucketRuntime requires Triton/MUSA; triton is not importable on this host"
            )
        from deepmd_musa_replay.dpa4c_l4 import Dpa4cL4Layout

        if not isinstance(layout, Dpa4cL4Layout):
            raise TypeError(f"`layout` must be a Dpa4cL4Layout, got {type(layout).__name__}")

        def _pow2_ge(value: int, minimum: int = 1) -> int:
            value = max(int(value), int(minimum))
            return 1 << (value - 1).bit_length()

        self.layout = layout
        self.dev = device or flat_p.device
        self.ds = ds
        self.uniq_g = uniq_g
        self.u = int(u_types)
        self.u_pad = 4 if self.u <= 4 else 8
        self.p_pad = 16 if self.u <= 4 else 64
        self.n_pad = int(n_pad)
        self.e_pad = int(e_pad)
        self.bn_ro = 32
        self.n_ro_blk = triton.cdiv(self.n_pad, self.bn_ro)
        self.bn_fit = 16
        self.n_fit_blk = triton.cdiv(self.n_pad, self.bn_fit)
        self.bk_wg = 16
        self.be_mlp = 16
        self.n_e_blk = min(56, max(1, triton.cdiv(self.e_pad, self.be_mlp)))

        # --- Widths derived from the layout ---------------------------------------
        self.C = int(layout.channels)
        self.C1 = int(layout.degree_channels[1])
        self.C2 = int(layout.degree_channels[2])
        self.K1 = int(layout.k1)
        self.K2 = int(layout.k2)
        self.HAS_P1 = bool(layout.has_degree_one_probe)
        self.MOMENT_W = int(layout.moment_width)
        self.DIM_OUT = int(layout.dim_out)
        self.N_RADIAL = int(layout.n_radial)
        self.PAIR_IN = int(layout.pair_input)
        self.PAIR_HID = int(layout.pair_hidden)
        self.PAIR_GATE = int(layout.pair_gate)
        self.PAIR_OUT = int(layout.pair_out)
        self.RAD_HID = int(layout.radial_hidden)
        self.RAD_GATE = int(layout.radial_gate)
        self.GRAM1_OFF = int(layout.gram1_off)
        self.GRAM1_SIZE = int(layout.gram1_size)
        self.GRAM2_OFF = int(layout.gram2_off)
        self.GRAM2_SIZE = int(layout.gram2_size)
        self.BISPEC_OFF = int(layout.bispec_off)
        self.QUARTIC_OFF = int(layout.quartic_off)
        self.DIV_OFF = int(layout.div_off)
        self.TEBD_OFF = int(layout.tebd_off)

        # Fitting-net hidden widths (DIM_OUT -> N0 -> N1 -> N2 -> 1).
        neuron = tuple(int(width) for width in layout.neuron)
        if len(neuron) < 3:
            neuron = tuple(int(shape[1]) for shape in layout.fitting_layer_shapes[:3])
        self.N0, self.N1, self.N2 = neuron[0], neuron[1], neuron[2]

        # Weight-gradient tile grid for k8c: one 32x32 block per (row, col) tile of
        # W0/W1/W2 plus a final program for W3/b3.
        _tiles = lambda rows, cols: ((rows + 31) // 32) * ((cols + 31) // 32)
        self.n_wg_blk = (
            _tiles(self.DIM_OUT, self.N0) + _tiles(self.N0, self.N1) + _tiles(self.N1, self.N2) + 1
        )

        # --- Pad tile sizes (powers of two >= the layout width) --------------------
        self.PG_PAD = _pow2_ge(self.PAIR_HID)
        self.RH_PAD = _pow2_ge(self.RAD_HID)
        self.NR_PAD = _pow2_ge(self.N_RADIAL)
        self.C_PAD = int(max(16, self.C))
        self.V_PAD = _pow2_ge(self.C1)
        self.K_PAD = _pow2_ge(self.K1)

        # Probe payload widths: P/dP is 5 harmonics x K2; gQ/bQ is two 3x3 blocks.
        self.P_W = 5 * self.K2
        self.Q_W = 12

        # --- Appended kernel constexpr arguments, grouped by kernel family ---------
        self.k1_kw = dict(
            C=self.C,
            PAIR_IN=self.PAIR_IN,
            PAIR_HID=self.PAIR_HID,
            PAIR_GATE=self.PAIR_GATE,
            PG_PAD=self.PG_PAD,
            N_RADIAL=self.N_RADIAL,
            RAD_GATE=self.RAD_GATE,
            RAD_HID=self.RAD_HID,
        )
        self.edge_fwd_kw = dict(
            C=self.C,
            C1=self.C1,
            C2=self.C2,
            MOMENT_W=self.MOMENT_W,
            N_RADIAL=self.N_RADIAL,
            RAD_HID=self.RAD_HID,
            RAD_GATE=self.RAD_GATE,
            NR_PAD=self.NR_PAD,
            RH_PAD=self.RH_PAD,
            C_PAD=self.C_PAD,
        )
        self.ro_kw = dict(
            C=self.C,
            C1=self.C1,
            C2=self.C2,
            K1=self.K1,
            K2=self.K2,
            MOMENT_W=self.MOMENT_W,
            DIM_OUT=self.DIM_OUT,
            HAS_P1=self.HAS_P1,
            GRAM1_OFF=self.GRAM1_OFF,
            GRAM1_SIZE=self.GRAM1_SIZE,
            GRAM2_OFF=self.GRAM2_OFF,
            GRAM2_SIZE=self.GRAM2_SIZE,
            BISPEC_OFF=self.BISPEC_OFF,
            QUARTIC_OFF=self.QUARTIC_OFF,
            DIV_OFF=self.DIV_OFF,
            TEBD_OFF=self.TEBD_OFF,
            V_PAD=self.V_PAD,
            K_PAD=self.K_PAD,
        )
        self.fit_kw = dict(DIM_OUT=self.DIM_OUT, N0=self.N0, N1=self.N1, N2=self.N2)
        self.k6_kw = dict(C=self.C, C1=self.C1, C2=self.C2, MOMENT_W=self.MOMENT_W)
        self.k9b_kw = dict(
            C=self.C,
            C1=self.C1,
            C2=self.C2,
            K2=self.K2,
            MOMENT_W=self.MOMENT_W,
            DIM_OUT=self.DIM_OUT,
            GRAM2_OFF=self.GRAM2_OFF,
            BISPEC_OFF=self.BISPEC_OFF,
            QUARTIC_OFF=self.QUARTIC_OFF,
            DIV_OFF=self.DIV_OFF,
        )
        self.k10b_kw = dict(
            C=self.C,
            N_RADIAL=self.N_RADIAL,
            RAD_HID=self.RAD_HID,
            RAD_GATE=self.RAD_GATE,
            NR_PAD=self.NR_PAD,
            RH_PAD=self.RH_PAD,
            C_PAD=self.C_PAD,
        )
        self.k11a_kw = dict(
            C=self.C,
            N_RADIAL=self.N_RADIAL,
            RAD_HID=self.RAD_HID,
            RAD_GATE=self.RAD_GATE,
        )
        self.k11b_kw = dict(
            C=self.C,
            C1=self.C1,
            K1=self.K1,
            HAS_P1=self.HAS_P1,
            MOMENT_W=self.MOMENT_W,
            DIM_OUT=self.DIM_OUT,
            PAIR_IN=self.PAIR_IN,
            PAIR_HID=self.PAIR_HID,
            PAIR_GATE=self.PAIR_GATE,
            PG_PAD=self.PG_PAD,
        )

        self.flat_p = flat_p
        self.flat_g = flat_g
        self.flat_m = flat_m
        self.flat_v = flat_v
        self.tot_n = int(flat_p.numel())
        self.fused_adam_kernel = fused_adam_kernel
        self.grid_adam = (triton.cdiv(self.tot_n, 256),)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        self.sched_fi = sched_fi
        self.sched_lr = sched_lr
        self.sched_bc1 = sched_bc1
        self.sched_bc2 = sched_bc2
        self.sched_pe = sched_pe
        self.sched_pf = sched_pf

        # Bind model parameter data/grad views inside flat_p/flat_g.
        am = model.atomic_model
        desc = am.descriptor
        net0 = am.fitting_net.nets[0]
        self.tebd_p, self.tebd_g = (
            desc.type_embedding.adam_type_embedding.data,
            desc.type_embedding.adam_type_embedding.grad,
        )
        self.pf_w0, self.pf_w0_g = (
            desc.pair_film.network.layers[0].w.data,
            desc.pair_film.network.layers[0].w.grad,
        )
        self.pf_w1, self.pf_w1_g = (
            desc.pair_film.network.layers[1].w.data,
            desc.pair_film.network.layers[1].w.grad,
        )
        self.freqs_p, self.freqs_g = desc.radial_basis.adam_freqs.data.view(
            self.N_RADIAL
        ), desc.radial_basis.adam_freqs.grad.view(self.N_RADIAL)
        self.rad_w0, self.rad_w0_g = (
            desc.radial_embedding.layers[0].w.data,
            desc.radial_embedding.layers[0].w.grad,
        )
        self.rad_w1, self.rad_w1_g = (
            desc.radial_embedding.layers[1].w.data,
            desc.radial_embedding.layers[1].w.grad,
        )
        self.a1_p, self.a1_g = (
            desc.readout.channel_alignment[0].w.data,
            desc.readout.channel_alignment[0].w.grad,
        )
        self.a2_p, self.a2_g = (
            desc.readout.channel_alignment[1].w.data,
            desc.readout.channel_alignment[1].w.grad,
        )
        self.p2_p, self.p2_g = (
            desc.readout.probe_projections[1].w.data,
            desc.readout.probe_projections[1].w.grad,
        )
        if self.HAS_P1:
            self.p1_p, self.p1_g = (
                desc.readout.probe_projections[0].w.data,
                desc.readout.probe_projections[0].w.grad,
            )
        else:
            self.p1_p = torch.zeros(1, dtype=torch.float32, device=self.dev)
            self.p1_g = torch.zeros(1, dtype=torch.float32, device=self.dev)
        self.f_w0, self.f_w0_g = net0.layers[0].w.data, net0.layers[0].w.grad
        self.f_b0, self.f_b0_g = net0.layers[0].b.data, net0.layers[0].b.grad
        self.f_w1, self.f_w1_g = net0.layers[1].w.data, net0.layers[1].w.grad
        self.f_b1, self.f_b1_g = net0.layers[1].b.data, net0.layers[1].b.grad
        self.f_w2, self.f_w2_g = net0.layers[2].w.data, net0.layers[2].w.grad
        self.f_b2, self.f_b2_g = net0.layers[2].b.data, net0.layers[2].b.grad
        self.f_w3, self.f_w3_g = net0.layers[3].w.data, net0.layers[3].w.grad
        self.f_b3, self.f_b3_g = net0.layers[3].b.data, net0.layers[3].b.grad

        self.mean_b = desc.mean.detach().to(device=self.dev, dtype=torch.float32).contiguous()
        self.inv_std_b = (
            1.0 / desc.stddev.detach().to(device=self.dev, dtype=torch.float32)
        ).contiguous()

        # Static step scalars & intermediate workspace buffers (MUSAGraph-safe!).
        d = self.dev
        self.cur_step = torch.zeros(1, dtype=torch.int64, device=d)
        self.cur_fi = torch.zeros(1, dtype=torch.int64, device=d)
        self.cur_lr = torch.zeros(1, dtype=torch.float32, device=d)
        self.cur_bc1 = torch.ones(1, dtype=torch.float32, device=d)
        self.cur_bc2 = torch.ones(1, dtype=torch.float32, device=d)
        self.cur_pe = torch.ones(1, dtype=torch.float32, device=d)
        self.cur_pf = torch.ones(1, dtype=torch.float32, device=d)
        self.cur_e = ds["e"][0:1].clone()
        self.cur_inv_ne = ds["inv_ne"][0:1].clone()
        self.cur_inv_n = ds["inv_n"][0:1].clone()
        self.cur_inv_3n = ds["inv_3n"][0:1].clone()
        self.cur_fe = ds["fe"][0:1].clone()
        self.cur_ff = ds["ff"][0:1].clone()

        self.act_tebd = torch.zeros((self.p_pad, self.C), dtype=torch.float32, device=d)
        self.scale_b = torch.zeros((self.p_pad, self.C), dtype=torch.float32, device=d)
        self.shift_b = torch.zeros((self.p_pad, self.C), dtype=torch.float32, device=d)
        self.pf_zin = torch.zeros((self.p_pad, self.PAIR_IN), dtype=torch.float32, device=d)
        self.pf_gate = torch.zeros((self.p_pad, self.PAIR_HID), dtype=torch.float32, device=d)
        self.pf_val = torch.zeros((self.p_pad, self.PAIR_HID), dtype=torch.float32, device=d)
        self.pf_th = torch.zeros((self.p_pad, self.PAIR_OUT), dtype=torch.float32, device=d)

        np_, ep_ = self.n_pad, self.e_pad
        self.moments_b = torch.zeros((np_, self.MOMENT_W), dtype=torch.float32, device=d)
        self.buf_rad = torch.zeros((ep_, self.C), dtype=torch.float32, device=d)
        self.buf_drad = torch.zeros((ep_, self.C), dtype=torch.float32, device=d)
        self.df_b = torch.zeros((np_, self.DIM_OUT), dtype=torch.float32, device=d)
        self.atom_e_b = torch.zeros((np_,), dtype=torch.float32, device=d)
        self.g_df_b = torch.zeros((np_, self.DIM_OUT), dtype=torch.float32, device=d)
        self.z1_b = torch.zeros((np_, self.N0), dtype=torch.float32, device=d)
        self.z2_b = torch.zeros((np_, self.N1), dtype=torch.float32, device=d)
        self.z3_b = torch.zeros((np_, self.N2), dtype=torch.float32, device=d)
        self.h1_b = torch.zeros((np_, self.N0), dtype=torch.float32, device=d)
        self.h2_b = torch.zeros((np_, self.N1), dtype=torch.float32, device=d)
        self.h3_b = torch.zeros((np_, self.N2), dtype=torch.float32, device=d)
        self.gz1_b = torch.zeros((np_, self.N0), dtype=torch.float32, device=d)
        self.gz2_b = torch.zeros((np_, self.N1), dtype=torch.float32, device=d)
        self.gz3_b = torch.zeros((np_, self.N2), dtype=torch.float32, device=d)
        self.gh1_b = torch.zeros((np_, self.N0), dtype=torch.float32, device=d)
        self.gh2_b = torch.zeros((np_, self.N1), dtype=torch.float32, device=d)
        self.gM_b = torch.zeros((np_, self.MOMENT_W), dtype=torch.float32, device=d)
        self.gS_b = torch.zeros((np_, self.MOMENT_W), dtype=torch.float32, device=d)
        self.gd0_b = torch.zeros((np_,), dtype=torch.float32, device=d)
        self.gdp_b = torch.zeros((np_,), dtype=torch.float32, device=d)
        self.buf_fe = torch.zeros((ep_, 3), dtype=torch.float32, device=d)
        self.f_dst_b = torch.zeros((np_, 3), dtype=torch.float32, device=d)
        self.forces_b = torch.zeros((np_, 3), dtype=torch.float32, device=d)

        self.out_ep = torch.zeros(1, dtype=torch.float32, device=d)
        self.out_loss = torch.zeros(1, dtype=torch.float32, device=d)
        self.out_me = torch.zeros(1, dtype=torch.float32, device=d)
        self.out_mf = torch.zeros(1, dtype=torch.float32, device=d)
        self.out_ae = torch.zeros(1, dtype=torch.float32, device=d)
        self.out_gf = torch.zeros((np_, 3), dtype=torch.float32, device=d)

        self.dot_M_b = torch.zeros((np_, self.MOMENT_W), dtype=torch.float32, device=d)
        self.dot_D_b = torch.zeros((np_, 2), dtype=torch.float32, device=d)
        self.dot_df_b = torch.zeros((np_, self.DIM_OUT), dtype=torch.float32, device=d)
        self.P_b = torch.zeros((np_, self.P_W), dtype=torch.float32, device=d)
        self.dP_b = torch.zeros((np_, self.P_W), dtype=torch.float32, device=d)
        self.gQ_b = torch.zeros((np_, self.Q_W), dtype=torch.float32, device=d)
        self.bQ_b = torch.zeros((np_, self.Q_W), dtype=torch.float32, device=d)
        self.bar_df_b = torch.zeros((np_, self.DIM_OUT), dtype=torch.float32, device=d)
        self.tz1_b = torch.zeros((np_, self.N0), dtype=torch.float32, device=d)
        self.tz2_b = torch.zeros((np_, self.N1), dtype=torch.float32, device=d)
        self.tz3_b = torch.zeros((np_, self.N2), dtype=torch.float32, device=d)
        self.th1_b = torch.zeros((np_, self.N0), dtype=torch.float32, device=d)
        self.th2_b = torch.zeros((np_, self.N1), dtype=torch.float32, device=d)
        self.th3_b = torch.zeros((np_, self.N2), dtype=torch.float32, device=d)
        self.bz1_b = torch.zeros((np_, self.N0), dtype=torch.float32, device=d)
        self.bz2_b = torch.zeros((np_, self.N1), dtype=torch.float32, device=d)
        self.bz3_b = torch.zeros((np_, self.N2), dtype=torch.float32, device=d)
        self.bar_S_b = torch.zeros((np_, self.MOMENT_W), dtype=torch.float32, device=d)

        self.buf_wrad = torch.zeros((ep_, self.C), dtype=torch.float32, device=d)
        self.buf_wdrad = torch.zeros((ep_, self.C), dtype=torch.float32, device=d)
        self.part_dA1 = torch.zeros(
            (self.n_ro_blk, self.C1 * self.C1), dtype=torch.float32, device=d
        )
        self.part_dP1 = torch.zeros(
            (self.n_ro_blk, self.K1 * self.C1), dtype=torch.float32, device=d
        )
        self.part_dA2 = torch.zeros(
            (self.n_ro_blk, self.C2 * self.C2), dtype=torch.float32, device=d
        )
        self.part_dP2 = torch.zeros(
            (self.n_ro_blk, self.C2 * self.K2), dtype=torch.float32, device=d
        )
        self.part_dctebd = torch.zeros(
            (self.n_ro_blk, self.u_pad, self.C), dtype=torch.float32, device=d
        )
        self.part_freqs = torch.zeros((self.n_e_blk, self.N_RADIAL), dtype=torch.float32, device=d)
        self.part_w0 = torch.zeros(
            (self.n_e_blk, self.N_RADIAL * self.RAD_GATE), dtype=torch.float32, device=d
        )
        self.part_w1 = torch.zeros(
            (self.n_e_blk, self.RAD_HID * self.C), dtype=torch.float32, device=d
        )
        self.part_dscale = torch.zeros((np_, self.u_pad, self.C), dtype=torch.float32, device=d)
        self.part_dshift = torch.zeros((np_, self.u_pad, self.C), dtype=torch.float32, device=d)
        self.part_sf_b = torch.zeros((np_,), dtype=torch.float32, device=d)
        import os as _os

        self.use_fused_fit = _os.environ.get("DPA_OPT_L4_FUSED_FIT", "0").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
            "",
        )
        self.use_multistream = _os.environ.get(
            "DPA_OPT_L4_MULTISTREAM", "1"
        ).strip().lower() not in ("0", "false", "no", "off", "")
        self.use_atomic_reduce = _os.environ.get(
            "DPA_OPT_L4_ATOMIC_REDUCE", "0"
        ).strip().lower() not in ("0", "false", "no", "off", "")
        self.s_aux = torch.musa.Stream(device=d) if self.use_multistream else None
        self.ev_after_8b = torch.musa.Event() if self.use_multistream else None
        self.ev_after_10a = torch.musa.Event() if self.use_multistream else None
        self.ev_done_aux = torch.musa.Event() if self.use_multistream else None

    def precompile_parallel(self, max_workers: int = 16) -> None:
        """Parallelize cold-start Triton-MUSA compilation via native AsyncCompileMode."""
        import concurrent.futures
        from triton.runtime import _async_compile

        ds = self.ds
        np_, ep_ = self.n_pad, self.e_pad
        n_ro, n_fit = self.n_ro_blk, self.n_fit_blk
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            with _async_compile.AsyncCompileMode(ex):
                for adv in (True, False):
                    k1_step_and_pair_film.warmup(
                        self.cur_step,
                        self.sched_fi,
                        self.sched_lr,
                        self.sched_bc1,
                        self.sched_bc2,
                        self.sched_pe,
                        self.sched_pf,
                        ds["e"],
                        ds["inv_ne"],
                        ds["inv_n"],
                        ds["inv_3n"],
                        ds["fe"],
                        ds["ff"],
                        self.cur_fi,
                        self.cur_lr,
                        self.cur_bc1,
                        self.cur_bc2,
                        self.cur_pe,
                        self.cur_pf,
                        self.cur_e,
                        self.cur_inv_ne,
                        self.cur_inv_n,
                        self.cur_inv_3n,
                        self.cur_fe,
                        self.cur_ff,
                        self.tebd_p,
                        self.uniq_g,
                        self.pf_w0,
                        self.pf_w1,
                        self.act_tebd,
                        self.scale_b,
                        self.shift_b,
                        self.pf_zin,
                        self.pf_gate,
                        self.pf_val,
                        self.pf_th,
                        self.forces_b,
                        self.freqs_g,
                        self.rad_w0_g,
                        self.rad_w1_g,
                        np_,
                        self.u,
                        P_PAD=self.p_pad,
                        ADVANCE_STEP=adv,
                        ZERO_ATOMIC_BUFS=self.use_atomic_reduce,
                        num_warps=16,
                        num_stages=1,
                        grid=(1,),
                        **self.k1_kw,
                    )
                k2_edge_fwd_csr.warmup(
                    self.cur_fi,
                    ds["row_ptr"],
                    ds["inv_div0"],
                    ds["inv_divp"],
                    ds["cp"],
                    ds["r"],
                    ds["inv_r"],
                    ds["ux"],
                    ds["uy"],
                    ds["uz"],
                    ds["chi"],
                    self.freqs_p,
                    self.rad_w0,
                    self.rad_w1,
                    self.scale_b,
                    self.shift_b,
                    self.moments_b,
                    self.buf_rad,
                    self.buf_drad,
                    np_,
                    ep_,
                    BLOCK_E=64,
                    num_warps=8,
                    num_stages=1,
                    grid=(np_,),
                    **self.edge_fwd_kw,
                )
                k3_readout_fwd.warmup(
                    self.cur_fi,
                    ds["ctype"],
                    ds["div0"],
                    ds["divp"],
                    self.moments_b,
                    self.act_tebd,
                    self.a1_p,
                    self.a2_p,
                    self.p2_p,
                    self.p1_p,
                    self.mean_b,
                    self.inv_std_b,
                    self.df_b,
                    np_,
                    BLOCK_N=self.bn_ro,
                    grid=(n_ro,),
                    **self.ro_kw,
                )
                if self.use_fused_fit:
                    k4_fit_fwd_bwd_fused.warmup(
                        self.cur_fi,
                        ds["amask"],
                        self.df_b,
                        self.f_w0,
                        self.f_b0,
                        self.f_w1,
                        self.f_b1,
                        self.f_w2,
                        self.f_b2,
                        self.f_w3,
                        self.f_b3,
                        self.atom_e_b,
                        self.z1_b,
                        self.z2_b,
                        self.z3_b,
                        self.h1_b,
                        self.h2_b,
                        self.h3_b,
                        self.g_df_b,
                        self.gz1_b,
                        self.gz2_b,
                        self.gz3_b,
                        np_,
                        BLOCK_N=self.bn_fit,
                        num_warps=8,
                        num_stages=2,
                        grid=(n_fit,),
                        **self.fit_kw,
                    )
                else:
                    k4a_fit_fwd.warmup(
                        self.cur_fi,
                        ds["amask"],
                        self.df_b,
                        self.f_w0,
                        self.f_b0,
                        self.f_w1,
                        self.f_b1,
                        self.f_w2,
                        self.f_b2,
                        self.f_w3,
                        self.f_b3,
                        self.atom_e_b,
                        self.z1_b,
                        self.z2_b,
                        self.z3_b,
                        self.h1_b,
                        self.h2_b,
                        self.h3_b,
                        np_,
                        BLOCK_N=self.bn_fit,
                        num_warps=8,
                        num_stages=3,
                        grid=(n_fit,),
                        **self.fit_kw,
                    )
                    k4b_fit_bwd_df.warmup(
                        self.cur_fi,
                        ds["amask"],
                        self.z1_b,
                        self.z2_b,
                        self.z3_b,
                        self.f_w0,
                        self.f_w1,
                        self.f_w2,
                        self.f_w3,
                        self.g_df_b,
                        self.gz1_b,
                        self.gz2_b,
                        self.gz3_b,
                        np_,
                        BLOCK_N=self.bn_fit,
                        num_warps=8,
                        num_stages=3,
                        grid=(n_fit,),
                        **self.fit_kw,
                    )
                k5_readout_bwd_1st.warmup(
                    self.cur_fi,
                    ds["inv_div0"],
                    ds["inv_divp"],
                    self.moments_b,
                    self.g_df_b,
                    self.inv_std_b,
                    self.a1_p,
                    self.a2_p,
                    self.p2_p,
                    self.p1_p,
                    self.gM_b,
                    self.gS_b,
                    self.gd0_b,
                    self.gdp_b,
                    np_,
                    BLOCK_N=self.bn_ro,
                    grid=(n_ro,),
                    **self.ro_kw,
                )
                if self.use_atomic_reduce:
                    k6_edge_force_atomic_csr.warmup(
                        self.cur_fi,
                        ds["row_ptr"],
                        ds["src"],
                        ds["cp"],
                        ds["inv_r"],
                        ds["ux"],
                        ds["uy"],
                        ds["uz"],
                        ds["chi"],
                        ds["dchi"],
                        self.buf_rad,
                        self.buf_drad,
                        self.scale_b,
                        self.shift_b,
                        self.gS_b,
                        self.gd0_b,
                        self.gdp_b,
                        self.forces_b,
                        np_,
                        ep_,
                        BLOCK_E=64,
                        num_warps=16,
                        num_stages=1,
                        grid=(np_,),
                        **self.k6_kw,
                    )
                else:
                    k6a_edge_force_csr.warmup(
                        self.cur_fi,
                        ds["row_ptr"],
                        ds["cp"],
                        ds["inv_r"],
                        ds["ux"],
                        ds["uy"],
                        ds["uz"],
                        ds["chi"],
                        ds["dchi"],
                        self.buf_rad,
                        self.buf_drad,
                        self.scale_b,
                        self.shift_b,
                        self.gS_b,
                        self.gd0_b,
                        self.gdp_b,
                        self.buf_fe,
                        self.f_dst_b,
                        np_,
                        ep_,
                        BLOCK_E=64,
                        num_warps=16,
                        num_stages=1,
                        grid=(np_,),
                        **self.k6_kw,
                    )
                    k6b_src_force_csc.warmup(
                        self.cur_fi,
                        ds["amask"],
                        ds["src_row_ptr"],
                        ds["src_eidx"],
                        self.buf_fe,
                        self.f_dst_b,
                        self.forces_b,
                        np_,
                        ep_,
                        BLOCK_E=64,
                        grid=(np_,),
                    )
                k6c_loss_and_gf.warmup(
                    self.cur_fi,
                    ds["amask"],
                    ds["f"],
                    self.atom_e_b,
                    self.forces_b,
                    self.cur_e,
                    self.cur_inv_ne,
                    self.cur_inv_n,
                    self.cur_inv_3n,
                    self.cur_fe,
                    self.cur_ff,
                    self.cur_pe,
                    self.cur_pf,
                    self.out_ep,
                    self.out_loss,
                    self.out_me,
                    self.out_mf,
                    self.out_ae,
                    self.out_gf,
                    np_,
                    grid=(1,),
                )
                k7_edge_jvp_csr.warmup(
                    self.cur_fi,
                    ds["row_ptr"],
                    ds["inv_div0"],
                    ds["inv_divp"],
                    ds["src"],
                    ds["cp"],
                    ds["inv_r"],
                    ds["ux"],
                    ds["uy"],
                    ds["uz"],
                    ds["chi"],
                    ds["dchi"],
                    self.buf_rad,
                    self.buf_drad,
                    self.scale_b,
                    self.shift_b,
                    self.moments_b,
                    self.out_gf,
                    self.dot_M_b,
                    self.dot_D_b,
                    np_,
                    ep_,
                    BLOCK_E=64,
                    num_warps=8,
                    num_stages=1,
                    grid=(np_,),
                    **self.edge_fwd_kw,
                )
                k8a_readout_jvp.warmup(
                    self.moments_b,
                    self.dot_M_b,
                    self.dot_D_b,
                    self.a1_p,
                    self.a2_p,
                    self.p2_p,
                    self.p1_p,
                    self.inv_std_b,
                    self.dot_df_b,
                    self.P_b,
                    self.dP_b,
                    np_,
                    BLOCK_N=self.bn_ro,
                    grid=(n_ro,),
                    **self.ro_kw,
                )
                if self.use_fused_fit:
                    k8b_fit_jvp_2nd_bwd_fused.warmup(
                        self.cur_fi,
                        ds["amask"],
                        self.out_ae,
                        self.dot_df_b,
                        self.z1_b,
                        self.z2_b,
                        self.z3_b,
                        self.gz2_b,
                        self.gz3_b,
                        self.f_w0,
                        self.f_w1,
                        self.f_w2,
                        self.f_w3,
                        self.tz1_b,
                        self.tz2_b,
                        self.tz3_b,
                        self.th1_b,
                        self.th2_b,
                        self.th3_b,
                        self.bar_df_b,
                        self.bz1_b,
                        self.bz2_b,
                        self.bz3_b,
                        np_,
                        BLOCK_N=self.bn_fit,
                        num_warps=8,
                        num_stages=2,
                        grid=(n_fit,),
                        **self.fit_kw,
                    )
                else:
                    k8b1_fit_jvp.warmup(
                        self.dot_df_b,
                        self.z1_b,
                        self.z2_b,
                        self.z3_b,
                        self.f_w0,
                        self.f_w1,
                        self.f_w2,
                        self.tz1_b,
                        self.tz2_b,
                        self.tz3_b,
                        self.th1_b,
                        self.th2_b,
                        self.th3_b,
                        np_,
                        BLOCK_N=self.bn_fit,
                        num_warps=8,
                        num_stages=3,
                        grid=(n_fit,),
                        **self.fit_kw,
                    )
                    k8b2_fit_2nd_bwd.warmup(
                        self.cur_fi,
                        ds["amask"],
                        self.out_ae,
                        self.z1_b,
                        self.z2_b,
                        self.z3_b,
                        self.tz1_b,
                        self.tz2_b,
                        self.tz3_b,
                        self.gz2_b,
                        self.gz3_b,
                        self.f_w0,
                        self.f_w1,
                        self.f_w2,
                        self.f_w3,
                        self.bar_df_b,
                        self.bz1_b,
                        self.bz2_b,
                        self.bz3_b,
                        np_,
                        BLOCK_N=self.bn_fit,
                        num_warps=8,
                        num_stages=3,
                        grid=(n_fit,),
                        **self.fit_kw,
                    )
                k8c_fit_weight_grads.warmup(
                    self.cur_fi,
                    ds["amask"],
                    self.out_ae,
                    self.df_b,
                    self.dot_df_b,
                    self.h1_b,
                    self.h2_b,
                    self.h3_b,
                    self.th1_b,
                    self.th2_b,
                    self.th3_b,
                    self.gz1_b,
                    self.gz2_b,
                    self.gz3_b,
                    self.bz1_b,
                    self.bz2_b,
                    self.bz3_b,
                    self.f_w0_g,
                    self.f_b0_g,
                    self.f_w1_g,
                    self.f_b1_g,
                    self.f_w2_g,
                    self.f_b2_g,
                    self.f_w3_g,
                    self.f_b3_g,
                    np_,
                    BLOCK_K=self.bk_wg,
                    num_warps=4,
                    num_stages=1,
                    grid=(self.n_wg_blk,),
                    **self.fit_kw,
                )
                k9a_ro_2nd_l1.warmup(
                    self.cur_fi,
                    ds["ctype"],
                    ds["inv_div0"],
                    ds["inv_divp"],
                    self.moments_b,
                    self.dot_M_b,
                    self.dot_D_b,
                    self.gM_b,
                    self.g_df_b,
                    self.bar_df_b,
                    self.inv_std_b,
                    self.a1_p,
                    self.P_b,
                    self.dP_b,
                    self.p1_p,
                    self.bar_S_b,
                    self.part_dA1,
                    self.part_dP1,
                    self.part_dctebd,
                    self.gQ_b,
                    self.bQ_b,
                    np_,
                    BLOCK_N=self.bn_ro,
                    U=self.u,
                    U_PAD=self.u_pad,
                    grid=(n_ro,),
                    **self.ro_kw,
                )
                k9b_ro_2nd_l2.warmup(
                    self.cur_fi,
                    ds["inv_divp"],
                    self.moments_b,
                    self.dot_M_b,
                    self.dot_D_b,
                    self.gM_b,
                    self.g_df_b,
                    self.bar_df_b,
                    self.inv_std_b,
                    self.a2_p,
                    self.p2_p,
                    self.P_b,
                    self.dP_b,
                    self.gQ_b,
                    self.bQ_b,
                    self.bar_S_b,
                    self.part_dA2,
                    self.part_dP2,
                    np_,
                    BLOCK_N=self.bn_ro,
                    grid=(n_ro,),
                    **self.k9b_kw,
                )
                k10a_edge_grad_rad_csr.warmup(
                    self.cur_fi,
                    ds["ctype"],
                    ds["row_ptr"],
                    ds["src"],
                    ds["cp"],
                    ds["inv_r"],
                    ds["ux"],
                    ds["uy"],
                    ds["uz"],
                    ds["chi"],
                    ds["dchi"],
                    self.buf_rad,
                    self.buf_drad,
                    self.scale_b,
                    self.gS_b,
                    self.bar_S_b,
                    self.out_gf,
                    self.buf_wrad,
                    self.buf_wdrad,
                    self.part_dscale,
                    self.part_dshift,
                    np_,
                    ep_,
                    self.u,
                    U_PAD=self.u_pad,
                    BLOCK_E=64,
                    num_warps=16,
                    num_stages=1,
                    grid=(np_,),
                    **self.edge_fwd_kw,
                )
                if self.use_atomic_reduce:
                    k10b_edge_bwd_mlp.warmup(
                        self.cur_fi,
                        ds["row_ptr"],
                        ds["r"],
                        ds["inv_r"],
                        self.buf_wrad,
                        self.buf_wdrad,
                        self.freqs_p,
                        self.rad_w0,
                        self.rad_w1,
                        self.freqs_g,
                        self.rad_w0_g,
                        self.rad_w1_g,
                        np_,
                        ep_,
                        self.n_e_blk,
                        BLOCK_E=self.be_mlp,
                        DIRECT_ATOMIC=True,
                        num_warps=16,
                        num_stages=1,
                        grid=(self.n_e_blk,),
                        **self.k10b_kw,
                    )
                else:
                    k10b_edge_bwd_mlp.warmup(
                        self.cur_fi,
                        ds["row_ptr"],
                        ds["r"],
                        ds["inv_r"],
                        self.buf_wrad,
                        self.buf_wdrad,
                        self.freqs_p,
                        self.rad_w0,
                        self.rad_w1,
                        self.part_freqs,
                        self.part_w0,
                        self.part_w1,
                        np_,
                        ep_,
                        self.n_e_blk,
                        BLOCK_E=self.be_mlp,
                        DIRECT_ATOMIC=False,
                        num_warps=16,
                        num_stages=1,
                        grid=(self.n_e_blk,),
                        **self.k10b_kw,
                    )
                    k11a_reduce_edge_partials.warmup(
                        self.part_freqs,
                        self.part_w0,
                        self.part_w1,
                        self.freqs_g,
                        self.rad_w0_g,
                        self.rad_w1_g,
                        self.n_e_blk,
                        grid=(8,),
                        **self.k11a_kw,
                    )
                k11b_reduce_ro_and_pair_film_bwd.warmup(
                    self.cur_fi,
                    ds["ctype"],
                    self.uniq_g,
                    self.part_dA1,
                    self.part_dA2,
                    self.part_dP2,
                    self.part_dctebd,
                    self.part_dscale,
                    self.part_dshift,
                    self.part_dP1,
                    self.pf_w0,
                    self.pf_w1,
                    self.pf_zin,
                    self.pf_gate,
                    self.pf_val,
                    self.pf_th,
                    self.a1_g,
                    self.a2_g,
                    self.p2_g,
                    self.pf_w0_g,
                    self.pf_w1_g,
                    self.tebd_g,
                    self.p1_g,
                    np_,
                    self.n_ro_blk,
                    self.u,
                    U_PAD=self.u_pad,
                    P_PAD=self.p_pad,
                    num_warps=16,
                    num_stages=1,
                    grid=(1,),
                    **self.k11b_kw,
                )
                self.fused_adam_kernel.warmup(
                    self.flat_p,
                    self.flat_g,
                    self.flat_m,
                    self.flat_v,
                    self.cur_lr,
                    self.cur_bc1,
                    self.cur_bc2,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    self.weight_decay,
                    self.tot_n,
                    256,
                    grid=self.grid_adam,
                )

    def run_stage_a(
        self,
        advance_step: bool = True,
        ds_override: dict[str, torch.Tensor] | None = None,
        n_pad_override: int | None = None,
        e_pad_override: int | None = None,
        overlap_loss_aux: bool = False,
    ) -> None:
        """Execute Stage A (forward + analytical forces + loss + G_F)."""
        ds = ds_override if ds_override is not None else self.ds
        np_ = self.n_pad if n_pad_override is None else int(n_pad_override)
        ep_ = self.e_pad if e_pad_override is None else int(e_pad_override)
        n_ro = triton.cdiv(np_, self.bn_ro)
        n_fit = triton.cdiv(np_, self.bn_fit)
        k1_step_and_pair_film[(1,)](
            self.cur_step,
            self.sched_fi,
            self.sched_lr,
            self.sched_bc1,
            self.sched_bc2,
            self.sched_pe,
            self.sched_pf,
            ds["e"],
            ds["inv_ne"],
            ds["inv_n"],
            ds["inv_3n"],
            ds["fe"],
            ds["ff"],
            self.cur_fi,
            self.cur_lr,
            self.cur_bc1,
            self.cur_bc2,
            self.cur_pe,
            self.cur_pf,
            self.cur_e,
            self.cur_inv_ne,
            self.cur_inv_n,
            self.cur_inv_3n,
            self.cur_fe,
            self.cur_ff,
            self.tebd_p,
            self.uniq_g,
            self.pf_w0,
            self.pf_w1,
            self.act_tebd,
            self.scale_b,
            self.shift_b,
            self.pf_zin,
            self.pf_gate,
            self.pf_val,
            self.pf_th,
            self.forces_b,
            self.freqs_g,
            self.rad_w0_g,
            self.rad_w1_g,
            np_,
            self.u,
            P_PAD=self.p_pad,
            ADVANCE_STEP=advance_step,
            ZERO_ATOMIC_BUFS=self.use_atomic_reduce,
            num_warps=16,
            num_stages=1,
            **self.k1_kw,
        )
        k2_edge_fwd_csr[(np_,)](
            self.cur_fi,
            ds["row_ptr"],
            ds["inv_div0"],
            ds["inv_divp"],
            ds["cp"],
            ds["r"],
            ds["inv_r"],
            ds["ux"],
            ds["uy"],
            ds["uz"],
            ds["chi"],
            self.freqs_p,
            self.rad_w0,
            self.rad_w1,
            self.scale_b,
            self.shift_b,
            self.moments_b,
            self.buf_rad,
            self.buf_drad,
            np_,
            ep_,
            BLOCK_E=64,
            num_warps=8,
            num_stages=1,
            **self.edge_fwd_kw,
        )
        k3_readout_fwd[(n_ro,)](
            self.cur_fi,
            ds["ctype"],
            ds["div0"],
            ds["divp"],
            self.moments_b,
            self.act_tebd,
            self.a1_p,
            self.a2_p,
            self.p2_p,
            self.p1_p,
            self.mean_b,
            self.inv_std_b,
            self.df_b,
            np_,
            BLOCK_N=self.bn_ro,
            **self.ro_kw,
        )
        if self.use_fused_fit:
            k4_fit_fwd_bwd_fused[(n_fit,)](
                self.cur_fi,
                ds["amask"],
                self.df_b,
                self.f_w0,
                self.f_b0,
                self.f_w1,
                self.f_b1,
                self.f_w2,
                self.f_b2,
                self.f_w3,
                self.f_b3,
                self.atom_e_b,
                self.z1_b,
                self.z2_b,
                self.z3_b,
                self.h1_b,
                self.h2_b,
                self.h3_b,
                self.g_df_b,
                self.gz1_b,
                self.gz2_b,
                self.gz3_b,
                np_,
                BLOCK_N=self.bn_fit,
                num_warps=8,
                num_stages=2,
                **self.fit_kw,
            )
        else:
            k4a_fit_fwd[(n_fit,)](
                self.cur_fi,
                ds["amask"],
                self.df_b,
                self.f_w0,
                self.f_b0,
                self.f_w1,
                self.f_b1,
                self.f_w2,
                self.f_b2,
                self.f_w3,
                self.f_b3,
                self.atom_e_b,
                self.z1_b,
                self.z2_b,
                self.z3_b,
                self.h1_b,
                self.h2_b,
                self.h3_b,
                np_,
                BLOCK_N=self.bn_fit,
                num_warps=8,
                num_stages=3,
                **self.fit_kw,
            )
            k4b_fit_bwd_df[(n_fit,)](
                self.cur_fi,
                ds["amask"],
                self.z1_b,
                self.z2_b,
                self.z3_b,
                self.f_w0,
                self.f_w1,
                self.f_w2,
                self.f_w3,
                self.g_df_b,
                self.gz1_b,
                self.gz2_b,
                self.gz3_b,
                np_,
                BLOCK_N=self.bn_fit,
                num_warps=8,
                num_stages=3,
                **self.fit_kw,
            )
        k5_readout_bwd_1st[(n_ro,)](
            self.cur_fi,
            ds["inv_div0"],
            ds["inv_divp"],
            self.moments_b,
            self.g_df_b,
            self.inv_std_b,
            self.a1_p,
            self.a2_p,
            self.p2_p,
            self.p1_p,
            self.gM_b,
            self.gS_b,
            self.gd0_b,
            self.gdp_b,
            np_,
            BLOCK_N=self.bn_ro,
            **self.ro_kw,
        )
        if self.use_atomic_reduce:
            k6_edge_force_atomic_csr[(np_,)](
                self.cur_fi,
                ds["row_ptr"],
                ds["src"],
                ds["cp"],
                ds["inv_r"],
                ds["ux"],
                ds["uy"],
                ds["uz"],
                ds["chi"],
                ds["dchi"],
                self.buf_rad,
                self.buf_drad,
                self.scale_b,
                self.shift_b,
                self.gS_b,
                self.gd0_b,
                self.gdp_b,
                self.forces_b,
                np_,
                ep_,
                BLOCK_E=64,
                num_warps=16,
                num_stages=1,
                **self.k6_kw,
            )
        else:
            k6a_edge_force_csr[(np_,)](
                self.cur_fi,
                ds["row_ptr"],
                ds["cp"],
                ds["inv_r"],
                ds["ux"],
                ds["uy"],
                ds["uz"],
                ds["chi"],
                ds["dchi"],
                self.buf_rad,
                self.buf_drad,
                self.scale_b,
                self.shift_b,
                self.gS_b,
                self.gd0_b,
                self.gdp_b,
                self.buf_fe,
                self.f_dst_b,
                np_,
                ep_,
                BLOCK_E=64,
                num_warps=16,
                num_stages=1,
                **self.k6_kw,
            )
            k6b_src_force_csc[(np_,)](
                self.cur_fi,
                ds["amask"],
                ds["src_row_ptr"],
                ds["src_eidx"],
                self.buf_fe,
                self.f_dst_b,
                self.forces_b,
                np_,
                ep_,
                BLOCK_E=64,
            )
        k6c_loss_and_gf[(1,)](
            self.cur_fi,
            ds["amask"],
            ds["f"],
            self.atom_e_b,
            self.forces_b,
            self.cur_e,
            self.cur_inv_ne,
            self.cur_inv_n,
            self.cur_inv_3n,
            self.cur_fe,
            self.cur_ff,
            self.cur_pe,
            self.cur_pf,
            self.out_ep,
            self.out_loss,
            self.out_me,
            self.out_mf,
            self.out_ae,
            self.out_gf,
            np_,
        )

    def run_stage_b(self, do_adam: bool = True) -> None:
        """Execute Stage B (2nd-order backward -> all params in flat_g + optional FusedAdam)."""
        ds = self.ds
        np_, ep_ = self.n_pad, self.e_pad
        k7_edge_jvp_csr[(np_,)](
            self.cur_fi,
            ds["row_ptr"],
            ds["inv_div0"],
            ds["inv_divp"],
            ds["src"],
            ds["cp"],
            ds["inv_r"],
            ds["ux"],
            ds["uy"],
            ds["uz"],
            ds["chi"],
            ds["dchi"],
            self.buf_rad,
            self.buf_drad,
            self.scale_b,
            self.shift_b,
            self.moments_b,
            self.out_gf,
            self.dot_M_b,
            self.dot_D_b,
            np_,
            ep_,
            BLOCK_E=64,
            num_warps=8,
            num_stages=1,
            **self.edge_fwd_kw,
        )
        k8a_readout_jvp[(self.n_ro_blk,)](
            self.moments_b,
            self.dot_M_b,
            self.dot_D_b,
            self.a1_p,
            self.a2_p,
            self.p2_p,
            self.p1_p,
            self.inv_std_b,
            self.dot_df_b,
            self.P_b,
            self.dP_b,
            np_,
            BLOCK_N=self.bn_ro,
            **self.ro_kw,
        )
        if self.use_fused_fit:
            k8b_fit_jvp_2nd_bwd_fused[(self.n_fit_blk,)](
                self.cur_fi,
                ds["amask"],
                self.out_ae,
                self.dot_df_b,
                self.z1_b,
                self.z2_b,
                self.z3_b,
                self.gz2_b,
                self.gz3_b,
                self.f_w0,
                self.f_w1,
                self.f_w2,
                self.f_w3,
                self.tz1_b,
                self.tz2_b,
                self.tz3_b,
                self.th1_b,
                self.th2_b,
                self.th3_b,
                self.bar_df_b,
                self.bz1_b,
                self.bz2_b,
                self.bz3_b,
                np_,
                BLOCK_N=self.bn_fit,
                num_warps=8,
                num_stages=2,
                **self.fit_kw,
            )
        else:
            k8b1_fit_jvp[(self.n_fit_blk,)](
                self.dot_df_b,
                self.z1_b,
                self.z2_b,
                self.z3_b,
                self.f_w0,
                self.f_w1,
                self.f_w2,
                self.tz1_b,
                self.tz2_b,
                self.tz3_b,
                self.th1_b,
                self.th2_b,
                self.th3_b,
                np_,
                BLOCK_N=self.bn_fit,
                num_warps=8,
                num_stages=3,
                **self.fit_kw,
            )
            k8b2_fit_2nd_bwd[(self.n_fit_blk,)](
                self.cur_fi,
                ds["amask"],
                self.out_ae,
                self.z1_b,
                self.z2_b,
                self.z3_b,
                self.tz1_b,
                self.tz2_b,
                self.tz3_b,
                self.gz2_b,
                self.gz3_b,
                self.f_w0,
                self.f_w1,
                self.f_w2,
                self.f_w3,
                self.bar_df_b,
                self.bz1_b,
                self.bz2_b,
                self.bz3_b,
                np_,
                BLOCK_N=self.bn_fit,
                num_warps=8,
                num_stages=3,
                **self.fit_kw,
            )

        if self.use_multistream and self.s_aux is not None:
            s_main = torch.musa.current_stream(self.dev)
            self.ev_after_8b.record(s_main)
            self.s_aux.wait_event(self.ev_after_8b)
            with torch.musa.stream(self.s_aux):
                k8c_fit_weight_grads[(self.n_wg_blk,)](
                    self.cur_fi,
                    ds["amask"],
                    self.out_ae,
                    self.df_b,
                    self.dot_df_b,
                    self.h1_b,
                    self.h2_b,
                    self.h3_b,
                    self.th1_b,
                    self.th2_b,
                    self.th3_b,
                    self.gz1_b,
                    self.gz2_b,
                    self.gz3_b,
                    self.bz1_b,
                    self.bz2_b,
                    self.bz3_b,
                    self.f_w0_g,
                    self.f_b0_g,
                    self.f_w1_g,
                    self.f_b1_g,
                    self.f_w2_g,
                    self.f_b2_g,
                    self.f_w3_g,
                    self.f_b3_g,
                    np_,
                    BLOCK_K=self.bk_wg,
                    num_warps=4,
                    num_stages=1,
                    **self.fit_kw,
                )
        else:
            k8c_fit_weight_grads[(self.n_wg_blk,)](
                self.cur_fi,
                ds["amask"],
                self.out_ae,
                self.df_b,
                self.dot_df_b,
                self.h1_b,
                self.h2_b,
                self.h3_b,
                self.th1_b,
                self.th2_b,
                self.th3_b,
                self.gz1_b,
                self.gz2_b,
                self.gz3_b,
                self.bz1_b,
                self.bz2_b,
                self.bz3_b,
                self.f_w0_g,
                self.f_b0_g,
                self.f_w1_g,
                self.f_b1_g,
                self.f_w2_g,
                self.f_b2_g,
                self.f_w3_g,
                self.f_b3_g,
                np_,
                BLOCK_K=self.bk_wg,
                num_warps=4,
                num_stages=1,
                **self.fit_kw,
            )
        k9a_ro_2nd_l1[(self.n_ro_blk,)](
            self.cur_fi,
            ds["ctype"],
            ds["inv_div0"],
            ds["inv_divp"],
            self.moments_b,
            self.dot_M_b,
            self.dot_D_b,
            self.gM_b,
            self.g_df_b,
            self.bar_df_b,
            self.inv_std_b,
            self.a1_p,
            self.P_b,
            self.dP_b,
            self.p1_p,
            self.bar_S_b,
            self.part_dA1,
            self.part_dP1,
            self.part_dctebd,
            self.gQ_b,
            self.bQ_b,
            np_,
            BLOCK_N=self.bn_ro,
            U=self.u,
            U_PAD=self.u_pad,
            **self.ro_kw,
        )
        k9b_ro_2nd_l2[(self.n_ro_blk,)](
            self.cur_fi,
            ds["inv_divp"],
            self.moments_b,
            self.dot_M_b,
            self.dot_D_b,
            self.gM_b,
            self.g_df_b,
            self.bar_df_b,
            self.inv_std_b,
            self.a2_p,
            self.p2_p,
            self.P_b,
            self.dP_b,
            self.gQ_b,
            self.bQ_b,
            self.bar_S_b,
            self.part_dA2,
            self.part_dP2,
            np_,
            BLOCK_N=self.bn_ro,
            **self.k9b_kw,
        )
        k10a_edge_grad_rad_csr[(np_,)](
            self.cur_fi,
            ds["ctype"],
            ds["row_ptr"],
            ds["src"],
            ds["cp"],
            ds["inv_r"],
            ds["ux"],
            ds["uy"],
            ds["uz"],
            ds["chi"],
            ds["dchi"],
            self.buf_rad,
            self.buf_drad,
            self.scale_b,
            self.gS_b,
            self.bar_S_b,
            self.out_gf,
            self.buf_wrad,
            self.buf_wdrad,
            self.part_dscale,
            self.part_dshift,
            np_,
            ep_,
            self.u,
            U_PAD=self.u_pad,
            BLOCK_E=64,
            num_warps=16,
            num_stages=1,
            **self.edge_fwd_kw,
        )
        if self.use_multistream and self.s_aux is not None:
            s_main = torch.musa.current_stream(self.dev)
            self.ev_after_10a.record(s_main)
            self.s_aux.wait_event(self.ev_after_10a)
            with torch.musa.stream(self.s_aux):
                k11b_reduce_ro_and_pair_film_bwd[(1,)](
                    self.cur_fi,
                    ds["ctype"],
                    self.uniq_g,
                    self.part_dA1,
                    self.part_dA2,
                    self.part_dP2,
                    self.part_dctebd,
                    self.part_dscale,
                    self.part_dshift,
                    self.part_dP1,
                    self.pf_w0,
                    self.pf_w1,
                    self.pf_zin,
                    self.pf_gate,
                    self.pf_val,
                    self.pf_th,
                    self.a1_g,
                    self.a2_g,
                    self.p2_g,
                    self.pf_w0_g,
                    self.pf_w1_g,
                    self.tebd_g,
                    self.p1_g,
                    np_,
                    self.n_ro_blk,
                    self.u,
                    U_PAD=self.u_pad,
                    P_PAD=self.p_pad,
                    num_warps=16,
                    num_stages=1,
                    **self.k11b_kw,
                )
                self.ev_done_aux.record(self.s_aux)
            if self.use_atomic_reduce:
                k10b_edge_bwd_mlp[(self.n_e_blk,)](
                    self.cur_fi,
                    ds["row_ptr"],
                    ds["r"],
                    ds["inv_r"],
                    self.buf_wrad,
                    self.buf_wdrad,
                    self.freqs_p,
                    self.rad_w0,
                    self.rad_w1,
                    self.freqs_g,
                    self.rad_w0_g,
                    self.rad_w1_g,
                    np_,
                    ep_,
                    self.n_e_blk,
                    BLOCK_E=self.be_mlp,
                    DIRECT_ATOMIC=True,
                    num_warps=16,
                    num_stages=1,
                    **self.k10b_kw,
                )
            else:
                k10b_edge_bwd_mlp[(self.n_e_blk,)](
                    self.cur_fi,
                    ds["row_ptr"],
                    ds["r"],
                    ds["inv_r"],
                    self.buf_wrad,
                    self.buf_wdrad,
                    self.freqs_p,
                    self.rad_w0,
                    self.rad_w1,
                    self.part_freqs,
                    self.part_w0,
                    self.part_w1,
                    np_,
                    ep_,
                    self.n_e_blk,
                    BLOCK_E=self.be_mlp,
                    DIRECT_ATOMIC=False,
                    num_warps=16,
                    num_stages=1,
                    **self.k10b_kw,
                )
                k11a_reduce_edge_partials[(8,)](
                    self.part_freqs,
                    self.part_w0,
                    self.part_w1,
                    self.freqs_g,
                    self.rad_w0_g,
                    self.rad_w1_g,
                    self.n_e_blk,
                    **self.k11a_kw,
                )
            s_main.wait_event(self.ev_done_aux)
        else:
            if self.use_atomic_reduce:
                k10b_edge_bwd_mlp[(self.n_e_blk,)](
                    self.cur_fi,
                    ds["row_ptr"],
                    ds["r"],
                    ds["inv_r"],
                    self.buf_wrad,
                    self.buf_wdrad,
                    self.freqs_p,
                    self.rad_w0,
                    self.rad_w1,
                    self.freqs_g,
                    self.rad_w0_g,
                    self.rad_w1_g,
                    np_,
                    ep_,
                    self.n_e_blk,
                    BLOCK_E=self.be_mlp,
                    DIRECT_ATOMIC=True,
                    num_warps=16,
                    num_stages=1,
                    **self.k10b_kw,
                )
            else:
                k10b_edge_bwd_mlp[(self.n_e_blk,)](
                    self.cur_fi,
                    ds["row_ptr"],
                    ds["r"],
                    ds["inv_r"],
                    self.buf_wrad,
                    self.buf_wdrad,
                    self.freqs_p,
                    self.rad_w0,
                    self.rad_w1,
                    self.part_freqs,
                    self.part_w0,
                    self.part_w1,
                    np_,
                    ep_,
                    self.n_e_blk,
                    BLOCK_E=self.be_mlp,
                    DIRECT_ATOMIC=False,
                    num_warps=16,
                    num_stages=1,
                    **self.k10b_kw,
                )
                k11a_reduce_edge_partials[(8,)](
                    self.part_freqs,
                    self.part_w0,
                    self.part_w1,
                    self.freqs_g,
                    self.rad_w0_g,
                    self.rad_w1_g,
                    self.n_e_blk,
                    **self.k11a_kw,
                )
            k11b_reduce_ro_and_pair_film_bwd[(1,)](
                self.cur_fi,
                ds["ctype"],
                self.uniq_g,
                self.part_dA1,
                self.part_dA2,
                self.part_dP2,
                self.part_dctebd,
                self.part_dscale,
                self.part_dshift,
                self.part_dP1,
                self.pf_w0,
                self.pf_w1,
                self.pf_zin,
                self.pf_gate,
                self.pf_val,
                self.pf_th,
                self.a1_g,
                self.a2_g,
                self.p2_g,
                self.pf_w0_g,
                self.pf_w1_g,
                self.tebd_g,
                self.p1_g,
                np_,
                self.n_ro_blk,
                self.u,
                U_PAD=self.u_pad,
                P_PAD=self.p_pad,
                num_warps=16,
                num_stages=1,
                **self.k11b_kw,
            )
        if do_adam:
            self.fused_adam_kernel[self.grid_adam](
                self.flat_p,
                self.flat_g,
                self.flat_m,
                self.flat_v,
                self.cur_lr,
                self.cur_bc1,
                self.cur_bc2,
                self.beta1,
                self.beta2,
                self.eps,
                self.weight_decay,
                self.tot_n,
                256,
            )

    def run_train_step(self, advance_step: bool = True, do_adam: bool = True) -> None:
        self.run_stage_a(advance_step=advance_step, overlap_loss_aux=True)
        self.run_stage_b(do_adam=do_adam)

    def capture_musagraph(self, chunk_k: int = 1) -> Any:
        """Warmup & capture `chunk_k` full training steps in one MUSAGraph."""
        chunk_k = max(1, int(chunk_k))
        saved_p = self.flat_p.clone()
        saved_m = self.flat_m.clone()
        saved_v = self.flat_v.clone()
        saved_step = self.cur_step.clone()

        self.flat_g.zero_()
        for _ in range(3):
            self.cur_step.zero_()
            self.run_train_step(advance_step=True, do_adam=True)
        torch.musa.synchronize()

        s = torch.musa.Stream()
        s.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(s):
            for _ in range(3):
                self.cur_step.zero_()
                self.run_train_step(advance_step=True, do_adam=True)
        torch.musa.current_stream().wait_stream(s)
        self.cur_step.zero_()

        mg = torch.musa.MUSAGraph()
        with torch.musa.graph(mg):
            for _ in range(chunk_k):
                self.run_train_step(advance_step=True, do_adam=True)
        torch.musa.synchronize()

        # Restore exact initial weights & step counter after warmup/capture!
        self.flat_p.copy_(saved_p)
        self.flat_m.copy_(saved_m)
        self.flat_v.copy_(saved_v)
        self.flat_g.zero_()
        self.cur_step.copy_(saved_step)
        return mg

    def eval_val_frame(
        self, val_ds: dict[str, torch.Tensor], vi: int, pe_v: float, pf_v: float
    ) -> tuple[float, float, float]:
        """Evaluate Stage A loss & E/F MSE on a static-padded validation frame."""
        self.cur_fi.fill_(int(vi))
        self.cur_pe.fill_(float(pe_v))
        self.cur_pf.fill_(float(pf_v))
        self.cur_e.copy_(val_ds["e"][vi : vi + 1])
        self.cur_inv_ne.copy_(val_ds["inv_ne"][vi : vi + 1])
        self.cur_inv_n.copy_(val_ds["inv_n"][vi : vi + 1])
        self.cur_inv_3n.copy_(val_ds["inv_3n"][vi : vi + 1])
        self.cur_fe.copy_(val_ds["fe"][vi : vi + 1])
        self.cur_ff.copy_(val_ds["ff"][vi : vi + 1])
        self.run_stage_a(advance_step=False, ds_override=val_ds)
        return (
            float(self.out_loss[0].item()),
            float(self.out_me[0].item()),
            float(self.out_mf[0].item()),
        )
