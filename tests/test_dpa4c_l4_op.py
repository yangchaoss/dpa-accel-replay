# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU contract for the dispatched ``deepmd::dpa4c_l4_layout`` entry.

The operator is pure and device-agnostic, so the width contract the Triton
kernels rely on is exercised here without a MUSA device.
"""

import torch

from deepmd_musa_replay import dpa4c_l4, dpa4c_l4_op


def test_op_is_registered():
    assert torch.ops.deepmd.dpa4c_l4_layout is not None


def test_op_returns_layout_contract():
    assert dpa4c_l4_op.dpa4c_l4_layout(32, 2, 16, [192, 192, 192], 3, 3) == (
        [32, 8, 4],
        76,
        144,
        4,
        2,
        True,
    )
    assert dpa4c_l4_op.dpa4c_l4_layout(8, 2, 16, [96, 96, 96], 3, 3) == (
        [8, 4, 4],
        40,
        70,
        4,
        2,
        False,
    )


def test_op_matches_build_layout():
    layout = dpa4c_l4.build_layout(64, 2, 16, [256, 256, 256], 3, 5)
    degree_channels, moment_width, dim_out, k1, k2, has_p1 = torch.ops.deepmd.dpa4c_l4_layout(
        64, 2, 16, [256, 256, 256], 3, 5
    )
    assert degree_channels == list(layout.degree_channels)
    assert (moment_width, dim_out, k1, k2, has_p1) == (
        layout.moment_width,
        layout.dim_out,
        layout.k1,
        layout.k2,
        layout.has_degree_one_probe,
    )
