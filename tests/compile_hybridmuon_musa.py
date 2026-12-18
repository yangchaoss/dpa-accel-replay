# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile both fused MUSA kernels on the selected card without timing them."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch_musa  # noqa: F401

from deepmd_musa_replay.hybridmuon_fused import fused_hybridmuon_update_


device = torch.device(os.environ.get("MUSA_DEVICE", "musa:0"))
for shape in ((70, 96), (96, 96)):
    parameter = torch.zeros(shape, dtype=torch.float32, device=device)
    update = torch.randn(shape, dtype=torch.float32, device=device)
    fused_hybridmuon_update_(parameter, update, learning_rate=0.0, matrix_scale=1.0)
torch.musa.synchronize(device)
print("HYBRIDMUON_KERNEL_COMPILE PASS", device, flush=True)
