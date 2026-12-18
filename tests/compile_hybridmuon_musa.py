# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile the single-launch FP32 batch kernel on the selected card."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch_musa  # noqa: F401

from deepmd_musa_replay.hybridmuon_fused import fused_hybridmuon_step_


device = torch.device(os.environ.get("MUSA_DEVICE", "musa:0"))
shapes = [(70, 96)] * 6 + [(96, 96)] * 4
parameters = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in shapes]
updates = [torch.randn(shape, dtype=torch.float32, device=device) for shape in shapes]
fused_hybridmuon_step_(parameters, updates, learning_rate=0.0, matrix_scales=[1.0] * 10)
torch.musa.synchronize(device)
print("HYBRIDMUON_FP32_SINGLE_LAUNCH_COMPILE PASS", device, flush=True)
