#!/usr/bin/env python3
"""Report FP32 versus independent CPU FP64 HybridMuon references."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepmd_musa_replay.hybridmuon_fused import (
    reference_hybridmuon_orthogonalize,
    reference_hybridmuon_orthogonalize_fp64,
)


def main() -> None:
    torch.manual_seed(20261218)
    shapes = [(70, 96)] * 6 + [(96, 96)] * 4
    matrices = []
    for index, shape in enumerate(shapes):
        update = torch.randn(shape, dtype=torch.float32)
        fp32 = reference_hybridmuon_orthogonalize(update).double()
        fp64 = reference_hybridmuon_orthogonalize_fp64(update)
        error = (fp32 - fp64).abs().max()
        scale = fp64.abs().max().clamp_min(1.0e-30)
        matrices.append(
            {
                "index": index,
                "shape": list(shape),
                "max_relative_inf_error": float(error / scale),
            }
        )
    print(
        json.dumps(
            {
                "dtype": "fp32_vs_cpu_fp64",
                "seed": 20261218,
                "matrices": matrices,
                "max_relative_inf_error": max(
                    item["max_relative_inf_error"] for item in matrices
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
