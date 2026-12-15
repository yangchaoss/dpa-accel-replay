# SPDX-License-Identifier: LGPL-3.0-or-later
"""Lazy registration. Import the device runtime only on demand."""


def factory():
    from .engine import ShapeBucketGraphEngine

    return ShapeBucketGraphEngine


try:
    from deepmd.pt_expt.accelerator import register_provider
except ModuleNotFoundError as exc:
    if exc.name != "deepmd.pt_expt.accelerator":
        raise
else:
    register_provider("replay", "musa", factory, capabilities=("eval_edge_mask",))
