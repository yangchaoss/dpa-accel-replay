# SPDX-License-Identifier: LGPL-3.0-or-later
"""Opt in to the image adapter for both arms, after testing default refusal."""

import runpy
from types import SimpleNamespace
from deepmd_musa_replay.compat import enable_image_fp64
from deepmd.pt_expt.train.replay import prepare_replay
from deepmd.pt_expt.utils.env import DEVICE

stub = SimpleNamespace(
    atomic_model=SimpleNamespace(descriptor=type("DescrptDPA4C", (), {})())
)
assert prepare_replay(stub, "guard", {"graph_replay": "auto"}, True, DEVICE) is False
assert not hasattr(stub, "_eval_replay_factory")
enable_image_fp64()
runpy.run_path("energy.py", run_name="__main__")
