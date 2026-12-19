# SPDX-License-Identifier: LGPL-3.0-or-later
"""Entry point for the ``deepmd.pt_expt.eval_graph_replay`` group.

Importing this module never imports torch or the MUSA runtime; the provider is
constructed only when the host loads the entry point.
"""


def musa_factory(device_type: str = "musa"):
    from .eval_replay import MusaEvalGraphReplayProvider

    return MusaEvalGraphReplayProvider(device_type)
