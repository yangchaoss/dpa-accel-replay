# SPDX-License-Identifier: LGPL-3.0-or-later
"""Thin ``deepmd_musa_replay.general`` binding surface for ``deepmd-musa-ext``.

The host ``dpa_adapter`` resolves this module through ``factory`` /
``create_backend`` / ``backend``; the object binds only the Route-3
``deepmd::*`` operator table plus the ``eval_graph_replay`` / ``compile2_guard``
services and delegates the actual step to the host request.
"""

from __future__ import annotations

from . import compile2_guard, eval_replay
from .dpa_ops import register_deepmd_ops


class GeneralBackend:
    api_version = 1

    def __init__(self) -> None:
        self.operators = register_deepmd_ops()
        self.compile2 = compile2_guard.Compile2Cache()
        self.replay = eval_replay.MusaEvalGraphReplayProvider()

    def supports(self, request) -> bool:
        """Bind only when the host request supplies its own step callable."""
        step = getattr(request, "step", None) or getattr(request, "train_step", None)
        return bool(self.operators) and callable(step)

    def train_step(self, request):
        step = getattr(request, "step", None) or getattr(request, "train_step", None)
        return step(request)


def create_backend() -> GeneralBackend:
    return GeneralBackend()


factory = create_backend
backend = create_backend()
