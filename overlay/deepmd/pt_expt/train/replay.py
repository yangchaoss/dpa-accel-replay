# SPDX-License-Identifier: LGPL-3.0-or-later
"""Opt in to bounded evaluation replay only for a pure DPA4C graph lower."""

from __future__ import annotations

import os

from deepmd.pt_expt.accelerator import fallback, resolve_provider


def prepare_replay(model, task, options, enabled, device):
    """Do not let a replay request silently suppress the training tape."""
    mode = options.get("graph_replay", "off")
    if mode == "off":
        return
    rank = int(os.getenv("LOCAL_RANK", "0"))
    reason = None
    if mode == "required":
        reason = "training_autograd_not_supported"
    elif not enabled:
        reason = "compiled_eval_disabled"
    elif options.get("compiler_provider") or options.get("kernel_provider"):
        reason = "external_workspace_lifetime"
    elif (
        type(getattr(getattr(model, "atomic_model", None), "descriptor", None)).__name__
        != "DescrptDPA4C"
    ):
        reason = "unsupported_descriptor"
    else:
        try:
            factory = resolve_provider("replay", device.type)
            if not factory.supports_energy():
                reason = "unverified_fp64_capture"
        except ImportError:
            reason = "missing_provider"
    if reason:
        fallback("graph_replay", mode, reason, task=task, rank=rank)
        return False
    model._accelerator_replay_features = ("graph_replay",)
    model._eval_replay_factory = factory
    fallback(
        "graph_replay", mode, "training_autograd_not_supported", task=task, rank=rank
    )
    return True


def wrap_eval(owner, model, lower, device):
    """Bind the graph pool to this compiled model, never to the checkpoint."""
    if getattr(owner, "_eval_engine", None) is None:
        owner._eval_engine = model._eval_replay_factory(
            device, model._acceleration_options
        )

    def run(*args):
        result = owner._eval_engine.run(lower, *args)
        if result is not None:
            return result
        fallback(
            "graph_replay",
            "auto",
            "ineligible_or_capacity",
            task=owner._task_key,
            rank=int(os.getenv("LOCAL_RANK", "0")),
        )
        return lower(*args)

    return run
