# SPDX-License-Identifier: LGPL-3.0-or-later
"""Direct parameter views and an Event-joined two-stream optimizer primitive."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ParamView:
    parameter: object
    gradient: object
    state: tuple[object, ...] = ()


@dataclass(frozen=True)
class DirectParameterLayout:
    adam: tuple[ParamView, ...]
    muon: tuple[ParamView, ...]
    clone_count: int = 0
    pack_count: int = 0


def _views(parameters, gradients, states):
    if len(parameters) != len(gradients) or (states and len(states) != len(parameters)):
        raise ValueError("Parameter, gradient and optimizer-state counts must match")
    out = []
    for index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
        if not torch.is_tensor(parameter) or not torch.is_tensor(gradient):
            raise TypeError("Parameter and gradient entries must be tensors")
        if parameter.shape != gradient.shape or parameter.device != gradient.device:
            raise ValueError("Parameter and gradient metadata must match")
        state = tuple(states[index]) if states else ()
        if any(not torch.is_tensor(value) or value.device != parameter.device for value in state):
            raise ValueError("Optimizer state must be device tensors")
        out.append(ParamView(parameter, gradient, state))
    return tuple(out)


def _storage_ids(views):
    return {
        tensor.untyped_storage()._cdata
        for view in views
        for tensor in (view.parameter, view.gradient, *view.state)
    }


def direct_parameter_layout(
    adam_parameters,
    adam_gradients,
    muon_parameters,
    muon_gradients,
    *,
    adam_state=(),
    muon_state=(),
):
    """Keep original tensor and gradient storage; reject cross-branch aliasing."""
    adam = _views(adam_parameters, adam_gradients, adam_state)
    muon = _views(muon_parameters, muon_gradients, muon_state)
    if not adam or not muon:
        raise ValueError("Both independent optimizer branches must be non-empty")
    if _storage_ids(adam) & _storage_ids(muon):
        raise ValueError("Adam and Muon branches must not share tensor storage")
    return DirectParameterLayout(adam, muon)


@dataclass
class StepTicket:
    started: object
    adam_done: object
    muon_done: object
    joined: object

    def synchronize(self):
        self.joined.synchronize()

    def elapsed_ms(self):
        self.synchronize()
        return self.started.elapsed_time(self.joined)


class DualStreamScheduler:
    """Run independent Adam and Muon callbacks concurrently without packing.

    The caller owns algorithm semantics and must pass disjoint parameter,
    gradient and state storage. A launched branch failure is surfaced; do not
    retry an update through another route.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.main = torch.musa.current_stream(self.device)
        self.side = torch.musa.Stream(device=self.device)

    def step(self, layout, adam_step, muon_step):
        current = torch.musa.current_stream(self.device)
        if current.musa_stream != self.main.musa_stream:
            raise RuntimeError("Enter the scheduler's main stream before dispatch")
        started = torch.musa.Event(enable_timing=True)
        started.record(self.main)
        ready = torch.musa.Event()
        ready.record(self.main)
        self.side.wait_event(ready)
        with torch.musa.stream(self.side):
            adam_step(layout.adam)
        adam_done = torch.musa.Event()
        adam_done.record(self.side)
        with torch.musa.stream(self.main):
            muon_step(layout.muon)
        muon_done = torch.musa.Event()
        muon_done.record(self.main)
        self.main.wait_event(adam_done)
        joined = torch.musa.Event(enable_timing=True)
        joined.record(self.main)
        return StepTicket(started, adam_done, muon_done, joined)
