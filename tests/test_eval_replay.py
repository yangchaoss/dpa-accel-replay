# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU contract tests for the ``deepmd.pt_expt.eval_graph_replay`` provider."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import deepmd_musa_replay.eval_replay as eval_replay_module  # noqa: F401
from deepmd_musa_replay.bootstrap import musa_factory
from deepmd_musa_replay.eval_replay import MusaEvalGraphReplayProvider


def spec(device_type, inputs):
    return SimpleNamespace(device_type=device_type, inputs=tuple(inputs))


class FakeGraph:
    def __init__(self):
        self.fail = False

    def replay(self):
        if self.fail:
            raise RuntimeError("replay failed")


class FakeMusa:
    def __init__(self):
        self.stream = SimpleNamespace()

    def current_stream(self, device):
        return self.stream

    def synchronize(self, device=None):
        pass

    def MUSAGraph(self):
        return FakeGraph()

    def graph(self, graph, stream=None):
        return nullcontext()


def provider():
    return MusaEvalGraphReplayProvider("musa")


def test_bootstrap_factory_discovers_the_provider():
    built = musa_factory("musa")
    assert isinstance(built, MusaEvalGraphReplayProvider)
    assert built.device_type == "musa"


def test_preflight_refuses_every_ineligible_call_without_device_work():
    p = provider()
    assert p.preflight(spec("cpu", (torch.ones(3),))) == "device_type:cpu"
    assert p.preflight(spec("musa", ())) == "input_count"
    assert p.preflight(spec("musa", tuple(torch.ones(1) for _ in range(33)))) == "input_count"
    assert p.preflight(spec("musa", (7, torch.ones(3)))) == "non_tensor_input"
    assert p.preflight(spec("musa", (torch.ones(3, requires_grad=True),))) == "input_requires_grad"
    assert p.preflight(spec("musa", (torch.ones(3),))) == "input_device:cpu"
    assert p.preflight(spec("musa", (None, None))) == "no_tensor_input"
    tiny = MusaEvalGraphReplayProvider("cpu", input_bytes=8)
    assert tiny.preflight(spec("cpu", (torch.ones(4),))) == "input_capacity"
    assert p.count == {"captures": 0, "capture_failures": 0, "replays": 0, "evicted": 0, "fallbacks": 0}


def test_preflight_accepts_a_cpu_signature_for_a_cpu_provider():
    p = MusaEvalGraphReplayProvider("cpu")
    assert p.preflight(spec("cpu", (torch.ones(4),))) is None


def test_capture_build_exception_falls_back_without_retaining_a_slot():
    p = provider()
    calls = []
    inputs = (torch.ones(4),)

    def lower(*values):
        calls.append("call")
        return values[0].sum()  # not a tensor dict -> capture is rejected

    with patch.object(torch, "musa", FakeMusa(), create=True):
        result = p.replay(lower, inputs, spec("musa", inputs))

    assert result == inputs[0].sum()
    assert calls == ["call", "call"]
    assert p.count["capture_failures"] == 1
    assert p.count["fallbacks"] == 1
    assert not p.cache and len(p.failed) == 1


def test_replay_failure_propagates_and_is_never_retried():
    p = provider()
    inputs = (torch.ones(4),)

    def lower(*values):
        return {"out": values[0].sum()}

    with patch.object(torch, "musa", FakeMusa(), create=True):
        first = p.replay(lower, inputs, spec("musa", inputs))
        assert torch.equal(first["out"], inputs[0].sum())
        next(iter(p.cache.values())).graph.fail = True
        with pytest.raises(RuntimeError, match="replay failed"):
            p.replay(lower, inputs, spec("musa", inputs))

    assert p.count["replays"] == 1


def test_signature_is_exact_per_shape_without_cross_shape_reuse():
    p = provider()

    def lower(*values):
        return {"out": values[0].sum()}

    with patch.object(torch, "musa", FakeMusa(), create=True):
        p.replay(lower, (torch.ones(3),), spec("musa", (torch.ones(3),)))
        p.replay(lower, (torch.ones(4),), spec("musa", (torch.ones(4),)))

    assert p.count["captures"] == 2
    assert p.count["replays"] == 2


def test_replay_rejects_a_second_device():
    p = provider()

    def lower(*values):
        return {"out": values[0].sum()}

    with patch.object(torch, "musa", FakeMusa(), create=True):
        p.replay(lower, (torch.ones(3),), spec("musa", (torch.ones(3),)))
        with pytest.raises(RuntimeError, match="bound to another device"):
            p.replay(lower, (torch.empty(2, device="meta"),), spec("musa", (torch.empty(2, device="meta"),)))
