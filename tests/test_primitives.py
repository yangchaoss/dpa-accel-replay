from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import deepmd_musa_replay.engine as engine_module
import deepmd_musa_replay.hybridmuon as hybridmuon
from deepmd_musa_replay.engine import ShapeBucketGraphEngine
from deepmd_musa_replay.hybridmuon import DualStreamScheduler, direct_parameter_layout


class Pool:
    def __init__(self):
        self.keys = set()

    def reserve(self, key, size):
        self.keys.add(key)
        return True

    def release(self, key):
        self.keys.remove(key)


class FakeStream:
    def __init__(self, stream_id):
        self.device = torch.device("cpu")
        self.musa_stream = stream_id

    def wait_stream(self, stream):
        pass

    def wait_event(self, event):
        pass

    def synchronize(self):
        pass


class FakeGraph:
    def replay(self):
        if getattr(self, "fail", False):
            raise RuntimeError("replay failed")


class FakeMusa:
    def __init__(self):
        self.main = FakeStream(1)
        self.side = FakeStream(2)

    def current_stream(self, device):
        return self.main

    def synchronize(self, device=None):
        pass

    def memory_allocated(self, device):
        return 0

    def Stream(self, device=None):
        return self.side

    def stream(self, stream):
        return nullcontext()

    def graph(self, graph, stream=None):
        return nullcontext()

    def MUSAGraph(self):
        return FakeGraph()


def args_for(edges=3, nodes=4):
    a = torch.arange(nodes, dtype=torch.long)
    n = torch.tensor([nodes], dtype=torch.long)
    i = torch.arange(edges, dtype=torch.long)
    edge = torch.stack((i % nodes, (i + 1) % nodes))
    vec = torch.ones((edges, 3), dtype=torch.float32)
    mask = torch.ones(edges, dtype=torch.bool)
    return (a, n, n, edge, vec, mask, *([None] * 8))


def test_graph_buckets_only_edge_axis_and_preserves_n_node():
    musa = FakeMusa()
    pool = Pool()
    with patch.object(engine_module.torch, "musa", musa, create=True), patch.object(
        engine_module, "get_workspace", return_value=pool
    ):
        graph = ShapeBucketGraphEngine("cpu", {}, buckets=(8,), slots=1, graph_bytes=1 << 20)
        def lower(*values):
            return {"out": values[4].sum() + values[1].sum()}
        with torch.no_grad():
            assert graph.run(lower, *args_for(3)) is not None
            assert graph.run(lower, *args_for(7)) is not None
            assert graph.count["captures"] == 1
            assert graph.count["replays"] == 2
            graph.run(lower, *args_for(7, nodes=5))
            assert graph.count["captures"] == 2
            assert graph.count["evicted"] == 1
            graph.clear()
        assert not pool.keys


def test_capture_exception_returns_native_fallback_before_replay():
    musa = FakeMusa()
    pool = Pool()
    calls = []
    with patch.object(engine_module.torch, "musa", musa, create=True), patch.object(
        engine_module, "get_workspace", return_value=pool
    ):
        graph = ShapeBucketGraphEngine("cpu", {}, buckets=(8,), slots=1, graph_bytes=1 << 20)
        def lower(*values):
            calls.append("lower")
            if len(calls) == 1:
                raise RuntimeError("capture build failed")
            return {"out": values[4].sum()}
        with torch.no_grad():
            assert graph.run(lower, *args_for()) is None
            assert lower(*args_for())["out"] == 9
        assert calls == ["lower", "lower"]
        assert graph.count["capture_failures"] == 1
        assert not pool.keys and not graph.cache


def test_replay_exception_is_not_retried():
    musa = FakeMusa()
    with patch.object(engine_module.torch, "musa", musa, create=True), patch.object(
        engine_module, "get_workspace", return_value=Pool()
    ):
        graph = ShapeBucketGraphEngine("cpu", {}, buckets=(8,), slots=1, graph_bytes=1 << 20)
        def lower(*values):
            return {"out": values[4].sum()}
        with torch.no_grad():
            graph.run(lower, *args_for())
            next(iter(graph.cache.values())).graph.fail = True
            with pytest.raises(RuntimeError, match="replay failed"):
                graph.run(lower, *args_for())
            graph.clear()
        assert graph.count["replays"] == 1


def test_direct_parameter_layout_preserves_storage_and_rejects_aliases():
    adam_p, adam_g = torch.nn.Parameter(torch.ones(4)), torch.ones(4)
    muon_p, muon_g = torch.nn.Parameter(torch.ones(2, 2)), torch.ones(2, 2)
    layout = direct_parameter_layout([adam_p], [adam_g], [muon_p], [muon_g])
    assert layout.adam[0].parameter is adam_p and layout.adam[0].gradient is adam_g
    assert layout.clone_count == layout.pack_count == 0
    with pytest.raises(ValueError, match="share tensor storage"):
        direct_parameter_layout([adam_p], [adam_g], [adam_p.view(2, 2)], [muon_g])


def test_dual_stream_event_order_and_direct_views():
    log = []
    class Event:
        def __init__(self, enable_timing=False):
            self.enable_timing = enable_timing
        def record(self, stream):
            log.append(("record", stream.musa_stream))
        def synchronize(self):
            log.append(("sync",))
        def elapsed_time(self, other):
            return 1.0
    class Stream(FakeStream):
        def wait_event(self, event):
            log.append(("wait", self.musa_stream))
    class Musa(FakeMusa):
        def __init__(self):
            self.main, self.side = Stream(1), Stream(2)
        def Event(self, enable_timing=False):
            return Event(enable_timing)
    musa = Musa()
    adam_p, adam_g = torch.nn.Parameter(torch.ones(4)), torch.ones(4)
    muon_p, muon_g = torch.nn.Parameter(torch.ones(2, 2)), torch.ones(2, 2)
    layout = direct_parameter_layout([adam_p], [adam_g], [muon_p], [muon_g])
    with patch.object(hybridmuon.torch, "musa", musa, create=True):
        scheduler = DualStreamScheduler("cpu")
        ticket = scheduler.step(
            layout,
            lambda refs: (log.append(("adam",)), assert_ref(refs[0].parameter, adam_p)),
            lambda refs: (log.append(("muon",)), assert_ref(refs[0].parameter, muon_p)),
        )
    assert ticket.elapsed_ms() == 1.0
    assert ("adam",) in log and ("muon",) in log
    assert log.index(("adam",)) < log.index(("muon",))
    assert log.count(("wait", 1)) == 1


def assert_ref(got, expected):
    assert got is expected
