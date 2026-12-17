# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the public checkpoint boundary without any vendor modules."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from deepmd.pt_expt.infer.checkpoint_context import checkpoint_context

import torch


class DescrptDPA4C(torch.nn.Module):
    compress = False
    use_amp_infer = False
    spin = None
    charge_spin_embedding = None


class Observer:
    def __init__(self):
        self.calls = 0
        self.closed = 0
        self.reject = False
        self.fail = False

    def run(self, lower, *inputs):
        assert len(inputs) == 10
        self.calls += 1
        if self.fail:
            raise ArithmeticError("launch")
        if self.reject:
            return None
        return lower(*inputs)

    def clear(self):
        self.closed += 1


@pytest.fixture()
def setup():
    m = torch.nn.Linear(1, 1, bias=False)
    m.atomic_model = torch.nn.Module()
    m.atomic_model.descriptor = DescrptDPA4C()
    m.eval().requires_grad_(False)
    calls = []

    def raw(*args):
        assert len(args) == 13
        calls.append(True)
        v = args[4].detach().requires_grad_()
        energy = (v.square() * m.weight).sum()
        (force,) = torch.autograd.grad(energy, v)
        return {"energy": energy, "force": force, "absent": None}

    ev = SimpleNamespace(
        _dpmodel=m,
        _checkpoint_graph=raw,
        exported_module=raw,
        _is_pt2=False,
        metadata={},
    )
    x = [torch.tensor([1]) for _ in range(10)] + [None] * 3
    x[4] = torch.tensor([[0.25, 0.75, 0.5]])
    return SimpleNamespace(deep_eval=ev), ev, x, Observer(), calls


def test_default_served_refused_reloaded(setup):
    dp, ev, x, p, calls = setup
    baseline = ev.exported_module(*x)
    with checkpoint_context(dp, p) as stats:
        with torch.no_grad():
            y = ev._graph_context(*x)
        assert set(y) == {"energy", "force"}
        for k, t in y.items():
            torch.testing.assert_close(t, baseline[k], rtol=0, atol=0)
            assert not t.requires_grad
        p.reject = True
        assert ev._graph_context(*x)["energy"] == baseline["energy"]
        p.reject = False
        ev._dpmodel.load_state_dict(ev._dpmodel.state_dict())
        assert ev._graph_context(*x)["energy"] == baseline["energy"]
    assert stats == {"served": 1, "refused": 1, "bypass": 1}
    assert not hasattr(ev, "_graph_context") and len(calls) == 4 and p.closed == 1


@pytest.mark.parametrize(
    "kind", ["pt2", "topology", "compression", "train", "grad", "changed_runner"]
)
def test_refuse_ineligible(setup, kind):
    dp, ev, _x, p, calls = setup
    if kind == "pt2":
        ev._is_pt2 = True
    if kind == "topology":
        ev.metadata = {"topologies": ["bond"]}
    if kind == "compression":
        ev._dpmodel.atomic_model.descriptor.compress = True
    if kind == "train":
        ev._dpmodel.train()
    if kind == "grad":
        ev._dpmodel.requires_grad_(True)
    if kind == "changed_runner":
        ev.exported_module = lambda *a: None
    with pytest.raises(ValueError), checkpoint_context(dp, p):
        pytest.fail("admitted invalid inputs")
    assert not hasattr(ev, "_graph_context") and not calls and not p.calls


def test_no_retry_and_owner(setup):
    dp, ev, x, p, calls = setup
    with pytest.raises(ArithmeticError, match="launch"), checkpoint_context(dp, p):
        with pytest.raises(ValueError), checkpoint_context(dp, p):
            pytest.fail("nested provider")
        with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="thread"):
            pool.submit(ev._graph_context, *x).result()
        p.fail = True
        ev._graph_context(*x)
    assert p.calls == p.closed == 1 and not calls and not hasattr(ev, "_graph_context")


@pytest.mark.parametrize("which", [1, 4, 10, 11, 12])
def test_bypass_unsupported_input(setup, which):
    dp, ev, x, p, calls = setup
    if which == 1:
        x[1] = torch.tensor([1, 1])
    elif which == 4:
        x[4].requires_grad_(True)
    else:
        x[which] = torch.tensor([0])
    with checkpoint_context(dp, p) as stats:
        ev._graph_context(*x)
    assert stats == {"bypass": 1} and p.calls == 0 and len(calls) == 1
