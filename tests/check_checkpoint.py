# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the actual DeepPot NumPy interface, including unsupported requests."""

import numpy as np


def evaluate(dp, row, atomic=True):
    c, t, b = row[:3]
    outputs = dp.eval(c.reshape(1, -1), b.reshape(1, 9), t.flatten(), atomic=atomic)
    expected = (
        ("energy", "force", "virial", "atom_energy", "atom_virial")
        if atomic
        else ("energy", "force", "virial")
    )
    assert len(outputs) == len(expected)
    return dict(zip(expected, outputs, strict=True))


def diff(x, y):
    assert x.keys() == y.keys()
    ref = {}
    for k, v in x.items():
        assert (
            v.shape == y[k].shape and v.dtype == y[k].dtype and np.isfinite(y[k]).all()
        )
        ref[k] = float(np.abs(v - y[k]).max())
    assert max(ref.values()) < 0.001, ref
    return ref


class Observer:
    def __init__(self):
        self.records = []
        self.refuse = False
        self.closed = False

    def run(self, fn, *args):
        self.records.append(
            [args[0].numel(), args[3].shape[1], str(args[4].dtype), str(args[6].dtype)]
        )
        return None if self.refuse else fn(*args)

    def clear(self):
        self.closed = True


def guards(dp, m, rows):
    from deepmd.pt_expt.infer.checkpoint_context import checkpoint_context

    w = Observer()
    ref = evaluate(dp, rows[0])
    with checkpoint_context(dp, w) as stats:
        served = diff(ref, evaluate(dp, rows[0]))
        w.refuse = True
        refused = diff(ref, evaluate(dp, rows[0]))
        w.refuse = False
        m.load_state_dict(m.state_dict())
        stale = diff(ref, evaluate(dp, rows[0]))
    assert stats == {"served": 1, "refused": 1, "bypass": 1} and w.closed
    return {
        "records": w.records,
        "calls": dict(stats),
        "served": served,
        "refused": refused,
        "stale": stale,
    }
