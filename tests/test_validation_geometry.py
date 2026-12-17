# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run the real validation and dense neighbor builder without optional backends."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.train.validation import FullValidator
from deepmd.pt_expt.train.validation_frames import validation_frames
from deepmd.pt_expt.utils.env import DEVICE

import torch


class GeometryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = (
            get_model(
                {
                    "type_map": ["A", "B"],
                    "descriptor": {
                        "type": "dpa4c",
                        "rcut": 3.0,
                        "channels": 8,
                        "lmax": 2,
                        "n_radial": 4,
                        "precision": "float64",
                        "seed": 17,
                    },
                    "fitting_net": {
                        "type": "ener",
                        "neuron": [16, 16],
                        "precision": "float64",
                        "seed": 19,
                    },
                }
            )
            .to(DEVICE)
            .eval()
        )
        self.model.neighbor_graph_method = "dense"
        self.v = FullValidator(
            validating_params={
                "full_validation": True,
                "full_val_start": 0,
                "validation_freq": 1,
                "save_best": False,
            },
            validation_data=None,
            model=self.model,
            state_store={},
            num_steps=2,
            rank=0,
            restart_training=False,
            checkpoint_dir=Path(tmp.name),
            full_val_file=Path(tmp.name) / "metrics.log",
        )
        self.coord = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.3, 1.7, 0.0]])
        self.types = np.array([[0, 1, 0]], dtype=np.int64)
        self.box = (np.eye(3) * 8).reshape(1, 9)

    def predict(self):
        return self.v._predict_outputs(
            coord=self.coord,
            atom_types=self.types,
            box=self.box,
            fparam=None,
            aparam=None,
            spin=None,
            include_virial=True,
            natoms=3,
            nframes=1,
        )

    def same(self, p, q):
        self.assertEqual(set(p), {"energy", "force", "virial"})
        self.assertEqual(set(p), set(q))
        for key in p:
            np.testing.assert_allclose(p[key], q[key], atol=1e-10, rtol=1e-10)

    def test_reuse_after_weight_update(self):
        expected = self.predict()
        with validation_frames(self.v) as plan:
            self.same(expected, self.predict())
            self.same(expected, self.predict())
            with torch.no_grad():
                for p in self.model.parameters():
                    if p.requires_grad:
                        p.add_(0.001)
            changed = self.predict()
            self.assertEqual(plan.count["builds"], 1)
            self.assertEqual(plan.count["hits"], 2)
            self.assertTrue(
                all(
                    not t.requires_grad
                    for entry, _ in plan.cache.values()
                    for t in entry[0]
                )
            )
            self.assertFalse(np.array_equal(expected["energy"], changed["energy"]))
        self.same(changed, self.predict())
        self.assertFalse(hasattr(self.v, "_validation_frames"))
        self.assertEqual(plan.used, 0)

    def test_geometry_key_and_fallback(self):
        with validation_frames(self.v) as plan:
            self.predict()
            self.coord[0, 1] += 0.02
            self.predict()
            self.types[0, 2] = 1
            self.predict()
            self.box[0, 0] += 0.5
            changed = self.predict()
            self.assertEqual(plan.count["builds"], 4)
            with self.model.register_forward_pre_hook(lambda *args: None):
                self.same(self.predict(), changed)
            self.assertEqual(plan.count["bypass"], 1)
            with torch.no_grad():
                p = next(self.model.parameters())
                p.set_(p.clone())
            self.same(self.predict(), changed)
            self.assertEqual(plan.count["reset"], 1)
        self.same(changed, self.predict())

    def test_budget_lifetime(self):
        ref = self.predict()
        for limit in (0, 1):
            with validation_frames(self.v, budget=limit) as plan:
                self.same(self.predict(), ref)
                self.same(self.predict(), ref)
                self.assertEqual(plan.count["builds"], 2)
                self.assertEqual(plan.used, 0)
                with self.assertRaises(ValueError), validation_frames(self.v):
                    self.fail()
        with validation_frames(self.v) as probe:
            self.predict()
            size = probe.used
        self.assertGreater(size, 0)
        with validation_frames(self.v, budget=size) as limited:
            self.predict()
            self.coord[0, 0] += 0.01
            self.predict()
            self.assertEqual(limited.count["evicted"], 1)
            self.assertLessEqual(limited.used, size)

    def test_provider_refusal_and_error(self):
        class Provider:
            def stream(self):
                return 0

            def run(self, *args):
                self.calls += 1
                if self.calls > 1:
                    raise RuntimeError("submitted")

            def clear(self):
                self.cleaned = True

        provider = Provider()
        provider.calls = 0
        ref = self.predict()
        with (
            self.assertRaisesRegex(RuntimeError, "submitted"),
            validation_frames(self.v, provider) as plan,
        ):
            self.same(ref, self.predict())
            self.assertEqual(plan.count["refused"], 1)
            self.predict()
        self.assertEqual(provider.calls, 2)
        self.assertTrue(provider.cleaned)
        self.assertFalse(hasattr(self.v, "_validation_frames"))
