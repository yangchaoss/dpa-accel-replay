# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU contract for the generalized DPA4C ``lmax=2`` layout and gate.

The live DeePMD modules are not importable on a CPU-only host, so these tests
drive :mod:`deepmd_musa_replay.dpa4c_l4` with a lightweight stand-in whose
attribute tree and tensor shapes mirror the ``pt_expt`` descriptor and fitting
net exactly.
"""

import pytest
import torch

from deepmd_musa_replay import dpa4c_l4


class _Layer:
    def __init__(self, shape, *, bias=True, resnet=False, activation="none"):
        self.w = torch.zeros(shape)
        self.b = torch.zeros(shape[1]) if bias else None
        self.idt = None
        self.resnet = resnet
        self.activation_function = activation


class _Layers:
    def __init__(self, layers):
        self.layers = layers


class _Nets:
    def __init__(self, net):
        self._net = net
        self._module_networks = [net]

    def __getitem__(self, index):
        assert index == 0
        return self._net


class _Fitting:
    def __init__(self, layers):
        self.nets = _Nets(_Layers(layers))


class _PairNetwork:
    output_scale = 0.1

    def __init__(self, layers):
        self.layers = layers


class _PairFilm:
    def __init__(self, network):
        self.network = network


class DescrptDPA4C:
    """Stand-in matching the ``pt_expt`` descriptor attribute tree."""

    def __init__(
        self,
        layout,
        *,
        lmax=None,
        channels=None,
        radial_modes=0,
        basis_type="bessel",
        spin=None,
        compress=False,
        bridging=False,
        radial_shapes=None,
        pair_shapes=None,
    ):
        self.channels = layout.channels if channels is None else channels
        self.lmax = layout.lmax if lmax is None else lmax
        self.n_radial = layout.n_radial
        self.radial_modes = radial_modes
        self.basis_type = basis_type
        self.spin = spin
        self.compress = compress
        self.ntypes = layout.ntypes
        self.bridging_switch = object() if bridging else None
        self.bridging_clamp = None
        radial_shapes = radial_shapes or [
            (layout.n_radial, layout.radial_gate),
            (layout.radial_hidden, layout.channels),
        ]
        self.radial_embedding = _Layers([_Layer(shape) for shape in radial_shapes])
        pair_shapes = pair_shapes or [
            (layout.pair_input, layout.pair_gate),
            (layout.pair_hidden, layout.pair_out),
        ]
        self.pair_film = _PairFilm(
            _PairNetwork([_Layer(shape, bias=False) for shape in pair_shapes])
        )
        self.readout = None


class _Atomic:
    def __init__(self, descriptor, fitting_net):
        self.descriptor = descriptor
        self.fitting_net = fitting_net


class _Model:
    def __init__(self, descriptor, fitting_net):
        self.atomic_model = _Atomic(descriptor, fitting_net)


def _fitting_layers(layout):
    shapes = layout.fitting_layer_shapes
    layers = []
    for index, shape in enumerate(shapes):
        layers.append(
            _Layer(
                shape,
                resnet=index in (1, 2),
                activation="silu" if index < 3 else "none",
            )
        )
    return layers


def _model_for(base_channels, neuron, u_types=3, ntypes=5, **desc_kw):
    layout = dpa4c_l4.build_layout(base_channels, 2, 16, neuron, u_types, ntypes)
    descriptor = DescrptDPA4C(layout, **desc_kw)
    fitting = _Fitting(_fitting_layers(layout))
    return _Model(descriptor, fitting), layout


GRADES = {
    # grade -> (descriptor channels, fitting neuron)
    "nano": (8, [96, 96, 96]),
    "mini": (32, [192, 192, 192]),
    "neo": (64, [256, 256, 256]),
}


@pytest.mark.parametrize("grade", sorted(GRADES))
def test_grade_layout_matches_gate(grade):
    channels, neuron = GRADES[grade]
    model, layout = _model_for(channels, neuron)
    ok, reason = dpa4c_l4.is_dpa4c_l4_supported(model, 3)
    assert ok, reason
    assert dpa4c_l4.get_layout(model, 3) == layout


def test_nano_reproduces_reference_offsets():
    model, layout = _model_for(8, [96, 96, 96])
    assert layout.dim_out == 70
    assert layout.moment_width == 40
    assert (layout.gram1_off, layout.gram1_size) == (8, 10)
    assert (layout.gram2_off, layout.gram2_size) == (18, 10)
    assert (layout.bispec_off, layout.bispec_size) == (28, 24)
    assert (layout.quartic_off, layout.quartic_size) == (52, 8)
    assert (layout.div_off, layout.div_size) == (60, 2)
    assert (layout.tebd_off, layout.tebd_size) == (62, 8)
    assert layout.has_degree_one_probe is False


def test_mini_offsets_and_widths():
    model, layout = _model_for(32, [192, 192, 192])
    assert layout.dim_out == 144
    assert layout.moment_width == 76
    assert (layout.gram1_off, layout.gram1_size) == (32, 36)
    assert (layout.gram2_off, layout.gram2_size) == (68, 10)
    assert (layout.bispec_off, layout.bispec_size) == (78, 24)
    assert (layout.quartic_off, layout.quartic_size) == (102, 8)
    assert (layout.tebd_off, layout.tebd_size) == (112, 32)
    assert layout.has_degree_one_probe is True
    assert layout.fitting_layer_shapes == ((144, 192), (192, 192), (192, 192), (192, 1))
    # Mini/Neo share the SwiGLU role widths derived from ``channels``.
    assert (layout.radial_hidden, layout.radial_gate) == (88, 176)
    assert (layout.pair_hidden, layout.pair_gate) == (176, 352)


def test_degree_channels_profile():
    assert dpa4c_l4.degree_channels(8, 2) == (8, 4, 4)
    assert dpa4c_l4.degree_channels(32, 2) == (32, 8, 4)
    assert dpa4c_l4.degree_channels(64, 2) == (64, 8, 4)
    assert dpa4c_l4.resolve_swiglu_hidden_width(8) == 24
    assert dpa4c_l4.resolve_swiglu_hidden_width(16) == 48
    assert dpa4c_l4.resolve_swiglu_hidden_width(32) == 88
    assert dpa4c_l4.resolve_swiglu_hidden_width(64) == 176


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lmax": 3},  # Air / Plus change the angular structure
        {"radial_modes": 4},  # Air / Plus train the radial-mode head
        {"channels": 128},
        {"basis_type": "gaussian"},
        {"spin": object()},
        {"compress": True},
        {"bridging": True},
    ],
)
def test_gate_refuses_out_of_scope(kwargs):
    model, _ = _model_for(32, [192, 192, 192], **kwargs)
    ok, reason = dpa4c_l4.is_dpa4c_l4_supported(model, 3)
    assert not ok
    assert reason


@pytest.mark.parametrize("u_types", [0, 9])
def test_gate_refuses_type_count(u_types):
    model, _ = _model_for(32, [192, 192, 192])
    ok, reason = dpa4c_l4.is_dpa4c_l4_supported(model, u_types)
    assert not ok and reason


def test_gate_refuses_shape_mismatch():
    # A fitting net whose first layer does not match the derived input width.
    layout = dpa4c_l4.build_layout(32, 2, 16, [192, 192, 192], 3, 5)
    descriptor = DescrptDPA4C(layout)
    bad_layers = _fitting_layers(layout)
    bad_layers[0] = _Layer((200, 192), activation="silu")
    model = _Model(descriptor, _Fitting(bad_layers))
    ok, reason = dpa4c_l4.is_dpa4c_l4_supported(model, 3)
    assert not ok
    assert "fitting layer 0" in reason


def test_build_layout_rejects_other_grades():
    with pytest.raises(ValueError):
        dpa4c_l4.build_layout(32, 3, 16, [192, 192, 192], 3, 5)
    with pytest.raises(ValueError):
        dpa4c_l4.build_layout(16, 2, 16, [192, 192, 192], 3, 5)
