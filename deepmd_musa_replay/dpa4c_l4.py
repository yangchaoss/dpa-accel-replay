# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generalized layout and fail-closed gate for the DPA4C ``lmax=2`` Triton family.

The route-3 fused training kernels were written for one DPA4C instance (the
``Nano`` grade: ``channels=8``).  This module lifts every width the kernels
hard-code into a :class:`Dpa4cL4Layout` derived from the live descriptor and
fitting-net modules, so the same kernel set serves the whole ``lmax=2`` grade
family: ``Nano`` (``channels=8``), ``Mini`` (``channels=32``) and ``Neo``
(``channels=64``).

Only the width roles vary across that family.  The angular structure is fixed:
every supported grade has three degrees ``0,1,2`` with channel widths
``C, C1, C2``; the bispectrum probe ranks are ``K1=C2`` and ``K2=2``; and the
``112``/``222`` triples give exactly ``20``/``4`` bispectrum entries and an
``K1*K2`` quartic for any width.  Grades that change the angular structure
(``lmax != 2``) or the radial-basis mode (``radial_modes != 0``) are refused by
:func:`is_dpa4c_l4_supported` rather than silently mis-computed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# Bispectrum dimensions for the fixed ``lmax=2`` layout.  ``112`` is the
# symmetrised combination of the two equal degree-one probes (``C(4+1,2)``
# entries times the ``K2=2`` degree-two probe), ``222`` the equal degree-two
# triple (``C(2+2,2)``), and the quartic is the projected ``|Q_b v_a|^2``.
_LMAX2_112_ENTRIES = 20
_LMAX2_222_ENTRIES = 4
_LMAX2_BISPECTRUM = _LMAX2_112_ENTRIES + _LMAX2_222_ENTRIES
# Fixed probe ranks of the ``lmax=2`` family: the derived rank profile is
# ``[degree_channels[2], 2]`` and ``degree_channels[2]`` is four for every
# supported scalar width (``channels`` in ``{8, 32, 64}``).
_LMAX2_K1 = 4
_LMAX2_K2 = 2

_SUPPORTED_CHANNELS = (8, 32, 64)


def resolve_swiglu_hidden_width(width: int, multiple: int = 8) -> int:
    """Return the parameter-matched SwiGLU post-gate hidden width.

    Mirrors :func:`deepmd.dpmodel.descriptor.dpa4_nn.mlp.resolve_swiglu_hidden_width`:
    the post-gate width is ``8 * width / 3`` rounded up to ``multiple``.
    """
    if width <= 0:
        raise ValueError(f"`width` must be positive, got {width}")
    if multiple <= 0:
        raise ValueError(f"`multiple` must be positive, got {multiple}")
    numerator = 8 * int(width)
    denominator = 3 * int(multiple)
    return int(multiple) * ((numerator + denominator - 1) // denominator)


def degree_channels(channels: int, lmax: int) -> tuple[int, ...]:
    """Return the degree-wise channel profile ``(C_0, ..., C_lmax)``.

    Mirrors :func:`deepmd.dpmodel.descriptor.dpa4c_nn.geometry.derive_degree_channels`
    for the ``lmax=2`` family: degree one takes the geometric mean of the
    scalar width and the floor of four, degree two takes half of that.
    """
    exponent = int(channels).bit_length() - 1
    degree_one = max(4, 1 << ((exponent + 1) // 2))
    degree_two = max(4, degree_one >> 1)
    return tuple([int(channels), degree_one, degree_two] + [1] * (int(lmax) - 2))


@dataclass(frozen=True)
class Dpa4cL4Layout:
    """Every width the ``lmax=2`` training kernels need, derived from a model.

    The fields are grouped by the kernel stage that consumes them.  Values are
    plain ``int`` so they can be forwarded as ``tl.constexpr`` kernel arguments.
    """

    # --- identity -------------------------------------------------------------
    channels: int
    lmax: int
    n_radial: int
    degree_channels: tuple[int, ...]
    u_types: int
    ntypes: int

    # --- pair FiLM (k1) -------------------------------------------------------
    pair_input: int
    pair_hidden: int
    pair_gate: int
    pair_out: int

    # --- radial SwiGLU + edge moments (k2) -----------------------------------
    radial_hidden: int
    radial_gate: int

    # --- moment payload + readout (k2/k3/k5/k8a/k9a/k9b) ---------------------
    moment_width: int
    degree_offsets: tuple[int, ...]
    k1: int
    k2: int
    has_degree_one_probe: bool
    # Feature-slice offsets inside the readout output ``D``.  The scalar block
    # and the left-padded Grams come first, then the bispectrum, the quartic,
    # the two divisors and finally the center-type embedding.
    scalar_off: int
    gram1_off: int
    gram1_size: int
    gram2_off: int
    gram2_size: int
    bispec_off: int
    bispec_size: int
    quartic_off: int
    quartic_size: int
    div_off: int
    div_size: int
    tebd_off: int
    tebd_size: int
    dim_out: int

    # --- fitting net (k4/k8b/k8c) --------------------------------------------
    neuron: tuple[int, ...] = field(default=())

    @property
    def fitting_layer_shapes(self) -> tuple[tuple[int, int], ...]:
        """Return the fitting weight shapes ``[(in, out), ...]`` in order."""
        widths = (self.dim_out,) + tuple(self.neuron) + (1,)
        return tuple(
            (widths[i], widths[i + 1]) for i in range(len(widths) - 1)
        )


def build_layout(
    channels: int,
    lmax: int,
    n_radial: int,
    neuron,
    u_types: int,
    ntypes: int,
) -> Dpa4cL4Layout:
    """Derive a :class:`Dpa4cL4Layout` from the descriptor/fitting sizes.

    Raises
    ------
    ValueError
        If the requested grade is outside the generalized ``lmax=2`` family.
    """
    channels = int(channels)
    lmax = int(lmax)
    if lmax != 2:
        raise ValueError(f"`lmax` must be 2 for the generalized path, got {lmax}")
    if channels not in _SUPPORTED_CHANNELS:
        raise ValueError(
            f"`channels` must be one of {_SUPPORTED_CHANNELS}, got {channels}"
        )
    degree = degree_channels(channels, lmax)
    k1 = _LMAX2_K1
    k2 = _LMAX2_K2

    pair_input = 2 * channels
    pair_hidden = resolve_swiglu_hidden_width(pair_input)
    pair_gate = 2 * pair_hidden
    radial_hidden = resolve_swiglu_hidden_width(channels)
    radial_gate = 2 * radial_hidden

    # Moment payload: degree zero owns ``channels`` scalars, each higher
    # degree owns ``(2*l+1) * C_l`` coefficients in harmonic-major order.
    moment_width = sum((2 * deg + 1) * degree[deg] for deg in range(lmax + 1))

    gram1_size = degree[1] * (degree[1] + 1) // 2
    gram2_size = degree[2] * (degree[2] + 1) // 2
    quartic_size = k1 * k2

    scalar_off = 0
    gram1_off = scalar_off + channels
    gram2_off = gram1_off + gram1_size
    bispec_off = gram2_off + gram2_size
    quartic_off = bispec_off + _LMAX2_BISPECTRUM
    div_off = quartic_off + quartic_size
    tebd_off = div_off + 2
    dim_out = tebd_off + channels

    return Dpa4cL4Layout(
        channels=channels,
        lmax=lmax,
        n_radial=int(n_radial),
        degree_channels=degree,
        u_types=int(u_types),
        ntypes=int(ntypes),
        pair_input=pair_input,
        pair_hidden=pair_hidden,
        pair_gate=pair_gate,
        pair_out=2 * channels,
        radial_hidden=radial_hidden,
        radial_gate=radial_gate,
        moment_width=moment_width,
        degree_offsets=(0, channels, channels + 3 * degree[1]),
        k1=k1,
        k2=k2,
        has_degree_one_probe=degree[1] != k1,
        scalar_off=scalar_off,
        gram1_off=gram1_off,
        gram1_size=gram1_size,
        gram2_off=gram2_off,
        gram2_size=gram2_size,
        bispec_off=bispec_off,
        bispec_size=_LMAX2_BISPECTRUM,
        quartic_off=quartic_off,
        quartic_size=quartic_size,
        div_off=div_off,
        div_size=2,
        tebd_off=tebd_off,
        tebd_size=channels,
        dim_out=dim_out,
        neuron=tuple(int(width) for width in neuron),
    )


def _shape_of(module) -> Optional[tuple[int, ...]]:
    weight = getattr(module, "w", None)
    if weight is None:
        return None
    shape = getattr(weight, "shape", None)
    return None if shape is None else tuple(int(dim) for dim in shape)


def _layer_list(module, attr: str) -> Optional[list]:
    container = getattr(module, attr, None)
    if container is None:
        return None
    return list(getattr(container, "layers", container))


def get_layout(model, u_types: int) -> Dpa4cL4Layout:
    """Read the live descriptor and fitting modules and derive the layout.

    Parameters
    ----------
    model
        A DeePMD model whose ``atomic_model`` carries a ``DescrptDPA4C``
        descriptor and an energy fitting net.
    u_types
        Number of active element types in the packed dataset.

    Raises
    ------
    ValueError
        If the layout cannot be derived or the grade is unsupported.
    """
    ok, reason = is_dpa4c_l4_supported(model, u_types)
    if not ok:
        raise ValueError(f"unsupported DPA4C layout: {reason}")
    atomic = model.atomic_model
    desc = atomic.descriptor
    fnet = atomic.fitting_net
    fit_layers = _fit_layer_shapes(fnet)
    neuron = [shape[1] for shape in fit_layers[:-1]]
    ntypes = int(getattr(desc, "ntypes", 0)) or int(getattr(model, "ntypes", 0))
    return build_layout(
        channels=int(getattr(desc, "channels")),
        lmax=int(getattr(desc, "lmax")),
        n_radial=int(getattr(desc, "n_radial")),
        neuron=neuron,
        u_types=int(u_types),
        ntypes=int(ntypes),
    )


def _fit_layer_shapes(fnet) -> list[tuple[int, int]]:
    nets = getattr(fnet, "nets", None)
    net0 = nets[0]
    return [_shape_of(layer) for layer in _layer_list(net0, "layers")]


def is_dpa4c_l4_supported(model, u_types: int) -> tuple[bool, str]:
    """Fail-closed eligibility check for the generalized DPA4C ``lmax=2`` path.

    The gate accepts the whole ``Nano``/``Mini``/``Neo`` grade family and refuses,
    with an explicit reason, everything the generalized kernels do not reproduce:
    higher angular degrees (``lmax``), trainable radial modes, non-Bessel
    radial bases, non-``silu``/``resnet`` fitting nets, spin or charge
    conditioning, compressed descriptors, and out-of-range active-type counts.
    """
    if u_types <= 0 or u_types > 8:
        return False, f"u_types={u_types} outside supported [1..8]"
    atomic = getattr(model, "atomic_model", None)
    if atomic is None:
        return False, "missing atomic_model"
    desc = getattr(atomic, "descriptor", None)
    fnet = getattr(atomic, "fitting_net", None)
    if desc is None or fnet is None:
        return False, "missing descriptor or fitting_net"
    if type(desc).__name__ != "DescrptDPA4C":
        return False, f"unsupported descriptor {type(desc).__name__}"
    channels = int(getattr(desc, "channels", -1))
    lmax = int(getattr(desc, "lmax", -1))
    if lmax != 2:
        return False, (
            f"lmax={lmax}; the generalized kernels cover the lmax=2 grade family "
            "only (higher degrees change the angular/invariant structure)"
        )
    if channels not in _SUPPORTED_CHANNELS:
        return False, f"channels={channels} outside the supported set {_SUPPORTED_CHANNELS}"
    if int(getattr(desc, "radial_modes", -1)) != 0:
        return False, (
            f"radial_modes={getattr(desc, 'radial_modes', None)}; the trainable "
            "radial-mode head is not reproduced by the generalized kernels"
        )
    if str(getattr(desc, "basis_type", "")).lower() != "bessel":
        return False, f"basis_type={getattr(desc, 'basis_type', None)}"
    if getattr(desc, "spin", None) is not None or getattr(
        desc, "charge_spin_embedding", None
    ) is not None:
        return False, "spin or charge_spin_embedding enabled"
    if getattr(desc, "compress", False):
        return False, "compressed descriptor not supported for training"

    # The edge envelope, bridging and contact-radius tables must be in their
    # default (off) state for the reduced kernels.
    if getattr(desc, "bridging_switch", None) is not None or getattr(
        desc, "bridging_clamp", None
    ) is not None:
        return False, "bridging clamp enabled"

    # Fitting net: one shared 4-layer silu/resnet net whose widths match the
    # layout derived from ``neuron``.
    net0 = getattr(getattr(fnet, "nets", None), "_module_networks", None)
    if net0 is not None and len(net0) != 1:
        return False, f"expected single shared fitting_net, got {len(net0)}"
    try:
        layers = _layer_list(fnet.nets[0], "layers")
    except (AttributeError, IndexError, TypeError):
        return False, "missing fitting_net.nets[0].layers"
    if len(layers) != 4:
        return False, f"expected 4 fitting layers, got {len(layers)}"
    expect_res = (True, True, True, False)
    for index, (layer, resnet) in enumerate(zip(layers, expect_res)):
        if _shape_of(layer) is None or getattr(layer, "b", None) is None:
            return False, f"fitting layer {index} missing weight or bias"
        if getattr(layer, "idt", None) is not None:
            return False, f"fitting layer {index} has idt != None"
        if index in (1, 2) and bool(getattr(layer, "resnet", False)) != resnet:
            return False, f"fitting layer {index} expected resnet={resnet}"
        act = str(getattr(layer, "activation_function", "")).lower()
        if index < 3 and act != "silu":
            return False, f"fitting layer {index} act != silu"
        if index == 3 and act not in ("none", "linear", ""):
            return False, f"fitting layer 3 activation {act!r}"

    # Cross-check the derived fitting input width against the live first layer.
    neuron = tuple(_shape_of(layer)[1] for layer in layers[:-1])
    try:
        layout = build_layout(
            channels=channels,
            lmax=lmax,
            n_radial=int(getattr(desc, "n_radial", 16)),
            neuron=neuron,
            u_types=u_types,
            ntypes=int(getattr(desc, "ntypes", 0)),
        )
    except ValueError as error:
        return False, f"layout derivation failed: {error}"
    if _shape_of(layers[0]) != layout.fitting_layer_shapes[0]:
        return False, (
            f"fitting layer 0 shape {_shape_of(layers[0])} != "
            f"{layout.fitting_layer_shapes[0]}"
        )

    # Cross-check the radial SwiGLU and pair-FiLM shapes against the layout.
    try:
        radial = _layer_list(desc.radial_embedding, "layers")
    except AttributeError:
        return False, "missing radial_embedding.layers"
    if _shape_of(radial[0]) != (layout.n_radial, layout.radial_gate) or _shape_of(
        radial[1]
    ) != (layout.radial_hidden, layout.channels):
        return False, (
            f"radial_embedding shapes {_shape_of(radial[0])},{_shape_of(radial[1])} "
            f"!= ({layout.n_radial},{layout.radial_gate}),"
            f"({layout.radial_hidden},{layout.channels})"
        )
    try:
        film = _layer_list(desc.pair_film.network, "layers")
    except AttributeError:
        return False, "missing pair_film.network.layers"
    if _shape_of(film[0]) != (layout.pair_input, layout.pair_gate) or _shape_of(
        film[1]
    ) != (layout.pair_hidden, layout.pair_out):
        return False, (
            f"pair_film shapes {_shape_of(film[0])},{_shape_of(film[1])} "
            f"!= ({layout.pair_input},{layout.pair_gate}),"
            f"({layout.pair_hidden},{layout.pair_out})"
        )
    if abs(float(getattr(desc.pair_film.network, "output_scale", 0.1)) - 0.1) > 1e-7:
        return False, "unexpected pair_film output_scale"
    return True, "ok"
