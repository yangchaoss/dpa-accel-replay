# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded compile cache with explicit pre-call symbolic shape contracts."""

from __future__ import annotations

from collections import OrderedDict, Counter
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DynamicDim:
    argument: int
    axis: int
    symbol: str
    minimum: int = 1
    maximum: int | None = None


@dataclass(frozen=True)
class ProductEquals:
    dimensions: tuple[tuple[int, int], ...]
    value: int


@dataclass(frozen=True)
class StrideEqualsExtent:
    argument: int
    stride_axis: int
    extent_argument: int
    extent_axis: int
    scale: int = 1
    offset: int = 0


@dataclass(frozen=True)
class SymbolicContract:
    """Only vary dimensions covered by this full metadata and shape contract.

    The compiler callback must lower the same dimensions symbolically. This
    object is a caller-side preguard; it does not inspect or trust generated
    compiler source. Unknown or unsupported inputs fail closed to eager.
    """

    dimensions: tuple[DynamicDim, ...]
    products: tuple[ProductEquals, ...] = ()
    strides: tuple[StrideEqualsExtent, ...] = ()

    def __post_init__(self):
        refs = [(d.argument, d.axis) for d in self.dimensions]
        if len(set(refs)) != len(refs) or any(not d.symbol for d in self.dimensions):
            raise ValueError("Dynamic dimensions must have unique references and symbols")
        if any(d.minimum < 0 or (d.maximum is not None and d.maximum < d.minimum) for d in self.dimensions):
            raise ValueError("Invalid dynamic dimension range")
        if any(p.value < 0 or not p.dimensions for p in self.products):
            raise ValueError("Invalid shape product constraint")
        if any(s.scale == 0 for s in self.strides):
            raise ValueError("Invalid stride relation")

    @staticmethod
    def _tensor(value):
        return all(hasattr(value, name) for name in ("shape", "stride", "device", "dtype", "layout"))

    def matches(self, args):
        """Check all declared shape/stride constraints before compiled dispatch."""
        try:
            for dim in self.dimensions:
                tensor = args[dim.argument]
                if not self._tensor(tensor):
                    return False
                extent = int(tensor.shape[dim.axis])
                if extent < dim.minimum or (dim.maximum is not None and extent > dim.maximum):
                    return False
            for constraint in self.products:
                value = math.prod(int(args[i].shape[d]) for i, d in constraint.dimensions)
                if value != constraint.value:
                    return False
            for constraint in self.strides:
                lhs = int(args[constraint.argument].stride()[constraint.stride_axis])
                extent = int(args[constraint.extent_argument].shape[constraint.extent_axis])
                if lhs != constraint.scale * extent + constraint.offset:
                    return False
            return True
        except (IndexError, TypeError, ValueError, RuntimeError):
            return False


def _metadata(args, contract):
    dynamic = {(d.argument, d.axis): d.symbol for d in contract.dimensions} if contract else {}
    dynamic_strides = {
        (s.argument, s.stride_axis): (s.extent_argument, s.extent_axis, s.scale, s.offset)
        for s in contract.strides
    } if contract else {}
    tensors = [x for x in args if SymbolicContract._tensor(x)]
    aliases = {}
    alias_ids = []
    for tensor in tensors:
        try:
            storage_id = tensor.untyped_storage()._cdata
        except (AttributeError, RuntimeError):
            return None
        alias_ids.append(aliases.setdefault(storage_id, len(aliases)))
    metadata = []
    tensor_index = 0
    for i, value in enumerate(args):
        if SymbolicContract._tensor(value):
            shape = tuple(("sym", dynamic[(i, axis)]) if (i, axis) in dynamic else int(n)
                          for axis, n in enumerate(value.shape))
            stride = tuple(("stride_expr", *dynamic_strides[(i, axis)])
                           if (i, axis) in dynamic_strides else int(n)
                           for axis, n in enumerate(value.stride()))
            metadata.append(("tensor", type(value), str(value.device), str(value.dtype),
                             str(value.layout), shape, stride, int(value.storage_offset()),
                             bool(value.requires_grad), bool(value.is_conj()), bool(value.is_neg()),
                             bool(value.is_contiguous()),
                             alias_ids[tensor_index]))
            tensor_index += 1
        elif value is None or type(value) in (bool, int, str):
            metadata.append((type(value), value))
        elif type(value) is float and math.isfinite(value):
            metadata.append((float, value.hex()))
        else:
            return None
    return tuple(metadata)


class Compile2Cache:
    """LRU dispatcher; misses compile once, hits run once, failures propagate."""

    def __init__(self, max_entries=8):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.counts = Counter()

    def call(self, fn, *args, domain="train", contract=None, compile_fn=None):
        if contract is not None and not contract.matches(args):
            self.counts["preguard_fallbacks"] += 1
            return fn(*args)
        metadata = _metadata(args, contract)
        if metadata is None:
            self.counts["unsupported_fallbacks"] += 1
            return fn(*args)
        key = (id(fn), domain, contract, metadata)
        compiled = self.entries.get(key)
        if compiled is not None:
            self.entries.move_to_end(key)
            self.counts["hits"] += 1
            # Never catch and retry a started compiled call: it may have written state.
            return compiled(*args)

        self.counts["misses"] += 1
        compiled = fn if compile_fn is None else compile_fn(fn, args, contract)
        result = compiled(*args)
        if len(self.entries) >= self.max_entries:
            self.entries.popitem(last=False)
            self.counts["evictions"] += 1
        self.entries[key] = compiled
        return result

    def stats(self):
        return {**self.counts, "entries": len(self.entries)}
