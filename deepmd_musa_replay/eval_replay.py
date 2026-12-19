# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded MUSAGraph replay provider for ``deepmd.pt_expt.eval_graph_replay``.

One pure evaluation lower is captured per exact input signature (shape, dtype,
stream) and replayed from private static input buffers.  ``preflight`` refuses
ineligible calls before any device work; a capture that fails on the device
falls back to a direct lower call so a replay request can never corrupt state.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

_MAX_INPUTS = 32
_MAX_INPUT_BYTES = 512 << 20


def _zip_strict(*iterables):
    """``zip`` that enforces equal lengths, usable below Python 3.10."""
    lengths = {len(iterable) for iterable in iterables}
    if len(lengths) > 1:
        raise ValueError("zip() arguments have different lengths")
    return zip(*iterables)


@dataclass
class _Slot:
    graph: object
    static: tuple
    outputs: dict


class MusaEvalGraphReplayProvider:
    """Replay pure evaluation lowers from preallocated per-signature buffers."""

    def __init__(
        self,
        device_type: str = "musa",
        *,
        slots: int = 8,
        input_bytes: int = _MAX_INPUT_BYTES,
    ) -> None:
        self.device_type = str(device_type)
        self.limit = int(slots)
        self.max_input_bytes = int(input_bytes)
        if self.limit < 1 or self.max_input_bytes < 1:
            raise ValueError("Invalid evaluation replay capacity")
        self.device = None
        self.cache: OrderedDict = OrderedDict()
        self.failed: set = set()
        self.count = {
            "captures": 0,
            "capture_failures": 0,
            "replays": 0,
            "evicted": 0,
            "fallbacks": 0,
        }

    def _bind_device(self, device):
        if self.device is None:
            self.device = device
        elif device != self.device:
            raise RuntimeError("evaluation replay provider is bound to another device")
        return self.device

    def _evict(self):
        import torch

        _, slot = self.cache.popitem(last=False)
        torch.musa.synchronize(self.device)
        del slot
        self.count["evicted"] += 1

    def clear(self) -> None:
        while self.cache:
            self._evict()

    def preflight(self, spec) -> str | None:
        """Refuse ineligible calls without touching device state."""
        import torch

        if spec.device_type != self.device_type:
            return f"device_type:{spec.device_type}"
        inputs = tuple(spec.inputs)
        if not inputs or len(inputs) > _MAX_INPUTS:
            return "input_count"
        total = 0
        seen = False
        for value in inputs:
            if value is None:
                continue
            if not torch.is_tensor(value):
                return "non_tensor_input"
            if value.requires_grad:
                return "input_requires_grad"
            if value.device.type != self.device_type:
                return f"input_device:{value.device.type}"
            total += value.numel() * value.element_size()
            seen = True
        if not seen:
            return "no_tensor_input"
        if total > self.max_input_bytes:
            return "input_capacity"
        return None

    def replay(self, lower, inputs, spec):
        """Replay one call; capture on first sight of a signature."""
        import torch

        inputs = tuple(spec.inputs)
        device = None
        for value in inputs:
            if value is not None:
                device = value.device
                break
        device = self._bind_device(device)
        stream = torch.musa.current_stream(device)
        stream_key = id(stream)
        signature = tuple(
            None if value is None else (tuple(int(s) for s in value.shape), value.dtype)
            for value in inputs
        )
        key = (id(lower), stream_key, signature)
        if key in self.failed:
            self.count["fallbacks"] += 1
            return lower(*inputs)
        slot = self.cache.get(key)
        if slot is None:
            while len(self.cache) >= self.limit:
                self._evict()
            try:
                slot = self._capture(lower, inputs, device, key)
            except BaseException:  # noqa: BLE001 - a capture that failed is fatal
                torch.musa.synchronize(device)
                self.cache.pop(key, None)
                self.failed.add(key)
                self.count["capture_failures"] += 1
                self.count["fallbacks"] += 1
                return lower(*inputs)
        else:
            self.cache.move_to_end(key)
            for static, value in _zip_strict(slot.static, inputs):
                if value is not None:
                    static.copy_(value)
        slot.graph.replay()
        self.count["replays"] += 1
        return {name: tensor.clone() for name, tensor in slot.outputs.items()}

    def _capture(self, lower, inputs, device, key):
        import torch

        static = tuple(
            None if value is None else torch.empty_like(value, device=device)
            for value in inputs
        )
        for dest, value in _zip_strict(static, inputs):
            if value is not None:
                dest.copy_(value)
        torch.musa.synchronize(device)
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            outputs = lower(*static)
        torch.musa.synchronize(device)
        if not isinstance(outputs, dict) or not all(
            torch.is_tensor(value) for value in outputs.values()
        ):
            raise TypeError("Expected a tensor dictionary")
        slot = _Slot(graph, static, dict(outputs))
        self.cache[key] = slot
        self.count["captures"] += 1
        return slot
