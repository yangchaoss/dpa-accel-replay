# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded graph replay for pure, immutable, evaluation-only graph lowers."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from time import perf_counter
from math import prod
import weakref

import torch

from deepmd_musa_ext.runtime.workspace import get_workspace


@dataclass
class Slot:
    fn: object
    graph: object
    inputs: tuple
    outputs: dict
    ticket: object


def _copy(dst, src):
    if len(dst) != len(src):
        raise ValueError("Captured input count changed")
    for i, (x, y) in enumerate(zip(dst, src)):
        if y is None:
            continue
        if i == 3:
            x.zero_()
            x[:, : y.shape[1]].copy_(y)
        elif i in (4, 5):
            x.fill_(1 if i == 4 else 0)
            x[: len(y)].copy_(y)
        else:
            x.copy_(y)


def _shape(i, x, cap):
    if i == 3:
        return (2, cap)
    if i in (4, 5):
        return (cap, *x.shape[1:])
    return tuple(x.shape)


def _release_tickets(device, pool, tickets):
    """Do not retain a lower, the model or any graph in the finalizer."""
    if tickets:
        torch.musa.synchronize(device)
        for ticket in tuple(tickets):
            pool.release(ticket)
            tickets.remove(ticket)


class ShapeBucketGraphEngine:
    """One owner, one device, one execution stream per captured graph."""

    @staticmethod
    def supports_energy():
        from .compat import ready

        return ready()

    def __init__(
        self,
        device,
        options,
        *,
        buckets=(256, 1024, 4096, 16384, 65536),
        slots=4,
        graph_bytes=32 << 20,
    ):
        self.device = torch.device(device)
        self.pool = get_workspace(
            device,
            budget_bytes=options.get("cache_budget_bytes"),
            reserve_bytes=options.get("reserve_bytes", 1 << 30),
        )
        if slots < 1 or graph_bytes < 1 or not buckets or min(buckets) < 1:
            raise ValueError("Invalid bucket capacity")
        self.buckets = tuple(sorted(set(buckets)))
        self.limit = slots
        self.estimate = graph_bytes
        self.cache = OrderedDict()
        self.count = Counter()
        self.capture_seconds = 0.0
        self.last_capture_error = None
        self._tickets = set()
        self._finalizer = weakref.finalize(
            self, _release_tickets, self.device, self.pool, self._tickets
        )
        self._finalizer.atexit = False

    def _evict(self):
        _, slot = self.cache.popitem(last=False)
        torch.musa.synchronize(self.device)
        ticket = slot.ticket
        del slot
        self.pool.release(ticket)
        self._tickets.remove(ticket)
        self.count["evicted"] += 1

    def clear(self):
        while self.cache:
            self._evict()

    def run(self, fn, *args):
        """Return None before user inputs are touched when capture cannot be used.

        Capture candidates must be pure lowers: warmup/capture can execute them
        on private static buffers. Replay failures are never caught or retried.
        """
        if (
            torch.is_grad_enabled()
            or len(args) != 14
            or any(x is not None for x in args[6:])
        ):
            self.count["unsupported"] += 1
            return None
        a, n, local, idx, vec, mask = args[:6]
        if (
            any(not torch.is_tensor(x) or x.device != self.device for x in args[:6])
            or not a.numel()
            or idx.ndim != 2
            or idx.shape[0] != 2
            or vec.shape != (idx.shape[1], 3)
            or mask.shape != (idx.shape[1],)
            or mask.dtype != torch.bool
            or not idx.shape[1]
        ):
            self.count["unsupported"] += 1
            return None
        cap = next((v for v in self.buckets if v >= idx.shape[1]), None)
        if cap is None:
            self.count["overflow"] += 1
            return None
        stream = torch.musa.current_stream(self.device)
        spec = tuple((_shape(i, x, cap), x.dtype) for i, x in enumerate(args[:6]))
        key = id(fn), int(stream.musa_stream), spec
        slot = self.cache.get(key)
        if slot is None:
            if sum(prod(shape) * dt.itemsize for shape, dt in spec) > self.estimate:
                self.count["input_capacity"] += 1
                return None
            ticket = object()
            while len(self.cache) >= self.limit:
                self._evict()
            while not self.pool.reserve(ticket, self.estimate):
                if not self.cache:
                    self.count["pressure"] += 1
                    return None
                self._evict()
            self._tickets.add(ticket)
            start = perf_counter()
            static = graph = outputs = side = None
            try:
                torch.musa.synchronize(self.device)
                before = torch.musa.memory_allocated(self.device)
                static = (
                    tuple(
                        torch.empty(shape, dtype=dt, device=self.device)
                        for shape, dt in spec
                    )
                    + (None,) * 8
                )
                _copy(static, args)
                side = torch.musa.Stream(device=self.device)
                side.wait_stream(stream)
                with torch.musa.stream(side):
                    for _ in range(3):
                        fn(*static)
                side.synchronize()
                graph = torch.musa.MUSAGraph()
                with torch.musa.graph(graph, stream=side):
                    outputs = fn(*static)
                side.synchronize()
                if not isinstance(outputs, dict) or not all(
                    torch.is_tensor(x) for x in outputs.values()
                ):
                    raise TypeError("Expected a tensor dictionary")
                if torch.musa.memory_allocated(self.device) - before > self.estimate:
                    del outputs, graph, static
                    self.count["oversize"] += 1
                    raise RuntimeError("Captured graph exceeds its reservation")
                slot = Slot(fn, graph, static, outputs, ticket)
                self.cache[key] = slot
                self.capture_seconds += perf_counter() - start
                self.count["captures"] += 1
            except BaseException as exc:
                self.last_capture_error = f"{type(exc).__name__}: {exc}"
                self.cache.pop(key, None)
                # Capture only used private static inputs. Synchronize before
                # dropping them so a later native fallback cannot observe work
                # from a failed graph build.
                torch.musa.synchronize(self.device)
                static = graph = outputs = side = None
                self.pool.release(ticket)
                self._tickets.discard(ticket)
                self.count["capture_failures"] += 1
                if isinstance(exc, Exception):
                    return None
                raise
        else:
            self.cache.move_to_end(key)
            _copy(slot.inputs, args)
        # Errors from a submitted replay are fatal. Never run a second lower.
        slot.graph.replay()
        self.count["replays"] += 1
        return {name: t.clone() for name, t in slot.outputs.items()}
