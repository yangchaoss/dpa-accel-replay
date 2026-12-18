# SPDX-License-Identifier: LGPL-3.0-or-later
"""ctypes entry point for the standalone MTRTC HybridMuon NS5 kernel."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Sequence

import torch


_MATRIX_SHAPES = ((70, 96),) * 6 + ((96, 96),) * 4
_VOID_P = ctypes.POINTER(ctypes.c_void_p)
_VOID_ARRAY = ctypes.c_void_p * 10


class NativeHybridMuonNS5:
    """Launch the compiled FP32 NS5 update on the current MUSA stream.

    One instance owns the process-global module state in the C++ bridge.
    ``apply_`` mutates the ten parameter tensors in place and returns ``None``.
    """

    def __init__(self, build_dir: str | Path) -> None:
        build_dir = Path(build_dir)
        self._module_path = build_dir / "hybridmuon_ns5.mubin"
        bridge_path = build_dir / "libmusa_driver_bridge.so"
        if not self._module_path.is_file() or not bridge_path.is_file():
            raise FileNotFoundError("build_dir must contain the MUBIN and driver bridge")
        self._bridge = ctypes.CDLL(str(bridge_path))
        self._bridge.r3_musa_load_hybrid_module.argtypes = [ctypes.c_char_p]
        self._bridge.r3_musa_load_hybrid_module.restype = ctypes.c_int
        self._bridge.r3_musa_launch_hybridmuon_ns5.argtypes = [
            _VOID_P,
            _VOID_P,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self._bridge.r3_musa_launch_hybridmuon_ns5.restype = ctypes.c_int
        self._bridge.r3_musa_unload_module.argtypes = []
        self._bridge.r3_musa_unload_module.restype = ctypes.c_int
        self._loaded = False

    def _load(self) -> None:
        status = self._bridge.r3_musa_load_hybrid_module(
            str(self._module_path).encode()
        )
        if status:
            raise RuntimeError(f"muModuleLoad/muModuleGetFunction failed: {status}")
        self._loaded = True

    @staticmethod
    def _stream_handle(device: torch.device) -> ctypes.c_void_p:
        import torch_musa  # noqa: F401

        stream = torch.musa.current_stream(device)
        handle = getattr(stream, "musa_stream", None)
        if callable(handle):
            handle = handle()
        if handle is None:
            handle = getattr(stream, "stream", None)
        if handle is None:
            raise RuntimeError(f"cannot read MUSA stream from {type(stream)!r}")
        if hasattr(handle, "value"):
            handle = handle.value
        return ctypes.c_void_p(int(handle))

    @torch.no_grad()
    def apply_(
        self,
        updates: Sequence[torch.Tensor],
        parameters: Sequence[torch.Tensor],
        *,
        learning_rate: float,
    ) -> None:
        if len(updates) != 10 or len(parameters) != 10:
            raise ValueError("expected six 70x96 and four 96x96 update/parameter pairs")
        if not math.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite")

        tensors = (*updates, *parameters)
        device = tensors[0].device
        if device.type != "musa":
            raise RuntimeError("native HybridMuon NS5 requires MUSA tensors")
        storage_ids = set()
        for index, (update, parameter, shape) in enumerate(
            zip(updates, parameters, _MATRIX_SHAPES)
        ):
            for label, tensor in (("update", update), ("parameter", parameter)):
                if tensor.device != device or tensor.device.type != "musa":
                    raise ValueError("all tensors must share one MUSA device")
                if tuple(tensor.shape) != shape or tensor.dtype != torch.float32:
                    raise ValueError(
                        f"{label}[{index}] must be FP32 with shape {shape}"
                    )
                if not tensor.is_contiguous() or tensor.data_ptr() % 16:
                    raise ValueError("all tensors must be contiguous and 16-byte aligned")
                storage_id = tensor.untyped_storage().data_ptr()
                if storage_id in storage_ids:
                    raise ValueError("update and parameter storages must be disjoint")
                storage_ids.add(storage_id)

        import torch_musa  # noqa: F401

        with torch.musa.device(device):
            if not self._loaded:
                self._load()
            update_ptrs = _VOID_ARRAY(*(ctypes.c_void_p(t.data_ptr()) for t in updates))
            parameter_ptrs = _VOID_ARRAY(*(ctypes.c_void_p(t.data_ptr()) for t in parameters))
            status = self._bridge.r3_musa_launch_hybridmuon_ns5(
                update_ptrs,
                parameter_ptrs,
                ctypes.c_float(learning_rate),
                self._stream_handle(device),
            )
            if status:
                raise RuntimeError(f"muLaunchKernel(HybridMuon NS5) failed: {status}")

    def close(self) -> None:
        if self._loaded:
            status = self._bridge.r3_musa_unload_module()
            if status:
                raise RuntimeError(f"muModuleUnload failed: {status}")
            self._loaded = False

    def __enter__(self) -> "NativeHybridMuonNS5":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
