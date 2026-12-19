# SPDX-License-Identifier: LGPL-3.0-or-later
"""ctypes entry point for the generalized MTRTC HybridMuon kernels.

Two device kernels are exposed:

* ``apply_step`` runs the Muon path for every matrix in one launch.  Each
  matrix may be any ``(rows, cols)`` shape with ``min(rows, cols) <= 96`` and
  ``max(rows, cols) <= 128``.  Momentum (Nesterov), Magma-lite damping, weight
  decay, five FP32 Gram/Newton-Schulz steps and the in-place parameter update
  all happen in the same thread block.
* ``apply_adam`` runs the bias-corrected Adam update for non-matrix parameters
  in one launch.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Sequence

import torch


_MAX_MATRICES = 16
_MAX_ADAM = 16
_LOCAL_LIMIT = 96
_WIDE_LIMIT = 128
_LONGLONG_P = ctypes.POINTER(ctypes.c_longlong)
_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_INT_P = ctypes.POINTER(ctypes.c_int)


def _ll_array(values: Sequence[int]):
    return (ctypes.c_longlong * len(values))(*values)


def _f_array(values: Sequence[float]):
    return (ctypes.c_float * len(values))(*values)


def _i_array(values: Sequence[int]):
    return (ctypes.c_int * len(values))(*values)


class NativeHybridMuonNS5:
    """Own the process-global MTRTC module state for the HybridMuon kernels."""

    def __init__(self, build_dir: str | Path) -> None:
        build_dir = Path(build_dir)
        self._module_path = build_dir / "hybridmuon_ns5.mubin"
        bridge_path = build_dir / "libmusa_driver_bridge.so"
        if not self._module_path.is_file() or not bridge_path.is_file():
            raise FileNotFoundError("build_dir must contain the MUBIN and driver bridge")
        self._bridge = ctypes.CDLL(str(bridge_path))
        self._bridge.r3_musa_load_hybrid_module.argtypes = [ctypes.c_char_p]
        self._bridge.r3_musa_load_hybrid_module.restype = ctypes.c_int
        self._bridge.r3_musa_unload_module.argtypes = []
        self._bridge.r3_musa_unload_module.restype = ctypes.c_int
        self._bridge.r3_musa_launch_hybridmuon_step.argtypes = [
            _LONGLONG_P,
            _LONGLONG_P,
            _LONGLONG_P,
            _LONGLONG_P,
            _FLOAT_P,
            _FLOAT_P,
            _FLOAT_P,
            _INT_P,
            _INT_P,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self._bridge.r3_musa_launch_hybridmuon_step.restype = ctypes.c_int
        self._bridge.r3_musa_launch_hybridmuon_adam.argtypes = [
            _LONGLONG_P,
            _LONGLONG_P,
            _LONGLONG_P,
            _LONGLONG_P,
            _FLOAT_P,
            _FLOAT_P,
            _FLOAT_P,
            _LONGLONG_P,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self._bridge.r3_musa_launch_hybridmuon_adam.restype = ctypes.c_int
        self._loaded = False

    def _load(self) -> None:
        status = self._bridge.r3_musa_load_hybrid_module(str(self._module_path).encode())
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

    @staticmethod
    def _validate_tensor(tensor: torch.Tensor, device: torch.device, label: str) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{label} must be a torch.Tensor")
        if tensor.device != device or tensor.device.type != "musa":
            raise ValueError("all tensors must share one MUSA device")
        if tensor.dtype != torch.float32:
            raise ValueError(f"{label} must be FP32")
        if not tensor.is_contiguous() or tensor.data_ptr() % 16:
            raise ValueError(f"{label} must be contiguous and 16-byte aligned")

    @staticmethod
    def _check_disjoint(tensors, storage_ids) -> None:
        for tensor in tensors:
            storage_id = tensor.untyped_storage().data_ptr()
            if storage_id in storage_ids:
                raise ValueError("update and parameter storages must be disjoint")
            storage_ids.add(storage_id)

    @torch.no_grad()
    def apply_step(
        self,
        updates: Sequence[torch.Tensor],
        parameters: Sequence[torch.Tensor],
        *,
        learning_rate: float,
        lr_adjust_coeff: float = 0.18,
        momentum: float | None = None,
        momentum_buffers: Sequence[torch.Tensor] | None = None,
        weight_decay: float = 0.0,
        magma_scores: Sequence[torch.Tensor] | None = None,
        damping: Sequence[float] | None = None,
    ) -> None:
        if len(updates) != len(parameters):
            raise ValueError("updates and parameters must have equal length")
        count = len(updates)
        if not 1 <= count <= _MAX_MATRICES:
            raise ValueError(f"expected 1..{_MAX_MATRICES} matrices")
        if not math.isfinite(learning_rate) or not math.isfinite(lr_adjust_coeff):
            raise ValueError("learning_rate and lr_adjust_coeff must be finite")
        device = parameters[0].device
        storage_ids: set[int] = set()
        rows_list: list[int] = []
        cols_list: list[int] = []
        decay_factor = 1.0 - learning_rate * float(weight_decay)
        lr_scales: list[float] = []
        for index, (update, parameter) in enumerate(zip(updates, parameters)):
            self._validate_tensor(update, device, f"update[{index}]")
            self._validate_tensor(parameter, device, f"parameter[{index}]")
            shape = tuple(parameter.shape)
            if update.shape != parameter.shape or len(shape) != 2:
                raise ValueError(f"matrix {index} must be a 2D update/parameter pair")
            rows, cols = shape
            if min(rows, cols) > _LOCAL_LIMIT or max(rows, cols) > _WIDE_LIMIT:
                raise ValueError(
                    f"matrix {index} shape {shape} exceeds min<={_LOCAL_LIMIT}, "
                    f"max<={_WIDE_LIMIT}"
                )
            rows_list.append(rows)
            cols_list.append(cols)
            lr_scales.append(
                learning_rate * lr_adjust_coeff * math.sqrt(float(max(rows, cols)))
            )
        self._check_disjoint(updates, storage_ids)
        self._check_disjoint(parameters, storage_ids)

        use_momentum = momentum is not None
        if use_momentum:
            if momentum_buffers is None or len(momentum_buffers) != count:
                raise ValueError("momentum_buffers must match the matrix count")
            for index, buffer in enumerate(momentum_buffers):
                self._validate_tensor(buffer, device, f"momentum[{index}]")
                if buffer.shape != updates[index].shape:
                    raise ValueError(f"momentum[{index}] shape mismatch")
            self._check_disjoint(momentum_buffers, storage_ids)
            momentum_values = [buffer.data_ptr() for buffer in momentum_buffers]
            momentum_scalar = float(momentum)
        else:
            if momentum_buffers is not None:
                raise ValueError("momentum_buffers require a momentum value")
            momentum_values = [0] * count
            momentum_scalar = 0.0

        use_magma = magma_scores is not None
        if use_magma:
            if len(magma_scores) != count:
                raise ValueError("magma_scores must match the matrix count")
            for index, score in enumerate(magma_scores):
                self._validate_tensor(score, device, f"magma_score[{index}]")
                if score.numel() != 1:
                    raise ValueError(f"magma_score[{index}] must hold one float")
            self._check_disjoint(magma_scores, storage_ids)
            magma_values = [score.data_ptr() for score in magma_scores]
        else:
            magma_values = [0] * count

        if damping is None:
            damping_list = [1.0] * count
        else:
            if len(damping) != count:
                raise ValueError("damping must match the matrix count")
            damping_list = [float(value) for value in damping]

        import torch_musa  # noqa: F401

        with torch.musa.device(device):
            if not self._loaded:
                self._load()
            status = self._bridge.r3_musa_launch_hybridmuon_step(
                _ll_array([t.data_ptr() for t in updates]),
                _ll_array(momentum_values),
                _ll_array([t.data_ptr() for t in parameters]),
                _ll_array(magma_values),
                _f_array(lr_scales),
                _f_array([decay_factor] * count),
                _f_array(damping_list),
                _i_array(rows_list),
                _i_array(cols_list),
                count,
                1 if use_momentum else 0,
                1 if use_magma else 0,
                momentum_scalar,
                self._stream_handle(device),
            )
            if status:
                raise RuntimeError(f"muLaunchKernel(HybridMuon step) failed: {status}")

    @torch.no_grad()
    def apply_adam(
        self,
        gradients: Sequence[torch.Tensor],
        exp_avgs: Sequence[torch.Tensor],
        exp_avg_sqs: Sequence[torch.Tensor],
        parameters: Sequence[torch.Tensor],
        step_sizes: Sequence[float],
        bias_corr2s: Sequence[float],
        *,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1.0e-20,
        decay: float = 1.0,
    ) -> None:
        count = len(parameters)
        if not 1 <= count <= _MAX_ADAM:
            raise ValueError(f"expected 1..{_MAX_ADAM} Adam parameters")
        for label, group in (
            ("gradients", gradients),
            ("exp_avgs", exp_avgs),
            ("exp_avg_sqs", exp_avg_sqs),
            ("step_sizes", step_sizes),
            ("bias_corr2s", bias_corr2s),
        ):
            if len(group) != count:
                raise ValueError(f"{label} must match the parameter count")
        device = parameters[0].device
        storage_ids: set[int] = set()
        numels: list[int] = []
        for index, parameter in enumerate(parameters):
            self._validate_tensor(parameter, device, f"parameter[{index}]")
            for label, tensor in (
                ("gradient", gradients[index]),
                ("exp_avg", exp_avgs[index]),
                ("exp_avg_sq", exp_avg_sqs[index]),
            ):
                self._validate_tensor(tensor, device, f"{label}[{index}]")
                if tensor.shape != parameter.shape:
                    raise ValueError(f"{label}[{index}] shape mismatch")
            numels.append(parameter.numel())
        for group in (gradients, exp_avgs, exp_avg_sqs, parameters):
            self._check_disjoint(group, storage_ids)

        import torch_musa  # noqa: F401

        with torch.musa.device(device):
            if not self._loaded:
                self._load()
            status = self._bridge.r3_musa_launch_hybridmuon_adam(
                _ll_array([t.data_ptr() for t in gradients]),
                _ll_array([t.data_ptr() for t in exp_avgs]),
                _ll_array([t.data_ptr() for t in exp_avg_sqs]),
                _ll_array([t.data_ptr() for t in parameters]),
                _f_array([float(value) for value in step_sizes]),
                _f_array([float(value) for value in bias_corr2s]),
                _f_array([float(decay)] * count),
                _ll_array(numels),
                count,
                float(beta1),
                float(beta2),
                float(eps),
                self._stream_handle(device),
            )
            if status:
                raise RuntimeError(f"muLaunchKernel(HybridMuon Adam) failed: {status}")

    @torch.no_grad()
    def apply_(
        self,
        updates: Sequence[torch.Tensor],
        parameters: Sequence[torch.Tensor],
        *,
        learning_rate: float,
    ) -> None:
        """Backward-compatible orthogonalize-and-apply (no momentum/Magma/decay)."""
        self.apply_step(updates, parameters, learning_rate=learning_rate)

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
