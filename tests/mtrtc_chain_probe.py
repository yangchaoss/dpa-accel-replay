#!/usr/bin/env python3
"""Verify MTRTC MUBIN loading and a native MUSA driver launch on S5000."""

from __future__ import annotations

import argparse
import ctypes
import json
import struct
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", required=True, type=Path)
    args = parser.parse_args()
    binary = args.build_dir / "probe_vector.mubin"
    bridge = ctypes.CDLL(str(args.build_dir / "libmusa_driver_bridge.so"))
    bridge.r3_musa_load_module.argtypes = [ctypes.c_char_p]
    bridge.r3_musa_load_module.restype = ctypes.c_int
    bridge.r3_musa_launch_vector_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    bridge.r3_musa_launch_vector_add.restype = ctypes.c_int
    bridge.r3_musa_unload_module.restype = ctypes.c_int

    image = binary.read_bytes()
    if image[:4] != b"\x7fELF" or struct.unpack_from("<H", image, 18)[0] != 253:
        raise RuntimeError("MUBIN must be ELF64 with vendor machine 253")

    device = torch.device("musa:0")
    torch.musa.set_device(device)
    left = torch.arange(4096, dtype=torch.float32, device=device)
    right = torch.full_like(left, 0.25)
    output = torch.empty_like(left)
    status = bridge.r3_musa_load_module(str(binary).encode())
    if status:
        raise RuntimeError(f"muModuleLoad/muModuleGetFunction failed: {status}")
    status = bridge.r3_musa_launch_vector_add(
        left.data_ptr(), right.data_ptr(), output.data_ptr(), left.numel(), None
    )
    if status:
        raise RuntimeError(f"muLaunchKernel failed: {status}")
    torch.musa.synchronize()
    max_error = float((output.cpu() - (torch.arange(4096) + 0.25)).abs().max())
    unload_status = bridge.r3_musa_unload_module()
    if max_error != 0.0 or unload_status:
        raise RuntimeError(f"probe mismatch={max_error}, unload={unload_status}")
    print(
        "MTRTC_CHAIN "
        + json.dumps(
            {
                "gpu": torch.musa.get_device_name(device),
                "mubin_bytes": len(image),
                "elf_machine": 253,
                "vector_elements": left.numel(),
                "max_abs_error": max_error,
                "module_unload_status": unload_status,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
