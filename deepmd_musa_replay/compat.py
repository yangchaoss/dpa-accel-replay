# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicitly enable the one validated S5000 FP64 runtime in a dedicated worker."""

import hashlib
import threading
from pathlib import Path

_local = threading.local()


def ready():
    return hasattr(_local, "state")


def enable_image_fp64():
    """Install only on a direct, explicit request in an isolated process."""
    if ready():
        return
    import gpu_binary_runtime
    import torch

    if torch.__version__.split("+")[0] != "2.9.0":
        raise RuntimeError("Unvalidated MUSA runtime version")
    digest = hashlib.sha256(Path(gpu_binary_runtime.__file__).read_bytes()).hexdigest()
    if digest != "7f0be4f8b2323e97cad6e7967765850322d18bdb137ad43c5b59aead69790877":
        raise RuntimeError("Unvalidated FP64 adapter")
    _local.state = gpu_binary_runtime.install(
        "988b791e29be2297d3b4b2623132dbce4d2f9b132a665722e254a28d94aca45d"
    )
