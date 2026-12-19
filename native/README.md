# MTRTC driver bring-up

This standalone path stages a private MUSA toolkit, builds a host MTRTC
compiler helper and a `libmusa` driver bridge, compiles the vector probe and
the generic FP32 Gram/NS5 `.mu` kernels to MUBINs, and launches them from Python.
`r3_hybridmuon_step` takes one 256-thread block per Muon matrix of any shape with
`min(rows, cols) <= 96` and `max(rows, cols) <= 128`, folding momentum, Magma
damping, weight decay and five Newton-Schulz steps into the block; it uses
padded 96x132 and 96x100 shared buffers plus a 4x256 reduction (93,192 B). The
`r3_hybridmuon_adam` kernel handles flat non-matrix parameters. Both kernels pass
their pointer/parameter arrays by value as struct arguments (verified on
S5000).

Set `CXX`, `MUSA_DEVICE_TOOLKIT`, `MUSA_RUNTIME_DIR`, `MUSA_RTC_INCLUDE`,
`MUSA_DRIVER_INCLUDE`, `MUSA_DRIVER_LIBRARY_DIR`, and `R3_BUILD_DIR` for the
installed image. The script assembles a private `musa/` toolkit root, including
the MTRTC wrapper header, without writing to the image. Run
`sh native/build_probe.sh`, then use
`PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 tests/mtrtc_chain_probe.py --build-dir "$R3_BUILD_DIR"` to validate
the MTRTC loading chain and
`PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 tests/hybridmuon_ns5_bench.py --build-dir "$R3_BUILD_DIR"` to check
the fused optimizer against CPU FP32/FP64 references and measure MUSAGraph.

The build is private: the script writes compiler and kernel artifacts only to
`R3_BUILD_DIR`. It does not install software or modify the image.
