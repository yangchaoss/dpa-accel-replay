# MTRTC driver bring-up

This standalone probe builds a host MTRTC compiler helper and a `libmusa`
driver bridge, compiles a small `.mu` kernel to an ELF MUBIN, then loads and
launches it from Python on the active MUSA device.

Set `CXX`, `MUSA_RTC_INCLUDE`, `MUSA_RTC_LIBRARY_DIR`, `MUSA_DRIVER_INCLUDE`,
`MUSA_DRIVER_LIBRARY_DIR`, and `R3_BUILD_DIR` for the installed image. Run
`sh native/build_probe.sh`, then
`python3 tests/mtrtc_chain_probe.py --build-dir "$R3_BUILD_DIR"`.

The build is private: the script writes compiler and kernel artifacts only to
`R3_BUILD_DIR`. It does not install software or modify the image.
