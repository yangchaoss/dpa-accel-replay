#!/bin/sh
set -eu

: "${CXX:?set CXX to the host C++ compiler}"
: "${MUSA_DEVICE_TOOLKIT:?set MUSA_DEVICE_TOOLKIT to the installed device toolkit root}"
: "${MUSA_RUNTIME_DIR:?set MUSA_RUNTIME_DIR to the directory containing libmtrtc.so}"
: "${MUSA_RTC_INCLUDE:?set MUSA_RTC_INCLUDE to the directory containing mtrtc.h}"
: "${MUSA_DRIVER_INCLUDE:?set MUSA_DRIVER_INCLUDE to the directory containing musa.h}"
: "${MUSA_DRIVER_LIBRARY_DIR:?set MUSA_DRIVER_LIBRARY_DIR to the directory containing libmusa.so}"
: "${R3_BUILD_DIR:?set R3_BUILD_DIR to a private build directory}"

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$R3_BUILD_DIR"
musa_home="$R3_BUILD_DIR/musa"
mkdir -p "$musa_home/bin" "$musa_home/lib" "$musa_home/include" "$musa_home/mtgpu/bitcode"
ln -sfn "$MUSA_DEVICE_TOOLKIT/bin/llc" "$musa_home/bin/llc"
ln -sfn "$MUSA_DEVICE_TOOLKIT/bin/lld" "$musa_home/bin/lld"
ln -sfn lld "$musa_home/bin/ld.lld"
ln -sfn "$MUSA_DEVICE_TOOLKIT/mtgpu/bitcode/libdevice.bc" "$musa_home/mtgpu/bitcode/libdevice.bc"
cp "$script_dir/musa_rtc_header.h" "$musa_home/include/__clang_musa_runtime_wrapper.h"
cp "$script_dir/musa_rtc_header.h" "$musa_home/include/musa_rtc_header.h"
printf '#pragma once\n' > "$musa_home/include/assert.h"
cp -L "$MUSA_RUNTIME_DIR/libmtrtc.so" "$musa_home/lib/libmtrtc.so"
ln -sfn libmtrtc.so "$musa_home/lib/libmtrtc.so.14.0"

export MUSA_HOME="$musa_home" MUSA_PATH="$musa_home"
export MUSA_LIBDEVICE_PATH="$musa_home/mtgpu/bitcode/libdevice.bc"
export PATH="$musa_home/bin:$PATH"
export LD_LIBRARY_PATH="$musa_home/lib:${LD_LIBRARY_PATH:-}"
export CPATH="$musa_home/include${CPATH:+:$CPATH}"
export CPLUS_INCLUDE_PATH="$musa_home/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"

"$CXX" -O2 -std=c++17 \
    -I"$MUSA_RTC_INCLUDE" \
    -L"$musa_home/lib" \
    -Wl,-rpath,"$musa_home/lib" \
    "$script_dir/compile_mubin.cpp" -lmtrtc \
    -o "$R3_BUILD_DIR/compile_mubin"

"$CXX" -x c++ -O3 -std=c++17 -fPIC -shared \
    -I"$MUSA_DRIVER_INCLUDE" \
    "$script_dir/musa_driver_bridge.cpp" \
    -L"$MUSA_DRIVER_LIBRARY_DIR" \
    -Wl,-rpath,"$MUSA_DRIVER_LIBRARY_DIR" -lmusa \
    -o "$R3_BUILD_DIR/libmusa_driver_bridge.so"

"$R3_BUILD_DIR/compile_mubin" \
    "$script_dir/probe_vector.mu" \
    "$R3_BUILD_DIR/probe_vector.mubin" \
    "--include-path=$script_dir"

"$R3_BUILD_DIR/compile_mubin" \
    "$script_dir/hybridmuon_ns5.mu" \
    "$R3_BUILD_DIR/hybridmuon_ns5.mubin" \
    "--include-path=$musa_home/include"
