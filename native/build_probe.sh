#!/bin/sh
set -eu

: "${CXX:?set CXX to the host C++ compiler}"
: "${MUSA_RTC_INCLUDE:?set MUSA_RTC_INCLUDE to the directory containing mtrtc.h}"
: "${MUSA_RTC_LIBRARY_DIR:?set MUSA_RTC_LIBRARY_DIR to the directory containing libmtrtc.so}"
: "${MUSA_DRIVER_INCLUDE:?set MUSA_DRIVER_INCLUDE to the directory containing musa.h}"
: "${MUSA_DRIVER_LIBRARY_DIR:?set MUSA_DRIVER_LIBRARY_DIR to the directory containing libmusa.so}"
: "${R3_BUILD_DIR:?set R3_BUILD_DIR to a private build directory}"

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$R3_BUILD_DIR"

"$CXX" -O2 -std=c++17 \
    -I"$MUSA_RTC_INCLUDE" \
    -L"$MUSA_RTC_LIBRARY_DIR" \
    -Wl,-rpath,"$MUSA_RTC_LIBRARY_DIR" \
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
