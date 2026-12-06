#!/bin/bash
# Build stem_daqiri_rx with the look-back recorder inside the receiver image (no image rebuild).
#
#   lookback/scripts/build_rx_lookback.sh [BUILD_DIR] [REPO]
#
#   BUILD_DIR  default ~/lookback_rx/build
#   REPO       this repository (default: two directories above this script); it needs cpp_daqiri/,
#              lookback/cpp/ and third_party/daqiri at the pinned commit (see AGENTS.md)
# Environment: IMAGE (default stem_daqiri:synthetic-amd64), CUDA_ARCH (default 120 = RTX 5060 Ti;
# 100 = B200, 86 = RTX A6000 / IGX).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
BUILD=${1:-$HOME/lookback_rx/build}
RX=$(realpath "${2:-$HERE}")
mkdir -p "$BUILD"
BUILD=$(realpath "$BUILD")
IMAGE=${IMAGE:-stem_daqiri:synthetic-amd64}
# The container paths (/work/rx, /work/build) are part of the CMake cache: keep them fixed.
set +e
docker run --rm --user "$(id -u):$(id -g)" -v "$RX:/work/rx:ro" -v "$BUILD:/work/build" \
    "$IMAGE" bash -c "
  cmake -S /work/rx/cpp_daqiri -B /work/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-120} -DDAQIRI_ENGINE=dpdk -DSTEM_DAQIRI_BUILD_TX=OFF \
        -DSTEM_DAQIRI_BUILD_RX=ON -DSTEM_DAQIRI_REQUIRE_HDF5=ON -DSTEM_DAQIRI_ENABLE_ZMQ=OFF \
        -DSTEM_DAQIRI_ENABLE_LOOKBACK=ON > /work/build/cmake.log 2>&1 \
    || { tail -40 /work/build/cmake.log; exit 1; }
  ninja -C /work/build stem_daqiri_rx" 2>&1 | grep -v -E "^$|^==|NVIDIA Release|Copyright|copyright|rights reserved|Various files|license|Product-Specific|GOVERNING|PyTorch|NOTE: The SHMEM|insufficient for PyTorch|docker run --gpus|NVIDIA Driver was not|Container Toolkit"
STATUS=${PIPESTATUS[0]}
set -e
[[ $STATUS -eq 0 ]] || { echo "build failed ($STATUS)" >&2; exit "$STATUS"; }
echo "built $BUILD/stem_daqiri_rx"
