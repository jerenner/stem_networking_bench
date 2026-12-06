#!/bin/bash
# Run stem_daqiri_rx with the look-back recorder (built by build_rx_lookback.sh) in the receiver image.
#
#   scripts/run_rx_lookback.sh CONFIG.yaml MODEL_DIR OUT_DIR [CAPTURE_DIR] [-- extra receiver args]
#
#   CONFIG.yaml   receiver config (configs/rx/*.yaml)
#   MODEL_DIR     lookback_py/rx_model.py output, mounted at /model
#   OUT_DIR       run directory, mounted at /out: daqiri.log, lookback_report.json, dump/, nvidia_smi.csv
#   CAPTURE_DIR   mounted at /captures (default OUT_DIR/captures); emptied first
# Environment: GPU (default 0), IMAGE (default stem_daqiri:synthetic-amd64), BUILD (default ~/lookback_rx/build).
set -euo pipefail
CONFIG=$(realpath "$1"); MODEL=$(realpath "$2"); OUT=$3; shift 3
CAPS=""
if [[ $# -gt 0 && $1 != "--" ]]; then CAPS=$1; shift; fi
[[ ${1:-} == "--" ]] && shift
GPU=${GPU:-0}
IMAGE=${IMAGE:-stem_daqiri:synthetic-amd64}
BUILD=$(realpath "${BUILD:-$HOME/lookback_rx/build}")
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
CAPS=${CAPS:-$OUT/captures}
rm -rf "$CAPS" "$OUT/dump"
mkdir -p "$CAPS" "$OUT/dump"
CAPS=$(realpath "$CAPS")
cp "$CONFIG" "$OUT/config.yaml"
cp "$MODEL/plan/plan.txt" "$OUT/plan.txt"
cp "$MODEL/expected.json" "$OUT/expected.json" 2>/dev/null || true
{
  echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "host=$(hostname)"; echo "gpu=$GPU"
  echo "image=$IMAGE $(docker image inspect --format '{{.Id}}' "$IMAGE")"
  echo "binary_sha256=$(sha256sum "$BUILD/stem_daqiri_rx" | cut -d' ' -f1)"
  echo "model=$MODEL"; echo "captures=$CAPS"
} > "$OUT/metadata.txt"
nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm \
    --format=csv,nounits --loop-ms=500 > "$OUT/nvidia_smi.csv" 2>/dev/null &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
set +e
docker run --rm --network none --gpus "device=$GPU" --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" \
    -v "$BUILD:/build:ro" -v "$MODEL:/model:ro" -v "$OUT:/out" -v "$CAPS:/captures" -v "$OUT/config.yaml:/run/rx.yaml:ro" \
    -v "$MODEL/dark.h5:/calibration/dark.h5:ro" \
    "$IMAGE" /build/stem_daqiri_rx /run/rx.yaml "$@" 2>&1 \
    | grep -v -E "^$|^==|NVIDIA Release|Copyright|copyright|rights reserved|Various files|license|Product-Specific|GOVERNING|PyTorch|NOTE: The SHMEM|insufficient for PyTorch|docker run --gpus" \
    | tee "$OUT/daqiri.log"
STATUS=${PIPESTATUS[0]}
set -e
kill $SMI 2>/dev/null || true
du -sh "$CAPS" | tee -a "$OUT/metadata.txt"
echo "exit $STATUS" | tee -a "$OUT/metadata.txt"
exit "$STATUS"
