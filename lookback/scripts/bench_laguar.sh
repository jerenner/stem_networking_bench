#!/bin/bash
# Look-back recorder benchmark matrix for laguar (2 x RTX 5060 Ti, PCIe 5.0 x8 each).
#   scripts/bench_laguar.sh RUN_DIR OUT_DIR
#   SECTIONS="sparse dual" scripts/bench_laguar.sh RUN_DIR OUT_DIR   # only some sections
#   CAP_DIR=/data/lookback_tmp ...                                    # where captures go (default OUT_DIR)
# Same scenarios as bench_cisneros.sh (see there); the faster host link allows the host->GPU
# source at 9 and 12.5 GB/s. "dualquiet" and "dual" run one recorder per GPU at the same time
# (one node serving two ports), without and with captures. Captures are written under CAP_DIR
# and deleted after each run.
set -u
R=$1; O=$2; B=$(dirname "$0")/../cpp/lookback_bench
SECTIONS=${SECTIONS:-"quiet events write sparse dualquiet dual disk"}
C=${CAP_DIR:-$O}
mkdir -p "$O" "$C"
has() { [[ " $SECTIONS " == *" $1 "* ]]; }
run() { label=$1; shift; echo "== $label"; "$B" --plan "$R/plan" --frames-file "$R/frames.u16" --label "$label" \
          --report "$O/bench_$label.json" "$@" 2>&1 | tail -6; }
QUIET="--pool-start 256 --pool-frames 384"
EVENTS="--pool-start 1024 --pool-frames 1024"
INJ="--inject-start 640 --inject-frames 512 --inject-every 32768 --staging-buckets 128"
if has quiet; then
  run h2d_max_quiet      --source h2d $QUIET --frames 32768
  run d2d_max_quiet      --source d2d $QUIET --frames 65536
  for rate in 9 12.5; do
    run h2d_${rate}GBps_quiet --source h2d $QUIET --frames 65536 --rate $rate
    run d2d_${rate}GBps_quiet --source d2d $QUIET --frames 65536 --rate $rate
  done
fi
if has events; then
  for rate in 9 12.5; do
    run h2d_${rate}GBps_events --source h2d $EVENTS --frames 65536 --rate $rate
    run d2d_${rate}GBps_events --source d2d $EVENTS --frames 65536 --rate $rate
  done
fi
if has write; then
  for rate in 9 12.5; do
    rm -rf "$C/write_captures"
    run d2d_${rate}GBps_events_write --source d2d $EVENTS --frames 16384 --rate $rate --capture-dir "$C/write_captures"
    du -sh "$C/write_captures"; rm -rf "$C/write_captures"
  done
fi
if has sparse; then
  for spec in "h2d 9" "h2d 12.5" "d2d 9" "d2d 12.5"; do
    set -- $spec
    rm -rf "$C/sparse_captures"
    run ${1}_${2}GBps_ring64_sparse_write --source $1 --rate $2 --frames 131072 $QUIET $INJ \
        --capture-dir "$C/sparse_captures"
    du -sh "$C/sparse_captures"; rm -rf "$C/sparse_captures"
  done
fi
# pair PREFIX SCENARIO ARGS...: one recorder per GPU, started together, labelled PREFIX_gpuN_dual_SCENARIO;
# a *_write scenario gets its own capture directory per GPU.
pair() {
  local pre=$1 scen=$2 dev; shift 2
  rm -rf "$C"/dual_captures_*
  for dev in 0 1; do
    local cap=(); [[ $scen == *write ]] && cap=(--capture-dir "$C/dual_captures_$dev")
    run ${pre}_gpu${dev}_dual_$scen --device $dev "$@" "${cap[@]}" > "$O/dual_$dev.log" &
  done
  wait
  cat "$O"/dual_0.log "$O"/dual_1.log; du -sh "$C"/dual_captures_* 2>/dev/null
  rm -rf "$C"/dual_captures_* "$O"/dual_?.log
}
if has dualquiet; then
  pair h2d_max quiet --source h2d $QUIET --frames 32768
  pair h2d_12.5GBps quiet --source h2d $QUIET --frames 65536 --rate 12.5
fi
if has dual; then
  for src in d2d h2d; do
    pair ${src}_12.5GBps_ring64 sparse_write --source $src --rate 12.5 --frames 131072 $QUIET $INJ
  done
fi
if has disk; then
  echo "== disk: 4 GB sequential write with fdatasync"
  dd if=/dev/zero of="$C/dd_test" bs=64M count=64 conv=fdatasync 2>&1 | tail -1; rm -f "$C/dd_test"
fi
