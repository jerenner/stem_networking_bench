#!/bin/bash
# Throughput / latency matrix for the look-back recorder (run on the GPU box).
#   scripts/bench_cisneros.sh RUN_DIR OUT_DIR
#   SECTIONS="sparse" scripts/bench_cisneros.sh RUN_DIR OUT_DIR    # run only some sections
# "quiet" pools replay frames 256..639 (after warm-up, before the first event), so only
# the loop seam could trigger (it does not); "events" pools replay stretches with scripted
# events, so captures cover nearly every frame (a stress test: real experiments trigger far
# less often); "sparse" streams the quiet pool with a 512-frame excursion into frames
# 640..1151 (the E1 thickness step, then a step back) every 32768 frames, and writes the
# captures to disk: the operating point the recorder is meant for.
set -u
R=$1; O=$2; B=$(dirname "$0")/../cpp/lookback_bench
SECTIONS=${SECTIONS:-"quiet events write sparse disk"}
mkdir -p "$O"
has() { [[ " $SECTIONS " == *" $1 "* ]]; }
run() { label=$1; shift; echo "== $label"; "$B" --plan "$R/plan" --frames-file "$R/frames.u16" --label "$label" \
          --report "$O/bench_$label.json" "$@" 2>&1 | tail -6; }
QUIET="--pool-start 256 --pool-frames 384"
if has quiet; then
  run h2d_max_quiet      --source h2d $QUIET --frames 32768
  run d2d_max_quiet      --source d2d $QUIET --frames 65536
  run h2d_5GBps_quiet    --source h2d $QUIET --frames 32768 --rate 5
  run d2d_9GBps_quiet    --source d2d $QUIET --frames 65536 --rate 9
  run d2d_12.5GBps_quiet --source d2d $QUIET --frames 65536 --rate 12.5
fi
if has events; then
  run h2d_5GBps_events    --source h2d --frames 16384 --rate 5
  run d2d_9GBps_events    --source d2d --pool-start 1024 --pool-frames 1024 --frames 65536 --rate 9
  run d2d_12.5GBps_events --source d2d --pool-start 1024 --pool-frames 1024 --frames 65536 --rate 12.5
fi
if has write; then
  # Same stress with captures written to the NVMe (fdatasync per capture); deleted afterwards.
  rm -rf "$O/write_captures"
  run d2d_9GBps_events_write --source d2d --pool-start 1024 --pool-frames 1024 --frames 16384 --rate 9 \
      --capture-dir "$O/write_captures"
  du -sh "$O/write_captures"; rm -rf "$O/write_captures"
fi
if has sparse; then
  # 4 GB of pinned staging absorbs the ~2 GB of captures each excursion produces; the disk only
  # has to keep up with the average. Captures are written, then deleted. While a capture is being
  # copied out (~6 GB/s over this PCIe 3.0 x8 link) the input keeps arriving, so the device ring
  # needs slack beyond the look-back: runs at the default 64 buckets and at larger rings.
  INJ="--inject-start 640 --inject-frames 512 --inject-every 32768 --staging-buckets 128"
  for spec in "h2d 5 65536 64" "d2d 9 131072 64" "d2d 9 131072 144" \
              "d2d 12.5 131072 64" "d2d 12.5 131072 144" "d2d 12.5 131072 176"; do
    set -- $spec
    rm -rf "$O/sparse_captures"
    run ${1}_${2}GBps_ring${4}_sparse_write --source $1 --rate $2 --frames $3 --ring-buckets $4 $QUIET $INJ \
        --capture-dir "$O/sparse_captures"
    du -sh "$O/sparse_captures"; rm -rf "$O/sparse_captures"
  done
fi
if has disk; then
  echo "== disk: 4 GB sequential write with fdatasync"
  dd if=/dev/zero of="$O/dd_test" bs=64M count=64 conv=fdatasync 2>&1 | tail -1; rm -f "$O/dd_test"
fi
