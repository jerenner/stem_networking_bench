# B200 synthetic DAQIRI benchmark

**Test date:** 16 September 2026

**Hardware:** One NVIDIA B200 GPU on a Runpod node

**Software:** `stem_networking_bench` commit `ef38ad5e6daddd1cb125328d1300fdbbdb6cfc3e`

## Result at a glance

One B200 assembled and processed eight independent synthetic detector streams at
an aggregate target of **800 Gbit/s** for 60 seconds. The completed-bucket rate
was **799.4 Gbit/s**, with no incomplete batches, output-pool drops, or
unexpected packets. With pacing removed, the same chain completed **2,678
Gbit/s** (2.68 Tbit/s) for 60 seconds. This is about **3.35 times** the tested
800-Gbit/s target, for the synthetic GPU-side workload described below.

| Test | Completed rate | Completed 128-frame buckets | GPU utilization, sampled mean | Outcome |
| --- | ---: | ---: | ---: | --- |
| 8 x 100 Gbit/s paced | 799.4 Gbit/s | 5,880 in 60 s | 32% | Kept pace; final schedule lag below 1 ms per receiver |
| 8 receivers, maximum rate | 2,678 Gbit/s | 19,700 in 60 s | 100% | No incomplete batches or output-pool drops |

The paced run's packet-input rate was 800.0 Gbit/s. Its slightly lower
completed rate reflects partial buckets left at the 60-second cutoff, not
reported packet loss. Maximum schedule lag was 25.8 ms across the eight paced
receivers and did not accumulate; all final lags were below 0.9 ms. Schedule
lag is not defined as a useful keep-up measure in the unpaced run.

## What was tested

- Eight independent logical receivers, each with all eight source IDs active,
  assembled native 4,096-sample tiles into 1,024 x 3,840 images in 128-frame
  buckets.
- Input used the synthetic `walking_dot` packet pattern and the corresponding
  `walking_dot_dark_frame.h5` calibration, not microscope-acquired frames.
- GPU processing included dark-frame subtraction, the static valid-pixel mask,
  grouped BLR correction, two-sided dynamic half-column masking, and a sum
  across each corrected 128-frame bucket (`processor.noop: false`).
- The packet pool was generated in GPU memory before timing began and reused
  during the run. The rate includes Ethernet, IP, UDP, STEM header, and payload
  bytes, but excludes Ethernet FCS, preamble, and inter-packet gap.
- The normal HDF5 writer was in no-op mode; burst writing and the thinned
  ZeroMQ stream were disabled. The test therefore measures assembly and GPU
  processing capacity, not sustained disk or viewer-output capacity.

A separate finite validation run assembled two buckets per receiver (16 buckets,
2,048 frames total) with **zero raw-frame placement mismatches**. That check is
performed before detector corrections. Numerical equivalence of the final
corrected/summed output was not checked in this run; output validation was
disabled in both 60-second throughput runs.

## GPU telemetry

`nvidia-smi` was sampled approximately once per second during each throughput
run, excluding initial startup samples:

| Metric | 800-Gbit/s paced | Maximum rate |
| --- | ---: | ---: |
| GPU utilization, mean | 32% | 100% |
| Device-memory activity, mean | 15% | 50% |
| VRAM allocated | 31,790 MiB | 31,790 MiB |
| GPU power, mean | 358 W | 637 W |

The GPU exposed 183,359 MiB of VRAM, so the benchmark allocated about 17% of
it. Device-memory activity is the fraction of sampled time during which GPU
memory was read or written; it is neither VRAM occupancy nor a measurement of
peak-bandwidth utilization.

## Interpretation and next checks

These results show substantial **GPU-side** margin for the current correction
and summing chain at eight synthetic 100-Gbit/s streams. They do **not**
establish 800-Gbit/s end-to-end acquisition: the synthetic source bypassed the
NIC, DPDK, GPUDirect transfer, and real FPGA packet timing. Nor do they test
simultaneous HDF5/burst writing or ZeroMQ output. The two throughput runs were
60 seconds each, rather than the planned five-minute endurance check.

Before claiming full-system keep-up, repeat the paced test for at least five
minutes and test the actual NIC-to-GPU path, output modes, and production packet
timing. A separate numerical comparison should verify the post-correction
output against an independent reference.

**Result artifacts:** `b200_results/synthetic_benchmark_runs/` on the analysis
machine, in run directories `20260916T120438Z_b200_validate`,
`20260916T120441Z_b200_800gbps`, and `20260916T120543Z_b200_maximum`.
Each directory contains the exact runtime configuration, metadata,
`daqiri.log`, and GPU telemetry.

For benchmark design and reproduction instructions, see
[Synthetic packet benchmark](SYNTHETIC_PACKET_BENCHMARK.md).
