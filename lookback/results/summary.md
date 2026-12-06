## Parity: CUDA recorder vs NumPy reference

| quantity | count | result |
|---|---|---|
| stitched spectra | 13,369,344 values | bit-identical |
| projections (float64) | 11 per frame | max relative diff 1.1e-12 |
| ZLP alignment offset | per frame | max diff 2.2e-16 eV |
| X-ray hot pixels | 14,157 | identical per frame |
| triggers | 12 | identical |
| capture windows | 5 | identical |
| captured raw frames | 2,787 | byte-identical to source |
| capture spectra snapshots | 9,818 spectra | identical to reference |

## Detection of the scripted events

| event | type | onset | first trigger | delay (frames) | statistic (rule) | onset estimate error | capture | frames kept before onset | all statistics fired |
|---|---|---|---|---|---|---|---|---|---|
| E1 | thickness step | 640 | 647 | 7 | zlp_fraction (cusum) | 0 | 0 | 377 | li_k_fraction, lowloss_fraction, mn_l_fraction, o_k_fraction, ti_l_fraction, zlp_fraction |
| E2 | transient | 1152 | 1153 | 1 | zlp_fraction (fast) | 0 | 1 | 383 | lowloss_fraction, zlp_fraction |
| E3 | edge scale | 1664 | 1791 | 127 | o_k_fraction (cusum) | 16 | 2 | 257 | mn_l_fraction, o_k_fraction |
| E4 | energy jump | 2304 | 2305 | 1 | zlp_centroid_eV (fast) | 0 | 3 | 383 | zlp_centroid_eV |
| E5 | white line change | 2944 | 3055 | 111 | mn_l3_centroid_eV (cusum) | 0 | 4 | 273 | mn_l3_centroid_eV |

Triggers not attributable to any event: 0

## Benchmarks

| run | source | target GB/s | achieved GB/s | frames/s | late buckets | GPU ms/bucket p50 | latency p50 ms | p99 ms | max ms | triggers | captures | frames captured | GB copied | GB written | max producer wait ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h2d_5GBps_quiet | h2d | 5 | 5.00 | 2542 | 0 / 2048 | 0.93 | 0.93 | 0.95 | 0.99 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| h2d_max_quiet | h2d | max | 6.32 | 3215 | 0 / 2048 | 0.96 | 0.96 | 1.19 | 1.25 | 0 | 0 | 0.0% | 0.0 | 0.0 | 6.0 |
| d2d_9GBps_quiet | d2d | 9 | 9.00 | 4577 | 0 / 4096 | 1.15 | 1.16 | 1.19 | 1.38 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| d2d_12.5GBps_quiet | d2d | 12.5 | 12.50 | 6357 | 0 / 4096 | 0.92 | 0.92 | 0.95 | 1.38 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| d2d_max_quiet | d2d | max | 28.94 | 14720 | 0 / 4096 | 8.14 | 8.14 | 8.23 | 8.26 | 0 | 0 | 0.0% | 0.0 | 0.0 | 1.8 |
| h2d_5GBps_ring64_sparse_write | h2d | 5 | 5.00 | 2542 | 0 / 4096 | 0.92 | 0.92 | 1.19 | 1.34 | 15 | 4 | 3.8% | 4.9 | 4.9 | 0.0 |
| d2d_9GBps_ring64_sparse_write | d2d | 9 | 9.00 | 4577 | 346 / 8192 | 1.13 | 1.14 | 8.09 | 8.13 | 35 | 10 | 4.7% | 12.1 | 12.1 | 134.2 |
| d2d_9GBps_ring144_sparse_write | d2d | 9 | 9.00 | 4577 | 0 / 8192 | 1.13 | 1.14 | 1.26 | 1.46 | 35 | 10 | 4.7% | 12.1 | 12.1 | 0.0 |
| d2d_12.5GBps_ring64_sparse_write | d2d | 12.5 | 12.50 | 6357 | 781 / 8192 | 0.93 | 0.93 | 8.20 | 8.27 | 35 | 10 | 4.7% | 12.1 | 12.1 | 137.4 |
| d2d_12.5GBps_ring144_sparse_write | d2d | 12.5 | 12.50 | 6357 | 333 / 8192 | 0.93 | 0.93 | 8.13 | 8.20 | 35 | 10 | 4.7% | 12.1 | 12.1 | 18.2 |
| d2d_12.5GBps_ring176_sparse_write | d2d | 12.5 | 12.50 | 6358 | 78 / 8192 | 0.93 | 0.93 | 1.23 | 8.19 | 35 | 10 | 4.7% | 12.1 | 12.1 | 5.1 |
| h2d_5GBps_events | h2d | 5 | 4.83 | 2455 | 446 / 1024 | 1.13 | 1.14 | 1.32 | 1.34 | 63 | 26 | 94.7% | 30.5 | 0.0 | 207.3 |
| d2d_9GBps_events | d2d | 9 | 4.82 | 2452 | 3964 / 4096 | 1.04 | 1.04 | 2.37 | 2.40 | 266 | 139 | 117.9% | 151.9 | 0.0 | 140.6 |
| d2d_12.5GBps_events | d2d | 12.5 | 4.83 | 2454 | 3984 / 4096 | 1.06 | 1.06 | 2.39 | 2.43 | 266 | 139 | 117.9% | 151.9 | 0.0 | 140.9 |
| d2d_9GBps_events_write | d2d | 9 | 0.56 | 285 | 895 / 1024 | 0.98 | 0.98 | 2.40 | 3.04 | 64 | 33 | 112.5% | 36.2 | 36.2 | 2187.0 |

## Sparse-event runs: detection at speed

| run | excursions | entries detected | entry delay p50 / max (frames) | exits detected | entries inside a capture | unattributed triggers | GB written | staging wait (s) |
|---|---|---|---|---|---|---|---|---|
| h2d_5GBps_ring64_sparse_write | 2 | 2 / 2 | 6 / 6 | 1 / 1 | 2 / 2 | 0 | 4.9 | 0.00 |
| d2d_9GBps_ring64_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| d2d_9GBps_ring144_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| d2d_12.5GBps_ring64_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| d2d_12.5GBps_ring144_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| d2d_12.5GBps_ring176_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
