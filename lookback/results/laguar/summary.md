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
| h2d_9GBps_quiet | h2d | 9 | 9.00 | 4577 | 0 / 4096 | 0.53 | 0.53 | 0.54 | 0.57 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| h2d_12.5GBps_quiet | h2d | 12.5 | 12.50 | 6357 | 0 / 4096 | 0.52 | 0.53 | 0.54 | 0.58 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| h2d_max_quiet | h2d | max | 28.72 | 14608 | 0 / 2048 | 0.56 | 0.56 | 0.57 | 0.58 | 0 | 0 | 0.0% | 0.0 | 0.0 | 1.5 |
| d2d_9GBps_quiet | d2d | 9 | 9.00 | 4577 | 0 / 4096 | 0.54 | 0.55 | 0.56 | 0.69 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| d2d_12.5GBps_quiet | d2d | 12.5 | 12.50 | 6357 | 0 / 4096 | 0.54 | 0.54 | 0.56 | 0.67 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| d2d_max_quiet | d2d | max | 43.37 | 22057 | 0 / 4096 | 5.48 | 5.48 | 5.52 | 5.54 | 0 | 0 | 0.0% | 0.0 | 0.0 | 1.2 |
| h2d_9GBps_ring64_sparse_write | h2d | 9 | 9.00 | 4577 | 0 / 8192 | 0.53 | 0.53 | 0.57 | 0.62 | 35 | 10 | 4.7% | 12.1 | 12.1 | 0.0 |
| h2d_12.5GBps_ring64_sparse_write | h2d | 12.5 | 12.50 | 6357 | 0 / 8192 | 0.53 | 0.53 | 0.60 | 0.64 | 35 | 10 | 4.7% | 12.1 | 12.1 | 0.0 |
| d2d_9GBps_ring64_sparse_write | d2d | 9 | 9.00 | 4578 | 0 / 8192 | 0.54 | 0.55 | 0.60 | 0.65 | 35 | 10 | 4.7% | 12.1 | 12.1 | 0.0 |
| d2d_12.5GBps_ring64_sparse_write | d2d | 12.5 | 12.50 | 6358 | 0 / 8192 | 0.54 | 0.55 | 0.61 | 0.67 | 35 | 10 | 4.7% | 12.1 | 12.1 | 0.0 |
| h2d_9GBps_events | h2d | 9 | 9.00 | 4577 | 0 / 4096 | 0.53 | 0.54 | 0.62 | 0.62 | 266 | 139 | 117.9% | 151.9 | 0.0 | 0.0 |
| h2d_12.5GBps_events | h2d | 12.5 | 12.50 | 6356 | 0 / 4096 | 0.54 | 0.54 | 0.62 | 0.63 | 266 | 139 | 117.9% | 151.9 | 0.0 | 0.0 |
| d2d_9GBps_events | d2d | 9 | 9.00 | 4577 | 0 / 4096 | 0.55 | 0.55 | 0.65 | 0.73 | 266 | 139 | 117.9% | 151.9 | 0.0 | 0.0 |
| d2d_12.5GBps_events | d2d | 12.5 | 12.50 | 6357 | 0 / 4096 | 0.57 | 0.57 | 0.64 | 0.65 | 266 | 139 | 117.9% | 151.9 | 0.0 | 0.0 |
| d2d_9GBps_events_write | d2d | 9 | 4.09 | 2081 | 848 / 1024 | 0.54 | 0.55 | 1.44 | 1.45 | 64 | 33 | 112.5% | 36.2 | 36.2 | 224.8 |
| d2d_12.5GBps_events_write | d2d | 12.5 | 2.70 | 1371 | 880 / 1024 | 0.54 | 0.55 | 1.44 | 1.45 | 64 | 33 | 112.5% | 36.2 | 36.2 | 909.7 |
| h2d_12.5GBps_gpu0_dual_quiet | h2d | 12.5 | 12.50 | 6357 | 0 / 4096 | 0.53 | 0.53 | 0.53 | 0.57 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| h2d_12.5GBps_gpu1_dual_quiet | h2d | 12.5 | 12.50 | 6357 | 0 / 4096 | 0.51 | 0.51 | 0.52 | 0.55 | 0 | 0 | 0.0% | 0.0 | 0.0 | 0.0 |
| h2d_max_gpu0_dual_quiet | h2d | max | 24.75 | 12588 | 0 / 2048 | 0.56 | 0.56 | 0.57 | 0.57 | 0 | 0 | 0.0% | 0.0 | 0.0 | 1.7 |
| h2d_max_gpu1_dual_quiet | h2d | max | 24.75 | 12588 | 0 / 2048 | 0.55 | 0.55 | 0.56 | 0.57 | 0 | 0 | 0.0% | 0.0 | 0.0 | 1.5 |
| h2d_12.5GBps_ring64_gpu0_dual_sparse_write | h2d | 12.5 | 12.47 | 6343 | 509 / 8192 | 0.52 | 0.52 | 0.67 | 0.80 | 35 | 10 | 4.7% | 12.1 | 12.1 | 4.8 |
| h2d_12.5GBps_ring64_gpu1_dual_sparse_write | h2d | 12.5 | 12.47 | 6343 | 912 / 8192 | 0.52 | 0.52 | 0.67 | 0.80 | 35 | 10 | 4.7% | 12.1 | 12.1 | 155.2 |
| d2d_12.5GBps_ring64_gpu0_dual_sparse_write | d2d | 12.5 | 12.50 | 6358 | 0 / 8192 | 0.55 | 0.55 | 0.63 | 0.72 | 35 | 10 | 4.7% | 12.1 | 12.1 | 0.0 |
| d2d_12.5GBps_ring64_gpu1_dual_sparse_write | d2d | 12.5 | 12.50 | 6358 | 106 / 8192 | 0.54 | 0.54 | 0.64 | 5.45 | 35 | 10 | 4.7% | 12.1 | 12.1 | 58.0 |

## Sparse-event runs: detection at speed

| run | excursions | entries detected | entry delay p50 / max (frames) | exits detected | entries inside a capture | unattributed triggers | GB written | staging wait (s) |
|---|---|---|---|---|---|---|---|---|
| h2d_9GBps_ring64_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| h2d_12.5GBps_ring64_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| d2d_9GBps_ring64_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| d2d_12.5GBps_ring64_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| h2d_12.5GBps_ring64_gpu0_dual_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| h2d_12.5GBps_ring64_gpu1_dual_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| d2d_12.5GBps_ring64_gpu0_dual_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
| d2d_12.5GBps_ring64_gpu1_dual_sparse_write | 4 | 4 / 4 | 6 / 6 | 3 / 3 | 4 / 4 | 0 | 12.1 | 0.00 |
