# measured_chip_a: trigger menu on measured bursts

- 1230 measured frames from 10 bursts (top detector half): 972 electrons per frame in the ZLP lane and 323 in the core-loss columns.
- Per frame, 3666 samples had a JESD alignment character undone; 55 hot pixels masked; X-ray veto in 1189 frames.
- Quiet pool: 1230 frames of captures [150, 151, 152, 153, 154, 155, 156, 157, 158, 159]; menu `measured_chip_a.json`: 5 named statistics and 43 scan bins.

## The lane as an analog sum (the reduction as built)

| | lane sum per frame (electrons) | its noise per frame | Poisson expectation |
|---|---|---|---|
| analog sum of all lane pixels | 969 | 646 | 31 |
| lane pixels above 10 ADU | 972 | 45 | 31 |

## Noise of each statistic against the Poisson prediction

| statistic | kind | frames per sample | counts per sample | Poisson sigma | measured sigma | ratio | if counted: ratio to Poisson | if counted: sigma against the sum | 16-frame variance ratio | burst-to-burst scatter / expected |
|---|---|---|---|---|---|---|---|---|---|---|
| zlp_pos | centroid | 16 | 6402 | 0.0305 eV | 0.0804 eV | 2.64 | 2.43 | 0.91 | 6.51 ± 0.18 | 16.5 |
| thickness | ratio | 16 | 7209 | 1.74 % | 2.27 % | 1.30 | 1.05 | 0.79 | 1.21 ± 0.18 | 2.0 |
| edge | fraction | 32 | 3245 | 1.68 % | 2.40 % | 1.42 | 1.03 | 0.65 | 0.96 ± 0.18 | 0.7 |
| edge_jump | ratio | 64 | 6490 | 2.55 % | 3.62 % | 1.42 | 1.02 | 0.64 | 1.50 ± 0.18 | 1.1 |
| tail | fraction | 64 | 3199 | 1.73 % | 3.28 % | 1.89 | 1.28 | 0.82 | 1.17 ± 0.18 | 0.8 |

Scan (43 bins, 128-frame samples, 70 to 6645 counts per sample): measured / Poisson 1.46 to 2.30, median 2.05; burst-to-burst scatter / expected median 0.9, largest 1.5.
If electrons were counted: measured / Poisson 1.01 to 1.53, median 1.15; sigma against the sum, median 0.73.

## False alarms against the budget

2,000,000 quiet frames per sequence; CUSUM fires (up / down), and their ratio to the budget.

**named**

| budget (frames per false alarm) | expected | poisson | shuffled | motion |
|---|---|---|---|---|
| 10,000 | 160.0 | 62 (44 / 18) = 0.39x | 171 (100 / 71) = 1.07x | 165 (97 / 68) = 1.03x |
| 30,000 | 53.3 | 31 (22 / 9) = 0.58x | 84 (50 / 34) = 1.57x | 75 (42 / 33) = 1.41x |
| 100,000 | 16.0 | 15 (12 / 3) = 0.94x | 28 (15 / 13) = 1.75x | 30 (16 / 14) = 1.88x |
| 300,000 | 5.3 | 7 (6 / 1) = 1.31x | 8 (5 / 3) = 1.50x | 11 (4 / 7) = 2.06x |

**scan**

| budget (frames per false alarm) | expected | poisson | shuffled | motion |
|---|---|---|---|---|
| 10,000 | 200.0 | 228 (112 / 116) = 1.14x | 247 (163 / 84) = 1.24x | 251 (165 / 86) = 1.25x |
| 30,000 | 66.7 | 84 (42 / 42) = 1.26x | 91 (66 / 25) = 1.36x | 75 (51 / 24) = 1.12x |
| 100,000 | 20.0 | 23 (12 / 11) = 1.15x | 32 (25 / 7) = 1.60x | 20 (14 / 6) = 1.00x |
| 300,000 | 6.7 | 6 (2 / 4) = 0.90x | 10 (8 / 2) = 1.50x | 8 (7 / 1) = 1.20x |

**instrument**

| budget (frames per false alarm) | expected | poisson | shuffled | motion |
|---|---|---|---|---|
| 10,000 | 40.0 | 0 (0 / 0) = 0.00x | 16 (16 / 0) = 0.40x | 0 (0 / 0) = 0.00x |
| 30,000 | 13.3 | 0 (0 / 0) = 0.00x | 7 (7 / 0) = 0.52x | 0 (0 / 0) = 0.00x |
| 100,000 | 4.0 | 0 (0 / 0) = 0.00x | 1 (1 / 0) = 0.25x | 0 (0 / 0) = 0.00x |
| 300,000 | 1.3 | 0 (0 / 0) = 0.00x | 1 (1 / 0) = 0.75x | 0 (0 / 0) = 0.00x |

- Zero-loss motion fitted per burst at 0.006554 cycles per frame: amplitude 0.148 eV (per burst 0.114 to 0.177); per-frame position scatter 0.325 eV, 0.156 eV with the fit removed.

## Changes made of real electrons

Frames drawn at random from the quiet pool. Inside an event, the window gains the electrons of k row classes of another measured frame, or loses k of its own (5 % per class).

| change | edge | caught | first to fire | delay, median (range), frames | ms | predicted for that change | capture reaches back to the change | frames from capture start to trigger, median (largest) |
|---|---|---|---|---|---|---|---|---|
| edge_up: 100-160 eV x 1.1 | start | 8 of 8 | edge (8) | 95 (63-127) | 10 | edge: 68 | 7 of 8 | 256 (256) |
| edge_up: 100-160 eV x 1.1 | end | 8 of 8 | edge (8) | 63 (63-95) | 7 | edge: 68 | 8 of 8 | 256 (256) |
| edge_down: 100-160 eV x 0.9 | start | 8 of 8 | edge (8) | 95 (63-95) | 10 | edge: 62 | 8 of 8 | 256 (256) |
| edge_down: 100-160 eV x 0.9 | end | 8 of 8 | edge (8) | 63 (63-95) | 7 | edge: 62 | 8 of 8 | 256 (256) |
| plasmon_up: 8-60 eV x 1.1 | start | 8 of 8 | thickness (8) | 31 (15-47) | 3 | thickness: 31 | 8 of 8 | 256 (256) |
| plasmon_up: 8-60 eV x 1.1 | end | 8 of 8 | thickness (8) | 31 (15-47) | 3 | thickness: 32 | 8 of 8 | 256 (256) |
| tail_800_1000_up: 800-1000 eV x 1.25 | start | 8 of 8 | scan (8) | 607 (415-735) | 66 | loss_900: 808 | 6 of 8 | 607 (799) |
| tail_800_1000_up: 800-1000 eV x 1.25 | end | 8 of 8 | scan (8) | 575 (447-767) | 63 | loss_900: 815 | 5 of 8 | 607 (799) |
| tail_1500_1700_down: 1500-1700 eV x 0.75 | start | 8 of 8 | scan (8) | 1567 (735-2911) | 171 | loss_1600: 1583 | 6 of 8 | 1631 (3615) |
| tail_1500_1700_down: 1500-1700 eV x 0.75 | end | 8 of 8 | scan (8) | 1663 (639-2303) | 182 | loss_1600: 1591 | 6 of 8 | 1695 (2207) |

- 1,620,000 frames, 184 fires, 184 triggers, 83 captures; fires not within 15,000 frames after a change: [{'frame': 1217919, 'statistic': 'loss_1650', 'rule': 'cusum', 'direction': 1}].
