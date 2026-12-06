# measured_lmto: trigger menu on measured bursts

- 1226 measured frames from 10 bursts (top detector half): 9 electrons per frame in the ZLP lane and 173 in the core-loss columns.
- Per frame, 3680 samples had a JESD alignment character undone; 81 hot pixels masked; X-ray veto in 510 frames.
- Quiet pool: 734 frames of captures [5, 6, 7, 8, 9, 10]; menu `measured_lmto.json`: 5 named statistics and 36 scan bins.

## The lane as an analog sum (the reduction as built)

| | lane sum per frame (electrons) | its noise per frame | Poisson expectation |
|---|---|---|---|
| analog sum of all lane pixels | 2749 | 661 | 2 |
| lane pixels above 10 ADU | 4 | 3 | 2 |

## Noise of each statistic against the Poisson prediction

| statistic | kind | frames per sample | counts per sample | Poisson sigma | measured sigma | ratio | if counted: ratio to Poisson | if counted: sigma against the sum | 16-frame variance ratio | burst-to-burst scatter / expected |
|---|---|---|---|---|---|---|---|---|---|---|
| zlp_pos | centroid | 16 | 1620 | 0.0148 eV | 0.0587 eV | 3.97 | 3.97 | 1.00 | 6.21 ± 0.24 | 24.4 |
| lowloss | fraction | 16 | 777 | 3.10 % | 4.85 % | 1.57 | 1.06 | 0.66 | 0.59 ± 0.24 | 1.1 |
| thickness | ratio | 16 | 777 | 4.35 % | 6.74 % | 1.55 | 1.03 | 0.66 | 0.63 ± 0.24 | 1.5 |
| loss_60_150 | fraction | 64 | 1637 | 2.30 % | 3.56 % | 1.55 | 1.25 | 0.78 | 1.55 ± 0.24 | 1.1 |
| tail | fraction | 64 | 660 | 3.78 % | 6.18 % | 1.63 | 1.04 | 0.64 | 0.77 ± 0.24 | 0.8 |

Scan (36 bins, 128-frame samples, 32 to 1307 counts per sample): measured / Poisson 1.45 to 1.99, median 1.64; burst-to-burst scatter / expected median 0.9, largest 1.4.
If electrons were counted: measured / Poisson 0.96 to 1.39, median 1.05; sigma against the sum, median 0.65.

## False alarms against the budget

2,000,000 quiet frames per sequence; CUSUM fires (up / down), and their ratio to the budget.

**named**

| budget (frames per false alarm) | expected | poisson | shuffled | motion |
|---|---|---|---|---|
| 10,000 | 160.0 | 140 (70 / 70) = 0.88x | 159 (91 / 68) = 0.99x | 151 (81 / 70) = 0.94x |
| 30,000 | 53.3 | 60 (27 / 33) = 1.12x | 61 (30 / 31) = 1.14x | 59 (32 / 27) = 1.11x |
| 100,000 | 16.0 | 22 (9 / 13) = 1.38x | 20 (7 / 13) = 1.25x | 24 (12 / 12) = 1.50x |
| 300,000 | 5.3 | 7 (4 / 3) = 1.31x | 7 (4 / 3) = 1.31x | 5 (3 / 2) = 0.94x |

**scan**

| budget (frames per false alarm) | expected | poisson | shuffled | motion |
|---|---|---|---|---|
| 10,000 | 200.0 | 219 (112 / 107) = 1.09x | 326 (281 / 45) = 1.63x | 299 (249 / 50) = 1.50x |
| 30,000 | 66.7 | 79 (36 / 43) = 1.18x | 121 (103 / 18) = 1.81x | 91 (82 / 9) = 1.36x |
| 100,000 | 20.0 | 22 (9 / 13) = 1.10x | 34 (31 / 3) = 1.70x | 28 (26 / 2) = 1.40x |
| 300,000 | 6.7 | 9 (3 / 6) = 1.35x | 12 (11 / 1) = 1.80x | 11 (11 / 0) = 1.65x |

**instrument**

| budget (frames per false alarm) | expected | poisson | shuffled | motion |
|---|---|---|---|---|
| 10,000 | 40.0 | 0 (0 / 0) = 0.00x | 27 (8 / 19) = 0.68x | 0 (0 / 0) = 0.00x |
| 30,000 | 13.3 | 0 (0 / 0) = 0.00x | 13 (5 / 8) = 0.97x | 0 (0 / 0) = 0.00x |
| 100,000 | 4.0 | 0 (0 / 0) = 0.00x | 3 (1 / 2) = 0.75x | 0 (0 / 0) = 0.00x |
| 300,000 | 1.3 | 0 (0 / 0) = 0.00x | 1 (0 / 1) = 0.75x | 0 (0 / 0) = 0.00x |

- Zero-loss motion fitted per burst at 0.006554 cycles per frame: amplitude 0.080 eV (per burst 0.067 to 0.101); per-frame position scatter 0.234 eV, 0.081 eV with the fit removed.

## Changes made of real electrons

Frames drawn at random from the quiet pool. Inside an event, the window gains the electrons of k row classes of another measured frame, or loses k of its own (5 % per class).

| change | edge | caught | first to fire | delay, median (range), frames | ms | predicted for that change | capture reaches back to the change | frames from capture start to trigger, median (largest) |
|---|---|---|---|---|---|---|---|---|
| lowloss_up: 8-60 eV x 1.15 | start | 8 of 8 | lowloss (8) | 95 (79-175) | 10 | lowloss: 108 | 8 of 8 | 256 (256) |
| lowloss_up: 8-60 eV x 1.15 | end | 8 of 8 | lowloss (8) | 95 (47-143) | 10 | lowloss: 107 | 8 of 8 | 256 (256) |
| lowloss_down: 8-60 eV x 0.85 | start | 8 of 8 | lowloss (8) | 79 (47-111) | 9 | lowloss: 88 | 8 of 8 | 256 (256) |
| lowloss_down: 8-60 eV x 0.85 | end | 8 of 8 | lowloss (7), thickness (1) | 79 (63-143) | 9 | lowloss: 89 | 8 of 8 | 256 (256) |
| loss_250_300_up: 250-300 eV x 1.25 | start | 8 of 8 | scan (8) | 1823 (1119-3807) | 199 | loss_250: 1781 | 4 of 8 | 1823 (3999) |
| loss_250_300_up: 250-300 eV x 1.25 | end | 8 of 8 | scan (8) | 1919 (703-4799) | 210 | loss_250: 1792 | 4 of 8 | 1887 (5023) |
| loss_100_140_down: 100-140 eV x 0.75 | start | 8 of 8 | scan (8) | 287 (159-415) | 31 | loss_110: 317 | 8 of 8 | 287 (415) |
| loss_100_140_down: 100-140 eV x 0.75 | end | 8 of 8 | scan (8) | 255 (127-255) | 28 | loss_110: 317 | 8 of 8 | 287 (287) |

- 1,300,000 frames, 181 fires, 181 triggers, 69 captures; fires not within 15,000 frames after a change: [].

## A change between two bursts

Frames drawn at random from captures 5-10; every 20,000 frames the run switches to frames of captures 1-4 and back.

| change | edge | caught | first to fire | delay, median (range), frames | ms | predicted for that change | capture reaches back to the change | frames from capture start to trigger, median (largest) |
|---|---|---|---|---|---|---|---|---|
| captures 1-4: captures 1-4 | start | 10 of 10 | zlp_pos (10) | 15 (15-15) | 2 | zlp_pos: 6 | 10 of 10 | 256 (256) |
| captures 1-4: captures 1-4 | end | 10 of 10 | zlp_pos (10) | 15 (15-15) | 2 | zlp_pos: 6 | 10 of 10 | 256 (367) |

- 420,000 frames, 342 fires, 342 triggers, 42 captures; fires not within 20,000 frames after a change: [].
