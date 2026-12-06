# Demonstration menu on a quiet stream, simulated at the spectrum level

- 2,000,000 frames with no change, seed 11; budget: one false alarm per 100,000 frames for the six named statistics together, and the same again for the whole scan.
- C++ engine against the Python reference: 0 differences.
- Fires: 43; triggers: 34 (expected 33.3: 13.3 from the four named statistics that trigger on their own, 20.0 from the scan).

| statistic | role | expected fires | fires | up | down |
|---|---|---|---|---|---|
| mn_l | triggers | 3.3 | 3 | 2 | 1 |
| mn_jump | triggers | 3.3 | 4 | 3 | 1 |
| mn_l3_pos | triggers | 3.3 | 6 | 5 | 1 |
| mn_wl | coincidence member only | 3.3 | 7 | 5 | 2 |
| mn_reduced | triggers | 3.3 | 4 | 0 | 4 |
| thickness | veto only | 3.3 | 2 | 1 | 1 |
| scan (99 bins) | triggers | 20.0 | 17 | 14 | 3 |
| six named together | | 20.0 | 26 | 16 | 10 |

Expected numbers ignore the frames each statistic spends relearning after a fire.
