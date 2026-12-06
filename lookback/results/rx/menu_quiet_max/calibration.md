# Quiet receiver run at the maximum rate, full menu

- 1,053,680 quiet frames; 6 named statistics share one budget, 99 scan bins share the same budget again.
- Replayed by the host engine at each budget. Expected fires per group: frames / budget (95 % Poisson range in brackets).

| budget (frames per false alarm) | expected | named: fires (up / down) | ratio | scan: fires (up / down) | ratio |
|---|---|---|---|---|---|
| 10,000 | 105.4 [86-126] | 130 (59 / 71) | 1.23 | 103 (60 / 43) | 0.98 |
| 30,000 | 35.1 [24-47] | 48 (21 / 27) | 1.37 | 30 (20 / 10) | 0.85 |
| 100,000 | 10.5 [5-17] | 14 (5 / 9) | 1.33 | 6 (4 / 2) | 0.57 |
| 300,000 | 3.5 [0-8] | 5 (1 / 4) | 1.42 | 3 (1 / 2) | 0.85 |

Named statistics, fires up / down at each budget:

| budget | mn_l | mn_jump | mn_l3_pos | mn_wl | mn_reduced | thickness |
|---|---|---|---|---|---|---|
| 10,000 | 8 / 14 | 10 / 9 | 8 / 14 | 12 / 9 | 11 / 13 | 10 / 12 |
| 30,000 | 3 / 7 | 4 / 1 | 1 / 5 | 6 / 2 | 4 / 6 | 3 / 6 |
| 100,000 | 1 / 2 | 1 / 0 | 0 / 4 | 2 / 0 | 0 / 2 | 1 / 1 |
| 300,000 | 0 / 0 | 0 / 0 | 0 / 2 | 1 / 0 | 0 / 1 | 0 / 1 |
