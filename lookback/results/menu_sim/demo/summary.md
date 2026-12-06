# Demonstration menu, simulated at the spectrum level

- Menu: 6 named statistics, 99 scan bins, 1 coincidences, 1 vetoes.
- Replay: the Python reference on the recorded features gives the run's 123 fires, 54 triggers and 227 tunings with 0 differences.
- Triggers: 54 (2 periodic, 44 inside a hold-off); captures: 10, 3399 frames.
- Fires outside every change point: 0; triggers: 0.

| change point | frame | what changed | fires (frames after the change) | triggers and capture |
|---|---|---|---|---|
| mn_up_15pct start | 4000 | 636-660 eV x 1.15 | mn_l cusum + 103; mn_jump cusum + 159; scan: 5 bins in 636-660 eV, first 207 | first: mn_l (cusum) at 103; 7 in all; capture 0 holds 153 frames before it |
| mn_up_15pct end | 7000 | back to baseline | mn_l cusum - 63; mn_jump cusum - 263; scan: 5 bins in 636-660 eV, first 215 | first: mn_l (cusum) at 63; 7 in all; capture 1 holds 193 frames before it |
| o_down_25pct start | 10000 | 532-575 eV x 0.75 | scan: 11 bins in 528-576 eV, first 79 | first: core_544 (cusum) at 79; 11 in all; capture 2 holds 177 frames before it |
| o_down_25pct end | 13000 | back to baseline | scan: 11 bins in 528-576 eV, first 135 | first: core_536 (cusum) at 135; 11 in all; capture 3 holds 121 frames before it |
| mn_reduced start | 16000 | scene mn_reduced | mn_reduced cusum + 15; mn_l3_pos cusum - 55; mn_l3_pos level - 191; mn_wl cusum + 679; scan: 4 bins in 632-660 eV, first 95 | first: mn_reduced (cusum) at 15; 8 in all; capture 4 holds 241 frames before it |
| mn_reduced end | 19000 | back to baseline | mn_reduced cusum - 15; mn_l3_pos cusum + 87; mn_wl cusum - 735 (quiet); scan: 3 bins in 632-660 eV, first 167 | first: mn_reduced (cusum) at 15; 5 in all; capture 6 holds 241 frames before it |
| thicker start | 22000 | scene thicker | thickness cusum + 0 (veto); mn_l cusum + 183 (vetoed); scan: 51 bins in 412-800 eV, first 191 (vetoed) | none |
| thicker end | 27000 | back to baseline | thickness cusum - 0 (veto); mn_l cusum - 207 (vetoed); scan: 15 bins in 472-800 eV, first 135 (vetoed) | none |
| mn_ramp_12pct start | 31000 | 636-660 eV x 1.12, ramp over 8000 frames | mn_l drift + 5471 | first: mn_l (drift) at 5471; 1 in all; no capture holds the change |
| mn_ramp_12pct end | 43000 | back to baseline | mn_l cusum - 207; mn_jump cusum - 567 | first: mn_l (cusum) at 207; 2 in all; capture 9 holds 49 frames before it |

