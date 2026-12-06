# Demonstration menu in the receiver, 100 Gb/s

- Receiver: 100.0 Gb/s, 47072 frames in 30.0 s, 0 incomplete frames, 0 pool drops.
- Menu: 6 named statistics, 99 scan bins, 1 coincidences, 1 vetoes.
- Replay: the Python reference on the recorded features gives the run's 143 fires, 51 triggers and 247 tunings with 0 differences.
- Engine: both; GPU and host engines differed on 0 events; 0 event overflows.
- Per 16-frame bucket: reduction 2.110 ms, extra features and engine on the GPU 0.133 ms (p99 0.369); host side 0.053 ms, of which the host engine 0.014 ms.
- Handed over to decided: p50 3.94 ms, p99 4.32 ms.
- Triggers: 51 (2 periodic, 41 inside a hold-off); captures: 10, 3526 frames.
- Fires outside every change point: 1; triggers: 0.

| change point | frame | what changed | fires (frames after the change) | triggers and capture |
|---|---|---|---|---|
| mn_up_15pct start | 4000 | 636-660 eV x 1.15 | mn_l cusum + 127; mn_jump cusum + 207; scan: 5 bins in 636-660 eV, first 207 | first: mn_l (cusum) at 127; 7 in all; capture 0 holds 129 frames before it |
| mn_up_15pct end | 7000 | back to baseline | mn_l cusum - 143; mn_jump cusum - 239; scan: 2 bins in 636-648 eV, first 199 | first: mn_l (cusum) at 143; 4 in all; capture 1 holds 113 frames before it |
| o_down_25pct start | 10000 | 532-575 eV x 0.75 | scan: 11 bins in 528-576 eV, first 95 | first: core_540 (cusum) at 95; 11 in all; capture 2 holds 161 frames before it |
| o_down_25pct end | 13000 | back to baseline | scan: 11 bins in 528-576 eV, first 87 | first: core_552 (cusum) at 87; 11 in all; capture 3 holds 169 frames before it |
| mn_reduced start | 16000 | scene mn_reduced | mn_reduced cusum + 15; mn_l3_pos cusum - 55; mn_l3_pos level - 191; mn_wl cusum + 575; scan: 3 bins in 632-660 eV, first 79 | first: mn_reduced (cusum) at 15; 7 in all; capture 4 holds 241 frames before it |
| mn_reduced end | 19000 | back to baseline | mn_reduced cusum - 15; mn_l3_pos cusum + 47; mn_wl cusum - 367 (quiet); scan: 3 bins in 632-660 eV, first 71 | first: mn_reduced (cusum) at 15; 5 in all; capture 6 holds 241 frames before it |
| thicker start | 22000 | scene thicker | thickness cusum + 7 (veto); mn_l cusum + 207 (vetoed); scan: 58 bins in 404-800 eV, first 239 (vetoed) | none |
| thicker end | 27000 | back to baseline | thickness cusum - 3 (veto); mn_l cusum - 223 (vetoed); scan: 30 bins in 412-800 eV, first 151 (vetoed) | none |
| mn_ramp_12pct start | 31000 | 636-660 eV x 1.12, ramp over 8000 frames | mn_l drift + 5759; mn_jump cusum + 6207 | first: mn_l (drift) at 5759; 2 in all; no capture holds the change |
| mn_ramp_12pct end | 43000 | back to baseline | mn_l cusum - 223; mn_jump cusum - 487 | first: mn_l (cusum) at 223; 2 in all; capture 9 holds 160 frames before it |

- unattributed fire: frame 25215, core_440, cusum, up (vetoed)
