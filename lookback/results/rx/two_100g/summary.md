# Two watched windows: Mn L2,3 and O K (10 % change each), 100 Gb/s, one RTX 5060 Ti

Receiver: 47072 frames in 30.0 s, 100.0 Gb/s (1569 frames/s of 1024x3840), incomplete 0, pool drops 0, max lag 3.811 ms.
Recorder: ring 64 x 16 frames (8.1 GB), look-back 896 frames (571 ms); bucket handed over -> decided p50 3.74 ms, p99 4.00 ms, max 4.28 ms; GPU reduction p50 2.11 ms/bucket; producer waits max 0.003 ms.
Captures: 6 (2357 frames, 18.5 GB written), staging waits 0.
Replay: the Python reference engine on the dumped projections fires on the same frames (6 vs 6 triggers).
Trigger: mn_l_fraction (10 % change), o_k_fraction (10 % change); learning 1024 frames at start, 1024 after each trigger (+16 settle); false-alarm budget one per 1e+07 frames -> 0.004 expected in this run, 0 seen.

| event | step | change of the watched statistics | expected delay (frames) | trigger | delay (frames / ms) | onset error (frames) | captured |
|---|---|---|---|---|---|---|---|
| mn_up_15pct | entry | mn_l +15.0 %, o_k -0.0 % | 106 | 4119 (mn_l) | 119 / 76 | +16 | yes |
| mn_up_15pct | exit | mn_l -13.0 %, o_k +0.0 % | 99 | 7119 (mn_l) | 119 / 76 | -32 | yes |
| o_down_15pct | entry | mn_l +0.0 %, o_k -15.0 % | 80 | 13119 (o_k) | 119 / 76 | -8 | yes |
| o_down_15pct | exit | mn_l -0.0 %, o_k +17.6 % | 72 | 16071 (o_k) | 71 / 45 | +0 | yes |
| mn_up_5pct | entry | mn_l +5.0 %, o_k -0.0 % | 1328 | missed |  |  | no |
| mn_up_5pct | exit | mn_l -4.7 %, o_k +0.0 % | - | - (entry missed) |  |  | no |
| mn_down_10pct | entry | mn_l -10.0 %, o_k +0.0 % | 163 | 31111 (mn_l) | 111 / 71 | +0 | yes |
| mn_down_10pct | exit | mn_l +11.1 %, o_k -0.0 % | 186 | 34239 (mn_l) | 239 / 152 | -32 | yes |
