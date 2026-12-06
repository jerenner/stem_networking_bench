# Mn L watch with the receiver corrections on (dark, mask, BLR, dynamic mask), 100 Gb/s, one RTX 5060 Ti

Receiver: 47072 frames in 30.0 s, 100.0 Gb/s (1569 frames/s of 1024x3840), incomplete 0, pool drops 0, max lag 9.998 ms.
Recorder: ring 64 x 16 frames (8.1 GB), look-back 896 frames (571 ms); bucket handed over -> decided p50 7.50 ms, p99 7.84 ms, max 8.18 ms; GPU reduction p50 5.85 ms/bucket; producer waits max 0.001 ms.
Captures: 4 (1587 frames, 12.5 GB written), staging waits 0.
Replay: the Python reference engine on the dumped projections fires on the same frames (4 vs 4 triggers).
Trigger: mn_l_fraction (10 % change); learning 1024 frames at start, 1024 after each trigger (+16 settle); false-alarm budget one per 1e+07 frames -> 0.004 expected in this run, 0 seen.

| event | step | change of the watched statistics | expected delay (frames) | trigger | delay (frames / ms) | onset error (frames) | captured |
|---|---|---|---|---|---|---|---|
| mn_up_15pct | entry | mn_l +15.0 % | 101 | 4103 | 103 / 66 | +16 | yes |
| mn_up_15pct | exit | mn_l -13.0 % | 97 | 7119 | 119 / 76 | -32 | yes |
| o_down_15pct | entry | mn_l +0.0 % | - | none (correct) |  |  | no |
| o_down_15pct | exit | mn_l -0.0 % | - | none (correct) |  |  | no |
| mn_up_5pct | entry | mn_l +5.0 % | 1208 | missed |  |  | no |
| mn_up_5pct | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| mn_down_10pct | entry | mn_l -10.0 % | 155 | 31103 | 103 / 66 | +0 | yes |
| mn_down_10pct | exit | mn_l +11.1 % | 176 | 34239 | 239 / 152 | -32 | yes |
