# Repeated Mn L steps of 5, 7.5, 10 and 20 %, each after 9,000 quiet frames, maximum rate, one RTX 5060 Ti

Receiver: 1025216 frames in 300.0 s, 217.8 Gb/s (3417 frames/s of 1024x3840), incomplete 0, pool drops 0, max lag 0.0 ms.
Recorder: ring 64 x 16 frames (8.1 GB), look-back 896 frames (262 ms); bucket handed over -> decided p50 5.83 ms, p99 6.07 ms, max 13.19 ms; GPU reduction p50 4.13 ms/bucket; producer waits max 1.252 ms.
Captures: 138 (60423 frames, 0.0 GB written), staging waits 0.
Replay: the Python reference engine on the dumped projections fires on the same frames (138 vs 138 triggers).
Trigger: mn_l_fraction (10 % change); learning 1024 frames at start, 1024 after each trigger (+16 settle); false-alarm budget one per 1e+07 frames -> 0.088 expected in this run, 1 seen.

| event | step | change of the watched statistics | expected delay (frames) | trigger | delay (frames / ms) | onset error (frames) | captured |
|---|---|---|---|---|---|---|---|
| up5#0 | entry | mn_l +5.0 % | 1664 | 4511 | 1511 / 442 | +312 | no |
| up5#0 | exit | mn_l -4.7 % | 1342 | 6543 | 543 / 159 | +384 | no |
| up7.5#0 | entry | mn_l +7.5 % | 379 | 15159 | 159 / 47 | +8 | yes |
| up7.5#0 | exit | mn_l -7.0 % | 406 | 18215 | 215 / 63 | +0 | yes |
| up10#0 | entry | mn_l +10.0 % | 208 | 27167 | 167 / 49 | -8 | yes |
| up10#0 | exit | mn_l -9.1 % | 156 | 30191 | 191 / 56 | +0 | yes |
| up20#0 | entry | mn_l +19.9 % | 65 | 39047 | 47 / 14 | +0 | yes |
| up20#0 | exit | mn_l -16.6 % | 68 | 42047 | 47 / 14 | +0 | yes |
| up5#1 | entry | mn_l +5.0 % | 1595 | missed |  |  | no |
| up5#1 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#1 | entry | mn_l +7.5 % | 387 | 63319 | 319 / 93 | -8 | yes |
| up7.5#1 | exit | mn_l -7.0 % | 366 | 66815 | 815 / 238 | +544 | no |
| up10#1 | entry | mn_l +10.0 % | 162 | 75191 | 191 / 56 | +48 | yes |
| up10#1 | exit | mn_l -9.1 % | 205 | 78151 | 151 / 44 | -64 | yes |
| up20#1 | entry | mn_l +19.9 % | 60 | 87087 | 87 / 25 | +8 | yes |
| up20#1 | exit | mn_l -16.6 % | 59 | 90111 | 111 / 32 | -8 | yes |
| up5#2 | entry | mn_l +5.0 % | 1331 | 99311 | 311 / 91 | +48 | no |
| up5#2 | exit | mn_l -4.7 % | 1719 | missed |  |  | no |
| up7.5#2 | entry | mn_l +7.5 % | 325 | 112327 | 1327 / 388 | +824 | no |
| up7.5#2 | exit | mn_l -7.0 % | 339 | 114183 | 183 / 54 | -8 | yes |
| up10#2 | entry | mn_l +10.0 % | 158 | 123263 | 263 / 77 | +0 | yes |
| up10#2 | exit | mn_l -9.1 % | 209 | 126319 | 319 / 93 | +0 | yes |
| up20#2 | entry | mn_l +19.9 % | 67 | 135071 | 71 / 21 | +0 | yes |
| up20#2 | exit | mn_l -16.6 % | 61 | 138055 | 55 / 16 | -32 | yes |
| up5#3 | entry | mn_l +5.0 % | 1512 | missed |  |  | no |
| up5#3 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#3 | entry | mn_l +7.5 % | 366 | 159431 | 431 / 126 | +0 | yes |
| up7.5#3 | exit | mn_l -7.0 % | 317 | 162239 | 239 / 70 | +56 | yes |
| up10#3 | entry | mn_l +10.0 % | 148 | 171359 | 359 / 105 | +112 | no |
| up10#3 | exit | mn_l -9.1 % | 197 | 174263 | 263 / 77 | +24 | yes |
| up20#3 | entry | mn_l +19.9 % | 75 | 183055 | 55 / 16 | -32 | yes |
| up20#3 | exit | mn_l -16.6 % | 65 | 186087 | 87 / 25 | +0 | yes |
| up5#4 | entry | mn_l +5.0 % | 1412 | missed |  |  | no |
| up5#4 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#4 | entry | mn_l +7.5 % | 340 | 207295 | 295 / 86 | -32 | yes |
| up7.5#4 | exit | mn_l -7.0 % | 393 | 210175 | 175 / 51 | +24 | yes |
| up10#4 | entry | mn_l +10.0 % | 159 | 219183 | 183 / 54 | +8 | yes |
| up10#4 | exit | mn_l -9.1 % | 217 | 222087 | 87 / 25 | -72 | yes |
| up20#4 | entry | mn_l +19.9 % | 56 | 231095 | 95 / 28 | +0 | yes |
| up20#4 | exit | mn_l -16.6 % | 62 | 234103 | 103 / 30 | +0 | yes |
| up5#5 | entry | mn_l +5.0 % | 1731 | 243455 | 455 / 133 | -8 | yes |
| up5#5 | exit | mn_l -4.7 % | 1569 | 246215 | 215 / 63 | +16 | yes |
| up7.5#5 | entry | mn_l +7.5 % | 335 | 255271 | 271 / 79 | +112 | no |
| up7.5#5 | exit | mn_l -7.0 % | 350 | 258959 | 959 / 281 | +112 | no |
| up10#5 | entry | mn_l +10.0 % | 210 | 267111 | 111 / 32 | -8 | yes |
| up10#5 | exit | mn_l -9.1 % | 207 | 270111 | 111 / 32 | +0 | yes |
| up20#5 | entry | mn_l +19.9 % | 63 | 279063 | 63 / 18 | -56 | yes |
| up20#5 | exit | mn_l -16.6 % | 59 | 282079 | 79 / 23 | +16 | yes |
| up5#6 | entry | mn_l +5.0 % | 1291 | missed |  |  | no |
| up5#6 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#6 | entry | mn_l +7.5 % | 309 | 303335 | 335 / 98 | +72 | no |
| up7.5#6 | exit | mn_l -7.0 % | 406 | 306535 | 535 / 157 | +0 | yes |
| up10#6 | entry | mn_l +10.0 % | 209 | 315199 | 199 / 58 | -216 | yes |
| up10#6 | exit | mn_l -9.1 % | 201 | 318103 | 103 / 30 | -8 | yes |
| up20#6 | entry | mn_l +19.9 % | 57 | 327063 | 63 / 18 | -8 | yes |
| up20#6 | exit | mn_l -16.6 % | 60 | 330063 | 63 / 18 | +0 | yes |
| up5#7 | entry | mn_l +5.0 % | 1239 | 339399 | 399 / 117 | +224 | no |
| up5#7 | exit | mn_l -4.7 % | 1407 | missed |  |  | no |
| up7.5#7 | entry | mn_l +7.5 % | 261 | 351871 | 871 / 255 | +760 | no |
| up7.5#7 | exit | mn_l -7.0 % | 407 | 354231 | 231 / 68 | +56 | yes |
| up10#7 | entry | mn_l +10.0 % | 161 | 363111 | 111 / 32 | -24 | yes |
| up10#7 | exit | mn_l -9.1 % | 179 | 366191 | 191 / 56 | -8 | yes |
| up20#7 | entry | mn_l +19.9 % | 73 | 375055 | 55 / 16 | +0 | yes |
| up20#7 | exit | mn_l -16.6 % | 77 | 378063 | 63 / 18 | +0 | yes |
| up5#8 | entry | mn_l +5.0 % | 1727 | missed |  |  | no |
| up5#8 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#8 | entry | mn_l +7.5 % | 422 | 399255 | 255 / 75 | -8 | yes |
| up7.5#8 | exit | mn_l -7.0 % | 395 | 402255 | 255 / 75 | +16 | yes |
| up10#8 | entry | mn_l +10.0 % | 198 | 411167 | 167 / 49 | +0 | yes |
| up10#8 | exit | mn_l -9.1 % | 184 | 414367 | 367 / 107 | +104 | no |
| up20#8 | entry | mn_l +19.9 % | 55 | 423103 | 103 / 30 | -16 | yes |
| up20#8 | exit | mn_l -16.6 % | 72 | 426103 | 103 / 30 | +0 | yes |
| up5#9 | entry | mn_l +5.0 % | 1683 | missed |  |  | no |
| up5#9 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#9 | entry | mn_l +7.5 % | 410 | 447399 | 399 / 117 | -64 | yes |
| up7.5#9 | exit | mn_l -7.0 % | 297 | 450447 | 447 / 131 | -32 | yes |
| up10#9 | entry | mn_l +10.0 % | 168 | 459167 | 167 / 49 | +0 | yes |
| up10#9 | exit | mn_l -9.1 % | 212 | 462111 | 111 / 32 | +0 | yes |
| up20#9 | entry | mn_l +19.9 % | 56 | 471087 | 87 / 25 | +0 | yes |
| up20#9 | exit | mn_l -16.6 % | 77 | 474071 | 71 / 21 | -48 | yes |
| up5#10 | entry | mn_l +5.0 % | 1516 | missed |  |  | no |
| up5#10 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#10 | entry | mn_l +7.5 % | 367 | 495279 | 279 / 82 | -8 | yes |
| up7.5#10 | exit | mn_l -7.0 % | 462 | 498271 | 271 / 79 | +16 | yes |
| up10#10 | entry | mn_l +10.0 % | 193 | 507351 | 351 / 103 | +0 | yes |
| up10#10 | exit | mn_l -9.1 % | 207 | 510311 | 311 / 91 | -16 | yes |
| up20#10 | entry | mn_l +19.9 % | 71 | 519055 | 55 / 16 | +0 | yes |
| up20#10 | exit | mn_l -16.6 % | 59 | 522071 | 71 / 21 | +0 | yes |
| up5#11 | entry | mn_l +5.0 % | 1535 | missed |  |  | no |
| up5#11 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#11 | entry | mn_l +7.5 % | 372 | 543367 | 367 / 107 | +48 | no |
| up7.5#11 | exit | mn_l -7.0 % | 443 | 546431 | 431 / 126 | +0 | yes |
| up10#11 | entry | mn_l +10.0 % | 186 | 555151 | 151 / 44 | +0 | yes |
| up10#11 | exit | mn_l -9.1 % | 210 | 558143 | 143 / 42 | -8 | yes |
| up20#11 | entry | mn_l +19.9 % | 45 | 567047 | 47 / 14 | -16 | yes |
| up20#11 | exit | mn_l -16.6 % | 67 | 570071 | 71 / 21 | +0 | yes |
| up5#12 | entry | mn_l +5.0 % | 1624 | 579551 | 551 / 161 | +0 | yes |
| up5#12 | exit | mn_l -4.7 % | 1948 | 582247 | 247 / 72 | +32 | yes |
| up7.5#12 | entry | mn_l +7.5 % | 313 | 591215 | 215 / 63 | +88 | yes |
| up7.5#12 | exit | mn_l -7.0 % | 394 | 594207 | 207 / 61 | +0 | yes |
| up10#12 | entry | mn_l +10.0 % | 188 | 603343 | 343 / 100 | +16 | yes |
| up10#12 | exit | mn_l -9.1 % | 192 | 606103 | 103 / 30 | +0 | yes |
| up20#12 | entry | mn_l +19.9 % | 72 | 615055 | 55 / 16 | +0 | yes |
| up20#12 | exit | mn_l -16.6 % | 70 | 618063 | 63 / 18 | +0 | yes |
| up5#13 | entry | mn_l +5.0 % | 1374 | missed |  |  | no |
| up5#13 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#13 | entry | mn_l +7.5 % | 330 | 639343 | 343 / 100 | +128 | no |
| up7.5#13 | exit | mn_l -7.0 % | 394 | 643143 | 1143 / 334 | +56 | no |
| up10#13 | entry | mn_l +10.0 % | 179 | 651143 | 143 / 42 | -8 | yes |
| up10#13 | exit | mn_l -9.1 % | 199 | 654119 | 119 / 35 | -56 | yes |
| up20#13 | entry | mn_l +19.9 % | 65 | 663055 | 55 / 16 | +0 | yes |
| up20#13 | exit | mn_l -16.6 % | 70 | 666063 | 63 / 18 | -16 | yes |
| up5#14 | entry | mn_l +5.0 % | 1348 | missed |  |  | no |
| up5#14 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#14 | entry | mn_l +7.5 % | 324 | 687367 | 367 / 107 | -24 | yes |
| up7.5#14 | exit | mn_l -7.0 % | 364 | 690703 | 703 / 206 | +192 | no |
| up10#14 | entry | mn_l +10.0 % | 179 | 699159 | 159 / 47 | +24 | yes |
| up10#14 | exit | mn_l -9.1 % | 203 | 702119 | 119 / 35 | +8 | yes |
| up20#14 | entry | mn_l +19.9 % | 60 | 711055 | 55 / 16 | +0 | yes |
| up20#14 | exit | mn_l -16.6 % | 72 | 714079 | 79 / 23 | +0 | yes |
| up5#15 | entry | mn_l +5.0 % | 1393 | missed |  |  | no |
| up5#15 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#15 | entry | mn_l +7.5 % | 335 | 735247 | 247 / 72 | +96 | yes |
| up7.5#15 | exit | mn_l -7.0 % | 344 | missed |  |  | no |
| up10#15 | entry | mn_l +10.0 % | 153 | 747135 | 135 / 40 | +32 | yes |
| up10#15 | exit | mn_l -9.1 % | 160 | 750119 | 119 / 35 | -8 | yes |
| up20#15 | entry | mn_l +19.9 % | 57 | 759055 | 55 / 16 | +0 | yes |
| up20#15 | exit | mn_l -16.6 % | 82 | 762055 | 55 / 16 | +0 | yes |
| up5#16 | entry | mn_l +5.0 % | 1160 | missed |  |  | no |
| up5#16 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#16 | entry | mn_l +7.5 % | 276 | 783271 | 271 / 79 | +16 | yes |
| up7.5#16 | exit | mn_l -7.0 % | 444 | 786463 | 463 / 135 | +56 | no |
| up10#16 | entry | mn_l +10.0 % | 178 | 795327 | 327 / 96 | -8 | yes |
| up10#16 | exit | mn_l -9.1 % | 205 | 798167 | 167 / 49 | -8 | yes |
| up20#16 | entry | mn_l +19.9 % | 62 | 807087 | 87 / 25 | +0 | yes |
| up20#16 | exit | mn_l -16.6 % | 64 | 810055 | 55 / 16 | +0 | yes |
| up5#17 | entry | mn_l +5.0 % | 1502 | missed |  |  | no |
| up5#17 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#17 | entry | mn_l +7.5 % | 363 | 831135 | 135 / 40 | +8 | yes |
| up7.5#17 | exit | mn_l -7.0 % | 418 | 834223 | 223 / 65 | +64 | yes |
| up10#17 | entry | mn_l +10.0 % | 178 | 843207 | 207 / 61 | +0 | yes |
| up10#17 | exit | mn_l -9.1 % | 198 | 846103 | 103 / 30 | +16 | yes |
| up20#17 | entry | mn_l +19.9 % | 56 | 855071 | 71 / 21 | -8 | yes |
| up20#17 | exit | mn_l -16.6 % | 77 | 858095 | 95 / 28 | +0 | yes |
| up5#18 | entry | mn_l +5.0 % | 1050 | 867351 | 351 / 103 | +88 | no |
| up5#18 | exit | mn_l -4.7 % | 1534 | missed |  |  | no |
| up7.5#18 | entry | mn_l +7.5 % | 287 | 879463 | 463 / 135 | +288 | no |
| up7.5#18 | exit | mn_l -7.0 % | 415 | 882415 | 415 / 121 | +160 | no |
| up10#18 | entry | mn_l +10.0 % | 151 | 891143 | 143 / 42 | +32 | yes |
| up10#18 | exit | mn_l -9.1 % | 195 | 894343 | 343 / 100 | +0 | yes |
| up20#18 | entry | mn_l +19.9 % | 78 | 903063 | 63 / 18 | -24 | yes |
| up20#18 | exit | mn_l -16.6 % | 81 | 906063 | 63 / 18 | -80 | yes |
| up5#19 | entry | mn_l +5.0 % | 1283 | missed |  |  | no |
| up5#19 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#19 | entry | mn_l +7.5 % | 307 | 927383 | 383 / 112 | +224 | no |
| up7.5#19 | exit | mn_l -7.0 % | 427 | 930143 | 143 / 42 | +8 | yes |
| up10#19 | entry | mn_l +10.0 % | 202 | 939311 | 311 / 91 | +32 | yes |
| up10#19 | exit | mn_l -9.1 % | 153 | 942159 | 159 / 47 | +8 | yes |
| up20#19 | entry | mn_l +19.9 % | 76 | 951039 | 39 / 11 | -8 | yes |
| up20#19 | exit | mn_l -16.6 % | 69 | 954063 | 63 / 18 | +0 | yes |
| up5#20 | entry | mn_l +5.0 % | 1321 | missed |  |  | no |
| up5#20 | exit | mn_l -4.7 % | - | - (entry missed) |  |  | no |
| up7.5#20 | entry | mn_l +7.5 % | 317 | 975255 | 255 / 75 | +40 | yes |
| up7.5#20 | exit | mn_l -7.0 % | 379 | 979775 | 1775 / 519 | +1232 | no |
| up10#20 | entry | mn_l +10.0 % | 144 | 987199 | 199 / 58 | +0 | yes |
| up10#20 | exit | mn_l -9.1 % | 216 | 990111 | 111 / 32 | +16 | yes |
| up20#20 | entry | mn_l +19.9 % | 69 | 999071 | 71 / 21 | +0 | yes |
| up20#20 | exit | mn_l -16.6 % | 73 | 1002031 | 31 / 9 | -56 | yes |
| up5#21 | entry | mn_l +5.0 % | 1460 | 1012463 | 1463 / 428 | +936 | no |
| up5#21 | exit | mn_l -4.7 % | 1675 | 1014263 | 263 / 77 | +112 | no |
| up7.5#21 | entry | mn_l +7.5 % | 362 | 1023263 | 263 / 77 | +24 | yes |

False alarms: frame 43551 (mn_l_fraction, cusum, down, k 0.558, h 11.61).
