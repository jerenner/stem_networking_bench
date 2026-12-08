# DoEELS site changes (LBNL, 2026-10-29 .. 2026-12-08)

This branch is the code that runs the DoEELS camera at the installation site (HTG-940
"TLBBTC" firmware, master board only since 2026-11-08, receiver on igx-daq2).
It starts from `jerenner/stem_networking_bench` at **e9eed50** (2026-10-30) and adds
~100 commits. Josh's later commits 50f8704, 83eab8f, b6fd1eb (instrument emulator
docs, triggered look-back recorder) are **not merged**; a trial merge conflicts only
in `cpp_daqiri/gui/stem_daq_gui.py` (the receiver files merge textually, but the
result has not been built or tested).

Each item below names the main files; `git log --reverse e9eed50..` has the detail.
"Deployed" means running at the site; "untested" means written and unit-tested
offline only.

## Receiver (`cpp_daqiri/rx`, `common`) - deployed as image `stem_daqiri:nofilter` on igx-daq2 (2026-12-08)

| Feature | Files | Status |
|---|---|---|
| Cumulative product: float64 GPU running sum of the per-bucket sums, image part `cumulative` + `accumulation{epoch,buckets,frames,effective_frames,stage}` metadata, runtime restart | rx/stem_rx_main.cpp, rx/stem_aux_output.* (paths under cpp_daqiri/) | deployed 11-05 |
| BLR window fix: baseline used rows 0..29 / 994..1023, which include the pattern and meta rows; now rows 2..31 / 992..1021 (`processor.blr_edge_skip_rows`, default 2) | common/stem_kernels.cu, tests/test_sample_kernels.py | deployed 11-11 |
| Burst numbering: persisted `{capture}` counter shared by all receivers of a process, never overwrites (`H5F_ACC_EXCL`, `_dupN`), `next_capture_number` in state, `capture_index_base` on arm | rx/stem_capture_counter.h, tests/test_capture_counter.cpp | deployed 11-11; cross-host untested |
| Sensor remap in the tile gather (site map `10c-site1-H5`, LBNL map `10c`, `none`): column LUT + per-column vertical flip, mask files remapped at load, `sensor_remap{name,enabled,hash}` in state, burst attrs and thinned metadata | common/stem_sensor_remap.h, configs/sensor_remaps.json, cpp_daqiri/scripts/make_receiver_remap.py | deployed 11-12 |
| Float mode (`processor.always_float`, `burst_writer.any_stage`): dark and BLR always available, runtime `set_runtime {"processor": {subtract_dark_frame, apply_blr_correction, dark_frame_path}}`, burst file dtype chosen per capture (int16 raw stages, float32 others), `processing_state` attr | rx/stem_rx_main.cpp, rx/stem_aux_output.* | deployed 11-12 |
| Dark metadata check: refuses a runtime dark whose `dark_meta_json.sensor_remap` differs from the active map unless `"force": true` | rx/stem_rx_main.cpp | deployed 11-12 |

## Supervisor (`cpp_daqiri/supervisor`) - deployed

- `RestartGuard`: snapshot of each child config, promoted to "last good" after 20 s; a child
  that dies early is restarted with the last good config; `state.supervisor.restart_guard`.
- Saved settings: last good config persisted to `STEM_DAQIRI_LAST_GOOD_CONFIG`
  (`/data/.runtime_state.yaml` at the site) and restored over the base YAML at container start
  (not when the base YAML is newer, a fresh marker exists, or `FRESH` is set).
- Builds and tests on macOS without CUDA (`tests/supervisor_e2e/`, 11 scenarios).

## Qt GUI (`cpp_daqiri/gui`) - deployed on the site PC

- FPGA boards tab: slow control over SSH, Full bring-up (NetBooter power cycle optional,
  ADC resync, auto mask, receiver tile sync, Align frames, Take dark afterwards),
  Master-only mode, status badges.
- Camera control through the instrument service (power up/down, ADC resync, abort).
- ZLP gain (2026-12-07, deployed 2026-12-08): power-up now ends with `dsh gain 0 0 0 0 0 0` (HIGH, the legacy
  setup_doeels_script.sh operating point; before this the python power-up sent no gain). New instrument operation
  `camera.set_gain {"words": [6 x 0..0xFFFFFFFF]}` (the only operation with a parameter, checked by the service),
  state `camera.zlp_gain` = last words SENT (the camera is not read back). Controls in the Qt Camera tab and the
  DM palette (HIGH / LOW / six custom words); no ADC resync after Apply. Default via YAML
  `instrument.doeels.settings.zlp_gain_words`. Shared helpers in `scripts/zlp_gain.py`.
  Take dark (Qt and DM) stores the gain last sent in `dark_meta.context.zlp_gain`; `receiver_ops.dark_mismatches`
  warns when the gain last sent differs from the dark's (no warning when either side is unknown).
- ADC offsets (2026-12-08): the camera head has FIVE ADC cards. The power-up now sets cards 1-4 to 1.150 V
  (`adc offs <card> <dev 1-6> 1.150 1.150`; card 4 was 1.200 V from the legacy CameraHead.cxx) and card 5 to
  1.300 V (`adc offs 5 all 1.300 1.300`). Card 5 was previously left at start.sh's 0.57 V, which pinned the ZLP
  pixels at -2048 in the raw data. YAML override `instrument.doeels.settings.adc_offset_card` needs 5 values.
- Known camera-head firmware limit (2026-12-08): the ZLP gain applies only to the BOTTOM half of the sensor; the
  top half (mostly read by the master HTG board) is always clocked at HIGH gain, whatever is chosen. The 192 ZLP
  columns are semi-columns (top and bottom) and the camera software/firmware sets only one half.
- Take dark (timestamped archive + `index.jsonl`), Load archived dark, dark mismatch warnings.
- Acquisition modes (`scripts/acquisition_modes.py`): raw bursts / processed bursts / live only /
  dark acquisition, one confirm dialog, chained runtime requests.
- Capture sets (`scripts/capture_set.py`): N bursts per stage with a JSON manifest.
- Cumulative tab, column profile + cumulative profile tabs, Save cumulative.
- Column maps (`gui/sensor_column_map.json`); ignored when the receiver remaps.
- Guards: refuses restart payloads the receiver would reject; restart-guard notices.
- Separate demo launcher `gui/stem_daq_gui_demo.py` (top half only, master-only operation).

## DigitalMicrograph extension (`cpp_daqiri/dm_ext`) - in progress, not deployed

Goal: everything the Qt GUI does, inside DM (native DM images; DM-script palette
`stem_dm_controls.s`; long multi-step jobs in an ops sidecar process running DM's own Python).
Done and checked in DM (Windows VM) against `gui/mock_stem_daq.py`: no double mapping with the
receiver remap, Acquisition mode tab, cumulative image + profiles, Dark tab. Committed but not yet
checked in DM: capture set + burst counter. Not ported yet: FPGA boards tab, Align, Apply-on-restart
tab, camera gain words. 93 tests: see `dm_ext/test_dm_*.py`. VM helpers in `dm_ext/vm/`.

## Other scripts

- `scripts/fpga/`: board slow control, coarse alignment, full bring-up, liveness logger.
- `scripts/align/find_pattern_rows.py`: fine alignment from the pattern rows (undoes the receiver remap).
- `scripts/netbooter.py`: NetBooter NP-02(B) AC switch client (outlet status string is reversed).
- `scripts/zlp_sweep/`, `site/maps/`: column-map measurements from ZLP line scans, receiver-frame maps.
- `site/`: site description files (`daq_111.json` = site network 192.168.111.0/24).
- `site/windows_tools/`: snapshot of the PC operator tools (see its README).

## Findings that matter for the receiver

- Single-pixel "dots" on RTL channels 3 and 7 were the ADS52J90 JESD character replacement
  (reg 0x49 = 0x1804 written by the camera's `sensor_adc_config.sh`) passing through the FPGA
  JESD receiver. Fixed in the firmware (`ENABLE_CHAR_REPLACE => 1`). The software workaround that
  was here from 2026-11-07 (a bad-pixel filter with stage `raw_filtered`, set_runtime
  `bad_pixel_filter`, mask files) has been removed from the receiver, GUIs, DM and scripts
  (2026-12-07; deployed 2026-12-08 after the char-replace firmware i2n gave 2-3 single-frame
  events per 128 frames on a beam-off raw burst, none on multiples of 128). A `bad_pixel_filter` block left in a YAML is ignored;
  `raw_filtered` is no longer a stage. Darks built from filtered bursts are flagged: take a new dark.
- Bursts written before 2026-12-08 on receiver 0 can start with a block of exactly 2^24 zero samples
  (32 MiB; under the sensor remap 2^24 + 32, so the block is defined in native order). None in the
  bursts taken on 2026-12-08 with the i2n firmware; cause not established.
- Receiver 1 loses ~3.5 % of every bucket at the Arista egress queue of its port (Et47/1); not a
  receiver bug, not fixed. Zero-filled tiles then enter the cumulative as -dark.
- The firmware 100G link stopped 21,836 s (6 h 04 min) after configuration; cause found in the
  firmware (periodic CMAC register write colliding with the status read sweep), fixed build pending.

## Not done / known open items

- Merge with Josh's commits after e9eed50 (see top).
- igx-daq (second IGX) still runs an older image; cross-host burst numbering untested.
- Two-board operation with the remap untested (slave HTG board is broken).
- Qt tests that need PySide6 (`gui/test_restart_tab.py`) were run only partially.
