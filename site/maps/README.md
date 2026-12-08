# Column maps of the DoEELS sensor (site 1)

GUI maps: `cpp_daqiri/gui/sensor_column_map.json` (display column -> receiver column, ZLP collapsed, 3264 wide).
Receiver-frame maps: `site/maps/sensor_column_map_<name>_receiver.json` (3840 columns, the four ZLP passes kept separate).

| name | what | status |
|---|---|---|
| 10c-site1 | 10c plus the site-1 fibre-patch rearrangement found from images | default of the receiver maps so far; wrong at the right end (see report) |
| 10c-site1-H1 | blocks 0/1 moved to the right end (flipped), rest shifted left by 512 | coarse order right |
| 10c-site1-H1b | H1 + 16-column flips in six 64-column units | |
| 10c-site1-H2 | **superseded** (cut a 128-column link) | do not use |
| 10c-site1-H3 | H1b + row flip of block 0 (2752-3007) = 180-degree rotation | row-flip links 448, 1216, 1984, 2752 |
| 10c-site1-H4 | H3 + individual flips of the eight 16-column groups of the link 1344-1471 | from the ZLP scans of 2026-11-09/10 |
| **10c-site1-H5** | H4 + corrected ZLP block (display 0-15 reversed, 4-column pieces of 64-95 reversed; same for the 4 passes) | **latest**; intense-ZLP scan of 2026-11-11, rms 1.8 columns vs the energy line |

GUI start-up default: `default_map` in `cpp_daqiri/gui/sensor_column_map.json` = 10c-site1-H5 (from 2026-11-11; fallback 10c if the entry is missing).
All provisional: columns the scans never crossed are unverified. Reports: `docs/reports/REPORT_zlp_sweep_map_20261109.pdf`.

## Applying a receiver-frame map to receiver data (ZLP not collapsed)
    python3 site/maps/apply_receiver_map.py stem_burst_rx0_5_raw.h5 mapped.npy --mean
    python3 site/maps/apply_receiver_map.py stem_burst_rx0_5_raw.h5 mapped.h5 --frames 0:32
    python3 site/maps/apply_receiver_map.py stem_burst_rx0_5_raw.h5 gui_like.tif --mean --collapse-zlp
    python3 site/maps/apply_receiver_map.py --selftest [--map site/maps/..._receiver.json]
Output columns 0..767 are the four ZLP passes of 192 (each permuted with the same ZLP permutation), columns 768..3839 the CORE
in display order. `--collapse-zlp` averages the passes: the GUI frame (3264 wide). `--selftest` checks the permutation and that
map + collapse equals the GUI's own logic. `verify_receiver_map.py` is the older check for the 10c-site1 map only.
