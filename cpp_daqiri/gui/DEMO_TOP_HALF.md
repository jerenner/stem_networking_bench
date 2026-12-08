# Top-half demo view (branch claude/demo-top-half)

`stem_daq_gui_demo.py` is a separate launcher: `stem_daq_gui.py` is not modified, so the normal GUI never sees this branch.
Same options as the normal GUI (e.g. `--site site/daq_111.json --max-render-hz 1`); Windows: `run_gui_demo_tophalf.bat` (in mac_handoff windows_tools).

With only the master HTG working, the mapped display image (1024 rows) has the TOP half in most columns, but in the row-flipped ("V") columns
(four 128-column CORE half-links and 32 ZLP columns) the master carries the BOTTOM half, and the top half of those columns is empty.
The demo view shows 480 rows x 3264 columns: the top imaging rows (display rows 32-511; reference/BLR/pattern/meta rows dropped), with the V
columns taken from the bottom imaging rows (512-991) shifted UP by 480 rows. No marking of the translated columns.
Applies to every mapped image: single frame, 128-frame sum, cumulative, column profiles, saved cumulative. Needs a column map (default 10c-site1-H5).
Meaningful only in master-only operation (with both boards working the top half of the V columns is real data, which this view would replace).
Code: `demo_top_half.py` (numpy only), test `test_demo_top_half.py`.
