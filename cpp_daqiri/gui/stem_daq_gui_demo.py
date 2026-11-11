#!/usr/bin/env python3
"""STEM DAQ console, TOP-HALF DEMO VIEW (master HTG only). Separate launcher: stem_daq_gui.py itself is not changed.

Same GUI, same options (e.g. --site site/daq_111.json --max-render-hz 1), but every column-mapped image (single frame, 128-frame sum,
cumulative, profiles, saved cumulative) is shown as a continuous 480-row x 3264-column image: only the top imaging rows, with the
columns that the working master carries from the bottom half (row-flipped columns) shifted up by 480 rows into the top positions.
Start the receiver in master-only operation as usual (GUI 'Master only' box). Needs a column map selected (default 10c-site1-H5).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stem_daq_gui as base  # noqa: E402
from demo_top_half import top_half_view  # noqa: E402

_original_apply = base.apply_column_map


def apply_column_map_top_half(image, column_map):
    return top_half_view(_original_apply(image, column_map), column_map)


base.apply_column_map = apply_column_map_top_half   # every display path looks the function up in the module at call time


class DemoWindow(base.MainWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle(self.windowTitle() + "  -  TOP-HALF DEMO VIEW (480 rows, master only)")


base.MainWindow = DemoWindow

if __name__ == "__main__":
    base.main()
