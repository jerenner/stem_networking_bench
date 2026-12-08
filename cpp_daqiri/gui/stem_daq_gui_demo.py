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


class DemoImageView(base.DetectorImageView):
    """Demo viewer: opens on the whole image (rows x columns) and cannot be zoomed/panned beyond the image's full size."""

    def __init__(self):
        super().__init__()
        self._limit_view((480, 3264))   # limits + full-image view already before the first image arrives (no data yet)

    def _limit_view(self, shape):
        if shape == self.limited_shape:
            return
        self.limited_shape = shape
        rows, cols = shape[0], shape[1]
        vb = self.getViewBox()
        vb.setLimits(xMin=0, xMax=cols, maxXRange=cols, yMin=0, yMax=rows, maxYRange=rows)
        vb.setRange(xRange=(0, cols), yRange=(0, rows), padding=0)   # initial view (and after a size change) = full image

    def set_image(self, image, levels, auto_range):
        super().set_image(image, levels, False)
        if auto_range:
            rows, cols = image.shape[0], image.shape[1]
            self.getViewBox().setRange(xRange=(0, cols), yRange=(0, rows), padding=0)


base.DetectorImageView = DemoImageView   # MainWindow builds its viewers from the module-level name


class DemoWindow(base.MainWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle(self.windowTitle() + "  -  TOP-HALF DEMO VIEW (480 rows, master only)")


base.MainWindow = DemoWindow

if __name__ == "__main__":
    base.main()
