"""Top-half demo view of the column-mapped detector image (numpy only; used by stem_daq_gui_demo.py).

Situation: only the master HTG works, so the mapped 1024 x 3264 display image (rows 0-31 reference/BLR rows, 32-511 top imaging rows,
512-991 bottom imaging rows, 992-1023 reference rows) has the TOP half in most columns, but in the row-flipped ("V") columns
(display columns of five half-links: 4 x 128 CORE columns and 32 ZLP columns) the master carries the BOTTOM half, while the top half of
those columns is empty (it belongs to the dead slave).

Demo view = 480 rows x 3264 columns: the top imaging rows (32-511) with the V columns taken from the bottom imaging rows (512-991)
shifted up by 480 rows (bottom row 512 -> view row 0 = display row 32, bottom row 991 -> view row 479 = display row 511).
No marking of the translated columns. Reference/BLR/pattern/meta rows are dropped.
"""
from __future__ import annotations

import numpy as np

ROWS_FULL = 1024
TOP = slice(32, 512)       # top imaging rows of the display image
BOTTOM = slice(512, 992)   # bottom imaging rows
SHIFT = 480


def top_half_view(mapped: np.ndarray, column_map: dict) -> np.ndarray:
    """mapped: display image returned by apply_column_map (1024 rows); column_map: the GUI map entry (its row_ops['V'] lists the row-flipped
    display columns). Returns the 480-row demo view; anything that is not a 1024-row image is returned unchanged."""
    if mapped.ndim != 2 or mapped.shape[0] != ROWS_FULL:
        return mapped
    view = np.array(mapped[TOP])                      # copy: (480, width)
    v = column_map.get("row_ops", {}).get("V")
    if v is None:
        v = column_map.get("flipped_columns")  # receiver-remapped frames: flips are already applied, the list only drives this view
    if v is not None and len(v):
        v = np.asarray(v, dtype=int)
        view[:, v] = mapped[BOTTOM][:, v]             # the genuine bottom half of those columns, shifted up by 480 rows
    return view
