"""Top-half demo view: pixel-exact placement checked with a frame whose values encode their own receiver row and column (numpy only)."""
import importlib.util
import json
import os
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


demo = _load("demo_top_half", os.path.join(HERE, "demo_top_half.py"))
rcv = _load("apply_receiver_map", os.path.join(ROOT, "site", "maps", "apply_receiver_map.py"))
GUI = json.load(open(os.path.join(HERE, "sensor_column_map.json")))
NAME = GUI["default_map"]


def gui_map_entry():
    e = GUI[NAME]
    return {"columns": np.array(e["columns"]), "row_ops": {"V": np.array(e["row_ops"]["V"])}}


class TopHalfTest(unittest.TestCase):
    def setUp(self):
        self.entry = gui_map_entry()
        rows, cols = np.meshgrid(np.arange(1024.0), np.arange(3840.0), indexing="ij")
        self.frame = rows * 10000 + cols                      # value = 10000*receiver row + receiver column
        m, c, v = rcv.load_map(os.path.join(ROOT, "site", "maps", f"sensor_column_map_{NAME}_receiver.json"))
        self.mapped = rcv.apply_map(self.frame, c, v)         # receiver-frame map, ZLP passes kept (columns 0-767 = 4 passes)
        # GUI-equivalent display frame: collapse the ZLP passes (only the CORE is checked by value below)
        self.display = rcv.collapse_zlp(self.mapped)

    def test_shape_and_rows(self):
        view = demo.top_half_view(self.display, self.entry)
        self.assertEqual(view.shape, (480, 3264))

    def test_non_flipped_columns_are_the_top_imaging_rows(self):
        view = demo.top_half_view(self.display, self.entry)
        v = set(self.entry["row_ops"]["V"].tolist())
        keep = [d for d in range(192, 3264) if d not in v]
        self.assertTrue(np.array_equal(view[:, keep], self.display[32:512][:, keep]))

    def test_flipped_columns_are_the_bottom_imaging_rows_shifted_up_by_480(self):
        view = demo.top_half_view(self.display, self.entry)
        v = self.entry["row_ops"]["V"]
        self.assertTrue(np.array_equal(view[:, v], self.display[512:992][:, v]))
        # in receiver terms: view row j of a flipped CORE column holds receiver row 511-j (master data, reversed), a normal column row 32+j
        d_core = [d for d in v if d >= 192][0]
        recv_col = int(self.entry["columns"][d_core])
        self.assertTrue(np.array_equal(view[:, d_core] % 10000, np.full(480, recv_col)))
        self.assertTrue(np.array_equal(np.floor(view[:, d_core] / 10000), np.arange(511, 31, -1)))
        d_norm = [d for d in range(192, 3264) if d not in set(v.tolist())][0]
        self.assertTrue(np.array_equal(np.floor(view[:, d_norm] / 10000), np.arange(32, 512)))

    def test_five_half_links_are_translated(self):
        v = self.entry["row_ops"]["V"]
        self.assertEqual(int(np.sum(v >= 192)), 4 * 128)      # four CORE half-links ...
        self.assertEqual(int(np.sum(v < 192)), 32)            # ... and one ZLP piece (32 display columns)

    def test_other_shapes_unchanged_and_input_not_modified(self):
        sl = np.zeros((100, 3840))
        self.assertIs(demo.top_half_view(sl, self.entry), sl)   # not a 1024-row image: returned unchanged
        before = self.display.copy()
        demo.top_half_view(self.display, self.entry)
        self.assertTrue(np.array_equal(before, self.display))
        small = np.zeros((480, 3264))
        self.assertEqual(demo.top_half_view(small, self.entry).shape, (480, 3264))


if __name__ == "__main__":
    unittest.main()
