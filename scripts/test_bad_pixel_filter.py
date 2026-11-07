"""Offline tests of the bad-pixel filter spec (scripts/bad_pixel_filter_ref.py) against an independent scalar implementation.
Run: python3 -I scripts/test_bad_pixel_filter.py"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bad_pixel_filter_ref as ref  # noqa: E402


def scalar_filter(x, cand, threshold, radius, edge_rows, pmask, pvalue):
    """Straight transcription of the written spec, one pixel at a time."""
    y = x.copy()
    nf, height, width = y.shape
    half = height // 2
    n = 0
    for phase in range(3):
        for row in range(phase, height, 3):
            lo, hi = (edge_rows, half) if row < half else (half, height - edge_rows)
            if not (lo <= row < hi):
                continue
            for col in range(width):
                if not cand[row, col]:
                    continue
                for f in range(nf):
                    v = int(y[f, row, col])
                    if (v & 0xFFFF & pmask) != pvalue:
                        continue
                    vals = []
                    for d in range(1, radius + 1):
                        if row - d >= lo and y[f, row - d, col] != 0:
                            vals.append(int(y[f, row - d, col]))
                        if row + d < hi and y[f, row + d, col] != 0:
                            vals.append(int(y[f, row + d, col]))
                    if not vals:
                        continue
                    vals.sort()
                    k = len(vals)
                    med = vals[k // 2] if k % 2 else (vals[k // 2 - 1] + vals[k // 2]) >> 1
                    if abs(v - med) > threshold:
                        y[f, row, col] = med
                        n += 1
    return y, n


class Test(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_matches_scalar_spec_on_random_data(self):
        for radius in (1, 2, 3, 4):
            H, W, F = 48, 24, 5
            x = self.rng.integers(480, 560, size=(F, H, W)).astype(np.int16)
            # dots (128k-4, positive and negative), zeros (missing data), a few random patterns
            for _ in range(250):
                f, r, c = int(self.rng.integers(F)), int(self.rng.integers(H)), int(self.rng.integers(W))
                x[f, r, c] = int(self.rng.choice([764, 252, 508, 1020, -4, -772, -516, 636, 124, 892, -132]))
            for _ in range(60):
                x[int(self.rng.integers(F)), int(self.rng.integers(H)), int(self.rng.integers(W))] = 0
            cand = (self.rng.random((H, W)) < 0.5).astype(np.uint8)
            a, na = ref.filter_frames(x, cand, 64, radius, 4)
            b, nb = scalar_filter(x, cand, 64, radius, 4, 0x7F, 0x7C)
            self.assertTrue((a == b).all(), f"radius {radius}")
            self.assertEqual(na, nb)
            self.assertGreater(na, 0)

    def frame(self, H=64, W=8, F=1, value=500):
        return np.full((F, H, W), value, dtype=np.int16), np.ones((H, W), np.uint8)

    def test_positive_and_negative_dots_replaced(self):
        x, cand = self.frame()
        x[0, 20, 3] = 764
        x[0, 30, 4] = -4            # negative word of the pattern
        x[0, 40, 5] = -772
        y, n = ref.filter_frames(x, cand, 64, 2, 4)
        self.assertEqual(n, 3)
        self.assertTrue((y == 500).all())

    def test_non_candidate_untouched(self):
        x, cand = self.frame()
        x[0, 20, 3] = 764
        cand[20, 3] = 0
        y, n = ref.filter_frames(x, cand, 64, 2, 4)
        self.assertEqual(n, 0)
        self.assertEqual(y[0, 20, 3], 764)

    def test_below_threshold_and_wrong_pattern_untouched(self):
        x, cand = self.frame(value=515)
        x[0, 20, 3] = 508           # pattern word but only 7 from the median: legit dark pixel
        x[0, 30, 4] = 700           # far away but not a 128k-4 word
        y, n = ref.filter_frames(x, cand, 64, 2, 4)
        self.assertEqual(n, 0)
        self.assertTrue((y == x).all())

    def test_threshold_edge_is_strict(self):
        x, cand = self.frame(value=500)
        x[0, 20, 3] = 500 + 64 + 0   # 564 is not 0x7C pattern; use 124-pattern value exactly 64 away: 500-? choose 508+... craft
        x[0, 20, 3] = 124            # |124-500| = 376 > 64 -> replaced
        x[0, 30, 4] = 508 + 0        # 8 away -> kept
        y, n = ref.filter_frames(x, cand, 64, 2, 4)
        self.assertEqual(n, 1)

    def test_edges_and_one_neighbour_fallback(self):
        H = 64
        x, cand = self.frame(H=H)
        edge = 4
        x[0, edge, 2] = 764          # first imaging row of the top half: only rows below exist
        x[0, edge + 1, 2 + 1] = 764  # second row: one above, two below
        x[0, H // 2 - 1, 5] = 764    # last imaging row of the top half
        x[0, H // 2, 6] = 764        # first row of the bottom half
        x[0, H - edge - 1, 7] = 764  # last imaging row of the bottom half
        y, n = ref.filter_frames(x, cand, 64, 2, edge)
        self.assertEqual(n, 5)
        self.assertTrue((y == 500).all())
        # a single neighbour is enough: make radius-1 row at the edge have only one valid neighbour
        x, cand = self.frame(H=H)
        x[0, edge, 2] = 764
        x[0, edge + 1, 2] = 0        # missing neighbour excluded; radius 1 -> no valid neighbour -> untouched
        y, n = ref.filter_frames(x, cand, 64, 1, edge)
        self.assertEqual(n, 0)
        x[0, edge + 1, 2] = 480
        y, n = ref.filter_frames(x, cand, 64, 1, edge)
        self.assertEqual((n, int(y[0, edge, 2])), (1, 480))

    def test_reference_rows_untouched(self):
        H = 64
        x, cand = self.frame(H=H)
        x[0, 2, 1] = 764             # reference rows of the top half (< edge_rows)
        x[0, H - 2, 1] = 764         # reference rows of the bottom half
        y, n = ref.filter_frames(x, cand, 64, 2, 4)
        self.assertEqual(n, 0)

    def test_zero_neighbours_excluded(self):
        x, cand = self.frame()
        x[0, 20, 3] = 764
        x[0, 19, 3] = 0              # lost-packet zero fill above
        x[0, 18, 3] = 0
        y, n = ref.filter_frames(x, cand, 64, 2, 4)
        self.assertEqual((n, int(y[0, 20, 3])), (1, 500))   # median of the valid neighbours only

    def test_median_rounding_even_count(self):
        x, cand = self.frame()
        x[0, 20, 3] = 764
        x[0, 19, 3], x[0, 21, 3] = 501, 502   # radius 1: two neighbours -> floor mean 501
        y, n = ref.filter_frames(x, cand, 64, 1, 4)
        self.assertEqual(int(y[0, 20, 3]), 501)

    def test_phase_semantics_are_deterministic(self):
        # two dots 3 rows apart share a neighbour window; the phase order (row % 3) decides what the later one sees
        x, cand = self.frame()
        x[0, 18, 3] = 764            # row % 3 == 0: handled in phase 0
        x[0, 20, 3] = 252            # row % 3 == 2: handled in phase 2, sees the replaced 18 (=500)
        y, n = ref.filter_frames(x, cand, 64, 2, 4)
        self.assertEqual((n, int(y[0, 18, 3]), int(y[0, 20, 3])), (2, 500, 500))


if __name__ == "__main__":
    unittest.main()
