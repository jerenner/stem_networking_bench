#!/usr/bin/env python3
"""Hardware-free tests of the liveness logger's rate verdicts (calibrated on the measurements of 2026-11-02)."""

from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "fpga"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import tlbbtc_liveness as lv  # noqa: E402


def ports(gbps, kpps=None, disc=0.0):
    kpps = kpps if kpps is not None else [g * 15.06 for g in gbps]  # 58.9 Gb/s <-> 887 kpps
    discs = disc if isinstance(disc, list) else [disc] * len(gbps)
    return {f"p{i}": (g, k, d) for i, (g, k, d) in enumerate(zip(gbps, kpps, discs))}


class ClassifyTest(unittest.TestCase):
    def test_the_healthy_state_of_2026_11_02_is_fine(self):  # 48 tiles, 4 ports at 58.9 Gb/s, 887 kpps, 0 discards
        self.assertIsNone(lv.classify_rates(ports([58.9] * 4), 48))

    def test_fewer_live_tiles_scale_the_expectation(self):
        self.assertIsNone(lv.classify_rates(ports([36.8] * 4), 30))
        self.assertEqual(lv.classify_rates(ports([30.0] * 4), 48), "PARTIAL")

    def test_arp_flux_all_traffic_on_one_port(self):  # igx-daq after its reboot: f0 ~0, f1 ~100 Gb/s
        self.assertEqual(lv.classify_rates(ports([0.04, 100.2, 58.9, 58.9]), 48), "IMBALANCE")

    def test_the_x8_slot_drops(self):  # igx-daq before the slot move: ~37 % discards at full rate
        self.assertEqual(lv.classify_rates(ports([58.9, 58.9, 58.9, 58.9], kpps=[886] * 4, disc=[330, 331, 0, 0]), 48), "DROPS")

    def test_a_trickle_of_discards_is_ignored(self):
        self.assertIsNone(lv.classify_rates(ports([58.9] * 4, kpps=[887] * 4, disc=[2.0, 0, 0, 0]), 48))  # 0.23 %

    def test_partial_after_a_link_drop(self):  # the ~35 Gb/s per port state of 2026-10-31
        self.assertEqual(lv.classify_rates(ports([35.0] * 4), 48), "PARTIAL")

    def test_without_a_tile_count_only_balance_and_drops_are_checked(self):
        self.assertIsNone(lv.classify_rates(ports([10.0] * 4), None))
        self.assertEqual(lv.classify_rates(ports([1.0, 50.0, 50.0, 50.0]), None), "IMBALANCE")

    def test_idle_ports_are_not_an_imbalance(self):
        self.assertIsNone(lv.classify_rates(ports([0.0, 0.1, 0.0, 0.2]), None))  # max < 5 Gb/s

    def test_empty_sample(self):
        self.assertIsNone(lv.classify_rates({}, 48))

    def test_constants_match_the_measurement(self):
        self.assertAlmostEqual(48 * lv.GBPS_PER_TILE_PORT, 58.9, places=6)
        self.assertEqual(lv.REGS[-1], 0x0420)  # appended: the existing indexes did not move
        self.assertEqual(lv.REGS[0], 0x042C)


if __name__ == "__main__":
    unittest.main()
