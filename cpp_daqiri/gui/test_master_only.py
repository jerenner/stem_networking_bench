"""Master-only operation: site file helpers (no GUI needed)."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))

import doeels_site  # noqa: E402

BASE = {
    "hosts": {"rx": {"ssh": "igx-daq2", "address": "10.0.0.2"}, "aux": {"ssh": "igx-daq", "address": "10.0.0.1"}},
    "boards": {"master": {"ip": "192.168.1.128", "host": "rx"}, "slave": {"ip": "192.168.1.129", "host": "aux"}},
    "supervisor": {"host": "rx", "stream_port": 1, "control_port": 2},
    "board_data_ips": [f"192.168.3.{i}" for i in range(16, 24)],
}


class SiteTest(unittest.TestCase):
    def test_default_is_both_boards(self) -> None:
        site = doeels_site.Site(dict(BASE))
        self.assertEqual(site.boards_in_use, ("master", "slave"))
        self.assertEqual(len(site.data_ips()), 8)

    def test_master_data_ips_are_the_first_half(self) -> None:
        site = doeels_site.Site(dict(BASE))
        self.assertEqual(site.data_ips(("master",)), [f"192.168.3.{i}" for i in range(16, 20)])
        self.assertEqual(site.data_ips(("slave",)), [f"192.168.3.{i}" for i in range(20, 24)])

    def test_boards_in_use_must_contain_the_master(self) -> None:
        with self.assertRaises(ValueError):
            doeels_site.Site({**BASE, "boards_in_use": ["slave"]})
        self.assertEqual(doeels_site.Site({**BASE, "boards_in_use": ["master"]}).boards_in_use, ("master",))

    def test_power_board_outlets(self) -> None:
        data = {**BASE, "power": {"netbooter": {"host": "1.2.3.4", "board_outlets": {"master": 1, "slave": 2}}}}
        self.assertEqual(doeels_site.Site(data).power()["board_outlets"], {"master": 1, "slave": 2})
        data["power"]["netbooter"].pop("board_outlets")
        self.assertEqual(doeels_site.Site(data).power()["board_outlets"], {})


if __name__ == "__main__":
    unittest.main()
