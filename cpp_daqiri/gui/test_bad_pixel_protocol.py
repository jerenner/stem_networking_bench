"""Offline checks of the bad-pixel filter control protocol (mock receiver = same rules as stem_rx_main.cpp). No Qt needed.
Run: python3 gui/test_bad_pixel_protocol.py"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mock_stem_daq as mock  # noqa: E402


def fresh():
    return mock.initial_state("tcp://127.0.0.1:1", "tcp://127.0.0.1:2")


class BadPixelProtocol(unittest.TestCase):
    def test_state_reports_filter(self):
        s = fresh()
        info = mock.handle(s, {"command": "get_state"})["bad_pixel_filter"]
        self.assertTrue(info["available"])
        self.assertFalse(info["enabled"])
        self.assertEqual((info["threshold"], info["radius"]), (64, 2))

    def test_enable_and_counters(self):
        s = fresh()
        mock.handle(s, {"command": "set_runtime", "bad_pixel_filter": {"enabled": True, "threshold": 80, "radius": 3}})
        info = mock.handle(s, {"command": "get_state"})["bad_pixel_filter"]
        self.assertEqual((info["enabled"], info["threshold"], info["radius"]), (True, 80, 3))
        self.assertGreater(info["frames_filtered"], 0)

    def test_raw_filtered_needs_the_filter(self):
        s = fresh()
        for section in ("thinned_stream", "burst_writer"):
            with self.assertRaises(ValueError):
                mock.handle(s, {"command": "set_runtime", section: {"processing_stage": "raw_filtered"}})
        # one request may enable the filter and select the stage
        mock.handle(s, {"command": "set_runtime", "bad_pixel_filter": {"enabled": True},
                        "burst_writer": {"processing_stage": "raw_filtered"}})
        self.assertEqual(s["burst_writer"]["processing_stage"], "raw_filtered")

    def test_cannot_disable_while_stage_in_use(self):
        s = fresh()
        mock.handle(s, {"command": "set_runtime", "bad_pixel_filter": {"enabled": True},
                        "thinned_stream": {"processing_stage": "raw_filtered"}})
        with self.assertRaises(ValueError):
            mock.handle(s, {"command": "set_runtime", "bad_pixel_filter": {"enabled": False}})
        mock.handle(s, {"command": "set_runtime", "thinned_stream": {"processing_stage": "raw"},
                        "bad_pixel_filter": {"enabled": True}})
        mock.handle(s, {"command": "set_runtime", "bad_pixel_filter": {"enabled": False}})
        self.assertFalse(s["bad_pixel_filter"]["enabled"])

    def test_range_checks(self):
        s = fresh()
        for bad in ({"radius": 0}, {"radius": 5}, {"threshold": 5000}, {"threshold": -1}):
            with self.assertRaises(ValueError):
                mock.handle(s, {"command": "set_runtime", "bad_pixel_filter": dict(bad, enabled=True)})


if __name__ == "__main__":
    unittest.main()
