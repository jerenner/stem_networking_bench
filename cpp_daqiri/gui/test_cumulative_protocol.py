"""Offline checks for the cumulative product: mock control (restart without receiver restart) and wire format.
No Qt needed.  Run: python3 gui/test_cumulative_protocol.py"""
import json
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "dm_ext"))

import mock_stem_daq as mock  # noqa: E402
from stem_stream_protocol import decode_product  # noqa: E402


class CumulativeProtocol(unittest.TestCase):
    def test_restart_command_bumps_epoch_and_keeps_config(self):
        state = mock.initial_state("tcp://127.0.0.1:1", "tcp://127.0.0.1:2")
        self.assertTrue(state["thinned_stream"]["include_cumulative"])
        before = state.get("accumulation_epoch", 1)
        reply = mock.handle(state, {"command": "set_runtime",
                                    "thinned_stream": {"accumulation": {"action": "restart"}}})
        self.assertTrue(reply.get("ok", True))
        self.assertEqual(state["accumulation_epoch"], before + 1)
        self.assertNotIn("accumulation", state["thinned_stream"])
        with self.assertRaises(Exception):
            mock.handle(state, {"command": "set_runtime",
                                "thinned_stream": {"accumulation": {"action": "bogus"}}})

    def test_decode_three_image_parts(self):
        h, w = 4, 6
        frame = np.arange(h * w, dtype="<f4").reshape(h, w)
        meta = {"schema": "stem.thinned.v1", "receiver_id": 1, "batch_index": 7, "first_frame": 896,
                "frames_in_bucket": 128, "complete": True, "processing_stage": "dark_subtracted",
                "dtype": "float32", "byte_order": "little", "height": h, "width": w,
                "parts": ["metadata", "representative", "sum", "cumulative"],
                "accumulation": {"epoch": 3, "buckets": 5, "frames": 640, "effective_frames": 620.0,
                                 "stage": "dark_subtracted", "internal_dtype": "float64"}}
        parts = [b"stem/rx/1/dark_subtracted", json.dumps(meta).encode(),
                 frame.tobytes(), (2 * frame).tobytes(), (10 * frame).tobytes()]
        topic, metadata, arrays = decode_product(parts)
        self.assertEqual(metadata["accumulation"]["epoch"], 3)
        self.assertEqual(set(arrays), {"representative", "sum", "cumulative"})
        np.testing.assert_array_equal(arrays["cumulative"], 10 * frame)


if __name__ == "__main__":
    unittest.main()
