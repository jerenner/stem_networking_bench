"""Capture set against a fake receiver (stdlib only): flag switching, burst numbers per stage, refusal and timeout."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import capture_set as cs  # noqa: E402


class FakeReceiver:
    """Just enough of the control protocol: set_runtime processor / bad_pixel_filter / burst_writer arm|disarm|abort."""

    def __init__(self, switchable=True, filter_available=True, receivers=2, stall=False):
        self.s = {
            "ok": True,
            "processor_state": {"runtime_switchable": switchable, "subtract_dark_frame": False, "apply_blr_correction": False,
                                "dark_path": "/data/darks/d.h5", "dark_loaded_unix": 1},
            "bad_pixel_filter": {"available": filter_available, "enabled": False, "threshold": 0, "radius": 2},
            "burst_writer": {"capability_enabled": True, "armed": False, "busy": False, "processing_stage": "raw",
                             "output_float32": False, "next_capture_number": 100, "stats": {"captures_written": 0},
                             "threshold": {"zlp": 5.0, "core_loss": 12.5}},
            "effective_config": {"num_receivers": receivers, "stem_rx": {"expected_tile_ids": [1, 2, 3]}},
            "sensor_remap": {"name": "none"},
        }
        self.receivers, self.stall, self.log = receivers, stall, []

    def __call__(self, request):
        self.log.append(request)
        if request["command"] == "get_state":
            return self.s
        b = self.s["burst_writer"]
        if "processor" in request:
            self.s["processor_state"].update(request["processor"])
        if "bad_pixel_filter" in request:
            self.s["bad_pixel_filter"].update(request["bad_pixel_filter"])
        if "burst_writer" in request:
            node = request["burst_writer"]
            if node.get("action") == "arm":
                stage = node["processing_stage"]
                need = {"dark_subtracted": ["subtract_dark_frame"], "dark_blr": ["subtract_dark_frame", "apply_blr_correction"]}.get(stage, [])
                if any(not self.s["processor_state"].get(k) for k in need):
                    return {"ok": False, "error": f"{stage} requires flags"}
                b["processing_stage"] = stage
                b["output_float32"] = stage not in ("raw", "raw_filtered")
                if not self.stall:
                    count = node["capture_count"]
                    b["next_capture_number"] += count
                    b["stats"]["captures_written"] += count * self.receivers
                else:
                    b["armed"] = True
            elif node.get("action") in ("disarm", "abort"):
                b["armed"] = False
                if "processing_stage" in node:
                    b["processing_stage"] = node["processing_stage"]
        return {"ok": True}


class CaptureSetTest(unittest.TestCase):
    def run_set(self, receiver, text):
        clock = [0.0]
        return cs.run_capture_set(receiver, cs.parse_spec(text), "/data/b_rx{receiver}_{capture}_{stage}.h5",
                                  sleep=lambda s: clock.__setitem__(0, clock[0] + s), clock=lambda: clock[0], timeout_per_capture=5.0)

    def test_parse(self):
        self.assertEqual(cs.parse_spec("raw_filtered:3, dark_blr:2\ncorrected"), [("raw_filtered", 3), ("dark_blr", 2), ("corrected", 1)])
        for bad in ("", "nope:1", "raw:0", "raw:x"):
            with self.assertRaises(cs.CaptureSetError):
                cs.parse_spec(bad)

    def test_numbers_per_stage_and_flag_switching(self):
        r = FakeReceiver()
        m = self.run_set(r, "raw_filtered:3,dark_subtracted:2,dark_blr:2")
        by_stage = {e["stage"]: e["burst_numbers"] for e in m["entries"]}
        self.assertEqual(by_stage["raw_filtered"], [100, 101, 102])
        self.assertEqual(by_stage["dark_subtracted"], [103, 104])
        self.assertEqual(by_stage["dark_blr"], [105, 106])
        self.assertTrue(r.s["bad_pixel_filter"]["enabled"])                       # switched on for raw_filtered
        self.assertTrue(r.s["processor_state"]["apply_blr_correction"])            # switched on for dark_blr
        self.assertEqual(m["entries"][2]["files"][:2], ["/data/b_rx0_105_dark_blr.h5", "/data/b_rx1_105_dark_blr.h5"])
        self.assertEqual(m["entries"][0]["burst_threshold"], {"zlp": 5.0, "core_loss": 12.5})   # recorded for the thresholded stage
        self.assertEqual(m["receiver_after"]["tile_ids"], [1, 2, 3])
        self.assertFalse(r.s["burst_writer"]["armed"])

    def test_refuses_before_taking_anything_without_float_mode(self):
        r = FakeReceiver(switchable=False)
        with self.assertRaises(cs.CaptureSetError) as ctx:
            self.run_set(r, "raw:1,dark_blr:1")
        self.assertIn("without a restart", str(ctx.exception))
        self.assertFalse(any("burst_writer" in q for q in r.log))

    def test_needs_the_filter_mask_for_raw_filtered(self):
        with self.assertRaises(cs.CaptureSetError):
            self.run_set(FakeReceiver(filter_available=False), "raw_filtered:1")

    def test_timeout_aborts(self):
        r = FakeReceiver(stall=True)
        with self.assertRaises(cs.CaptureSetError) as ctx:
            self.run_set(r, "raw:1")
        self.assertIn("timeout", str(ctx.exception))
        self.assertFalse(r.s["burst_writer"]["armed"])


if __name__ == "__main__":
    unittest.main()
