"""Acquisition mode plans and badge (stdlib only)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import acquisition_modes as am  # noqa: E402


def state(dark=False, blr=False, filt=False, burst="raw", thin="raw", armed=False, switchable=True, filter_available=True, tiles=30):
    return {
        "processor_state": {"runtime_switchable": switchable, "subtract_dark_frame": dark, "apply_blr_correction": blr,
                            "dark_path": "/data/darks/dark_1.h5"},
        "bad_pixel_filter": {"available": filter_available, "enabled": filt},
        "burst_writer": {"processing_stage": burst, "armed": armed, "output_float32": burst not in ("raw", "raw_filtered")},
        "thinned_stream": {"processing_stage": thin},
        "effective_config": {"stem_rx": {"expected_tile_ids": list(range(tiles))}, "processor": {}},
        "sensor_remap": {"name": "10c-site1-H5"},
    }


class PlanTest(unittest.TestCase):
    def test_processed_from_raw_turns_flags_on_before_the_stages(self):
        p = am.plan(state(), "processed_bursts")
        kinds = [sorted(set(r) - {"command"})[0] if len(set(r)) == 2 else "stages" for r in p["requests"]]
        self.assertEqual(kinds, ["bad_pixel_filter", "processor", "stages"])
        self.assertEqual(p["requests"][1]["processor"], {"subtract_dark_frame": True, "apply_blr_correction": True})
        self.assertIsNone(p["restart_updates"])
        self.assertFalse(p["noop"])
        self.assertTrue(any("burst stage: raw -> dark_blr" in c for c in p["changes"]))

    def test_raw_from_processed_changes_stages_before_turning_flags_off(self):
        p = am.plan(state(dark=True, blr=True, filt=True, burst="dark_blr", thin="dark_blr"), "raw_bursts")
        keys = [set(r) - {"command"} for r in p["requests"]]
        self.assertEqual(keys[-1], {"processor"})
        stage_index = next(i for i, k in enumerate(keys) if k & {"thinned_stream", "burst_writer"})
        self.assertLess(stage_index, len(keys) - 1)

    def test_current_mode_is_a_noop_and_is_recognised(self):
        s = state(dark=True, blr=True, filt=True, burst="dark_blr", thin="dark_blr")
        self.assertTrue(am.plan(s, "processed_bursts")["noop"])
        self.assertEqual(am.matching_mode(s), "processed_bursts")
        self.assertIsNone(am.matching_mode(state(dark=True, burst="dark_subtracted", thin="raw")))

    def test_live_only_disarms(self):
        p = am.plan(state(dark=True, blr=True, filt=True, burst="dark_blr", thin="raw", armed=True), "live_only")
        self.assertIn({"command": "set_runtime", "burst_writer": {"action": "disarm"}}, p["requests"])

    def test_without_float_mode_the_plan_is_a_restart(self):
        p = am.plan(state(switchable=False), "processed_bursts")
        self.assertEqual(p["restart_updates"]["processor"], {"subtract_dark_frame": True, "apply_blr_correction": True})
        self.assertEqual(p["restart_updates"]["burst_writer"], {"processing_stage": "dark_blr"})
        self.assertTrue(any("restart" in x for x in p["problems"]))

    def test_no_filter_mask_falls_back_to_raw(self):
        p = am.plan(state(filter_available=False), "dark_acquisition")
        self.assertTrue(any("mask is not available" in x for x in p["problems"]))
        self.assertTrue(p["noop"])  # raw/raw with everything off is already the (unfiltered) dark-acquisition state

    def test_badge(self):
        text = am.badge(state(dark=True, blr=True, filt=True, burst="dark_blr", thin="dark_blr", armed=True))
        for part in ("bursts dark_blr (float32, armed)", "live dark_blr", "dark ON (dark_1.h5)", "BLR ON", "filter ON", "30 tiles",
                     "sensor map 10c-site1-H5", "runtime switching"):
            self.assertIn(part, text)


class ArmedTest(unittest.TestCase):
    def test_stage_change_while_armed_disarms_first(self):
        p = am.plan(state(armed=True), "raw_bursts")
        self.assertEqual(p["requests"][0], {"command": "set_runtime", "bad_pixel_filter": {"enabled": True}})
        self.assertIn({"command": "set_runtime", "burst_writer": {"action": "disarm"}}, p["requests"])
        disarm = p["requests"].index({"command": "set_runtime", "burst_writer": {"action": "disarm"}})
        stage = next(i for i, r in enumerate(p["requests"]) if "thinned_stream" in r)
        self.assertLess(disarm, stage)
        self.assertTrue(any("disarmed" in c for c in p["changes"]))


class FlagsWhileArmedTest(unittest.TestCase):
    def test_flag_change_while_armed_disarms_first(self):
        p = am.plan(state(armed=True, filt=True, burst="raw_filtered", thin="raw_filtered"), "dark_acquisition")
        self.assertTrue(p["noop"])  # same mode: nothing to do
        s = state(armed=True, filt=True, dark=True, burst="raw_filtered", thin="raw_filtered")
        p = am.plan(s, "dark_acquisition")   # only the dark flag changes
        self.assertEqual(p["requests"][0], {"command": "set_runtime", "burst_writer": {"action": "disarm"}})
        self.assertEqual(set(p["requests"][-1]) - {"command"}, {"processor"})


if __name__ == "__main__":
    unittest.main()
