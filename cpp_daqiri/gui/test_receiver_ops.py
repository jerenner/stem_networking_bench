#!/usr/bin/env python3
"""Hardware-free tests for scripts/receiver_ops.py (minimal, verified receiver changes)."""

from __future__ import annotations

import copy
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "scripts")))

import receiver_ops as ro  # noqa: E402


def merge(target: dict, update: dict) -> None:
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            merge(target[k], v)
        else:
            target[k] = copy.deepcopy(v)


class FakeReceiver:
    """Models the supervisor control endpoint: staging goes to pending, restart copies pending to effective."""

    def __init__(self, running=True, reject_restart=False, never_back=False, stale_pending=None, down_polls=2):
        self.eff = {"processor": {"subtract_dark_frame": False, "dark_frame_path": "/calibration/dark.h5", "noop": True},
                    "stem_rx": {"expected_tile_ids": list(range(60))}, "thinned_stream": {"total_refresh_hz": 1.0}}
        self.pen = copy.deepcopy(self.eff)
        if stale_pending:
            merge(self.pen, stale_pending)
        self.running, self.reject, self.never_back, self.down_polls = running, reject_restart, never_back, down_polls
        self.log, self.restarting, self.polls_down = [], False, 0

    def __call__(self, req):
        c = req["command"]
        self.log.append(c)
        if c == "get_state":
            if self.restarting:
                if self.never_back or self.polls_down < self.down_polls:
                    self.polls_down += 1
                    raise ConnectionError("control endpoint down")
                self.restarting = False
            return {"ok": True, "acquisition": {"running": self.running, "restart_requested": False},
                    "supervisor": {"state": "running"}, "effective_config": self.eff, "pending_config": self.pen}
        if c == "stage_restart":
            merge(self.pen, req["updates"])
            return {"ok": True}
        if c == "restart":
            if self.reject:
                return {"ok": False, "error": "invalid thinned_stream.total_refresh_hz"}
            self.eff = copy.deepcopy(self.pen)
            self.restarting = True
            return {"ok": True}
        if c == "discard_restart":
            self.pen = copy.deepcopy(self.eff)
            return {"ok": True}
        if c == "set_runtime":
            return {"ok": True, "thinned_stream": req["thinned_stream"]}
        return {"ok": True}


class Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def run(receiver, updates, timeout=150.0):
    clock, lines = Clock(), []
    state = ro.stage_and_restart(receiver, updates, log=lines.append, sleep=clock.sleep, now=clock.now, timeout=timeout)
    return state, lines


DARK = {"processor": {"subtract_dark_frame": True, "dark_frame_path": "/data/darks/d.h5", "dark_frame_dataset": "/processed"}}


class HelperTest(unittest.TestCase):
    def test_leaf_paths_and_lists_are_leaves(self):
        self.assertEqual(ro.leaf_paths({"a": {"b": 1, "c": [1, 2]}, "d": "x"}),
                         {("a", "b"): 1, ("a", "c"): [1, 2], ("d",): "x"})

    def test_diff_only_reports_changed_or_new_leaves(self):
        base = {"a": {"b": 1, "c": 2}, "d": [1, 2]}
        cur = {"a": {"b": 1, "c": 3}, "d": [1, 2], "e": {"f": True}}
        self.assertEqual(ro.diff_updates(base, cur), [(("a", "c"), 2, 3), (("e", "f"), None, True)])
        self.assertEqual(ro.diff_updates(base, base), [])

    def test_nest_changes_roundtrip(self):
        changes = [(("a", "c"), 2, 3), (("e", "f"), None, True)]
        self.assertEqual(ro.nest_changes(changes), {"a": {"c": 3}, "e": {"f": True}})

    def test_describe_changes_truncates(self):
        changes = [((f"k{i}",), 0, 1) for i in range(20)]
        text = ro.describe_changes(changes, limit=5)
        self.assertEqual(len(text.splitlines()), 6)
        self.assertIn("and 15 more", text)

    def test_config_diff(self):
        self.assertEqual(ro.config_diff({"a": {"b": 1}, "c": 2}, {"a": {"b": 5}, "c": 2, "d": 1}), {"a.b", "d"})


class StageAndRestartTest(unittest.TestCase):
    def test_success_stages_only_the_requested_settings(self):
        rx = FakeReceiver()
        state, lines = run(rx, DARK)
        self.assertTrue(state["effective_config"]["processor"]["subtract_dark_frame"])
        self.assertEqual(rx.eff["processor"]["dark_frame_path"], "/data/darks/d.h5")
        self.assertEqual(rx.eff["stem_rx"]["expected_tile_ids"], list(range(60)))  # untouched
        self.assertNotIn("discard_restart", rx.log)

    def test_unexpected_pending_change_is_refused_and_discarded(self):
        rx = FakeReceiver(stale_pending={"thinned_stream": {"total_refresh_hz": 0.0}})  # what the GUI tab once staged
        with self.assertRaises(RuntimeError) as caught:
            run(rx, DARK)
        self.assertIn("thinned_stream.total_refresh_hz", str(caught.exception))
        self.assertNotIn("restart", rx.log)
        self.assertEqual(rx.pen, rx.eff)  # discarded: nothing left staged

    def test_rejected_restart_discards_what_was_staged(self):
        rx = FakeReceiver(reject_restart=True)
        with self.assertRaises(RuntimeError):
            run(rx, DARK)
        self.assertEqual(rx.log[-1], "discard_restart")
        self.assertEqual(rx.pen, rx.eff)

    def test_receiver_that_never_comes_back(self):
        rx = FakeReceiver(never_back=True)
        with self.assertRaises(RuntimeError) as caught:
            run(rx, DARK, timeout=20.0)
        self.assertIn("did not come back", str(caught.exception))
        self.assertEqual(rx.log[-1], "discard_restart")

    def test_not_running_is_an_error_before_anything_is_staged(self):
        rx = FakeReceiver(running=False)
        with self.assertRaises(RuntimeError):
            run(rx, DARK)
        self.assertEqual(rx.log, ["get_state"])

    def test_no_difference_means_no_restart(self):
        rx = FakeReceiver()
        _, lines = run(rx, {"processor": {"noop": True}})
        self.assertNotIn("restart", rx.log)
        self.assertTrue(any("no restart needed" in l for l in lines))


class ApplyDarkTest(unittest.TestCase):
    def test_dark_tiles_and_stage(self):
        rx = FakeReceiver()
        clock, lines = Clock(), []
        ro.apply_dark(rx, "/data/darks/d.h5", expected_tile_ids=list(range(48)), log=lines.append,
                      sleep=clock.sleep, now=clock.now)
        self.assertEqual(rx.eff["stem_rx"]["expected_tile_ids"], list(range(48)))
        self.assertTrue(rx.eff["processor"]["subtract_dark_frame"])
        self.assertEqual(rx.log[-1], "set_runtime")


class RestartStageProblemsTest(unittest.TestCase):
    """The receiver refuses dark_blr without BLR etc. at start-up (stuck RESTARTING 2026-11-11): the GUI must catch it first."""

    @staticmethod
    def payload(burst="raw", thin="raw", dark=False, blr=False, noop=True, burst_on=True, thin_on=True, valid=False, dyn=False):
        return {"burst_writer": {"enabled": burst_on, "processing_stage": burst},
                "thinned_stream": {"enabled": thin_on, "processing_stage": thin},
                "processor": {"noop": noop, "subtract_dark_frame": dark, "apply_blr_correction": blr,
                              "apply_valid_pixel_mask": valid, "apply_dynamic_half_column_mask": dyn}}

    def test_the_stuck_case(self):
        p = ro.restart_stage_problems(self.payload(burst="raw", thin="dark_blr", dark=True, blr=False))
        self.assertEqual(len(p), 1)
        self.assertIn("live-view stage 'dark_blr'", p[0])
        self.assertIn("Apply BLR", p[0])

    def test_burst_and_live_both_reported(self):
        p = ro.restart_stage_problems(self.payload(burst="dark_blr", thin="dark_blr", dark=False, blr=False))
        self.assertEqual(len(p), 2)
        self.assertIn("Subtract dark frame and Apply BLR", p[0])

    def test_valid_combinations(self):
        for kw in (dict(burst="dark_blr", thin="dark_blr", dark=True, blr=True, noop=False),
                   dict(burst="dark_subtracted", thin="thresholded", dark=True),
                   dict(burst="corrected", thin="raw", blr=True, dark=True)):
            self.assertEqual(ro.restart_stage_problems(self.payload(**kw)), [], kw)

    def test_dark_subtracted_and_float_path(self):
        self.assertEqual(len(ro.restart_stage_problems(self.payload(burst="dark_subtracted", dark=False))), 1)
        self.assertEqual(len(ro.restart_stage_problems(self.payload(thin="corrected", noop=True))), 1)
        self.assertEqual(ro.restart_stage_problems(self.payload(thin="corrected", noop=False)), [])

    def test_disabled_outputs_and_unknown_stages(self):
        self.assertEqual(ro.restart_stage_problems(self.payload(burst="dark_blr", burst_on=False, thin="raw")), [])
        p = ro.restart_stage_problems(self.payload(burst="raw_filtered"))  # stage of the removed bad-pixel filter
        self.assertEqual(len(p), 1)
        self.assertIn("not a receiver stage", p[0])


    def test_sensor_map_must_exist_in_the_receiver_file(self):
        payload = self.payload()
        payload["sensor_remap"] = {"map": "10c-site1-H5"}
        self.assertEqual(ro.restart_stage_problems(payload, sensor_maps_available=["10c", "10c-site1-H5"]), [])
        self.assertEqual(len(ro.restart_stage_problems(payload, sensor_maps_available=["10c"])), 1)
        self.assertEqual(len(ro.restart_stage_problems(payload, sensor_maps_available=[])), 1)  # no file configured
        self.assertEqual(ro.restart_stage_problems(payload), [])                                 # not checked
        payload["sensor_remap"] = {"map": "none"}
        self.assertEqual(ro.restart_stage_problems(payload, sensor_maps_available=[]), [])


class RestartGuardNoticeTest(unittest.TestCase):
    def test_first_state_only_records_the_id(self):
        self.assertEqual(ro.restart_guard_notice({"failure_id": 3, "failure": "old"}, None), (3, None))
        self.assertEqual(ro.restart_guard_notice(None, None), (0, None))

    def test_new_failure_with_rollback(self):
        seen, text = ro.restart_guard_notice({"failure_id": 4, "failure": "RX exited with status 1", "rolled_back": True}, 3)
        self.assertEqual(seen, 4)
        self.assertIn("restored the last configuration that worked", text)
        self.assertIn("status 1", text)

    def test_new_failure_without_history(self):
        seen, text = ro.restart_guard_notice({"failure_id": 1, "failure": "no earlier", "rolled_back": False}, 0)
        self.assertEqual(seen, 1)
        self.assertIn("no earlier working configuration", text)

    def test_same_id_is_silent(self):
        self.assertEqual(ro.restart_guard_notice({"failure_id": 4, "rolled_back": True}, 4), (4, None))


class FlagsNeededTest(unittest.TestCase):
    def test_dark_blr_needs_both(self):
        err = "burst_writer.processing_stage=dark_blr requires dark subtraction and BLR correction"
        self.assertEqual(ro.flags_needed_for_stage_error(err), {"subtract_dark_frame": True, "apply_blr_correction": True})

    def test_dark_subtracted_needs_dark(self):
        err = "thinned_stream.processing_stage=dark_subtracted requires processor.subtract_dark_frame=true"
        self.assertEqual(ro.flags_needed_for_stage_error(err), {"subtract_dark_frame": True})

    def test_other_errors_are_not_offered_a_flag_switch(self):
        self.assertIsNone(ro.flags_needed_for_stage_error("processing stage must be raw, dark_subtracted, dark_blr, corrected, thresholded, or counted"))
        self.assertIsNone(ro.flags_needed_for_stage_error(""))


class DarkMismatchTest(unittest.TestCase):
    META = {"sensor_remap": {"name": "none"},
            "context": {"tile_ids": list(range(30))}}

    @staticmethod
    def state(remap="none", tiles=30):
        return {"sensor_remap": {"name": remap}, "effective_config": {"stem_rx": {"expected_tile_ids": list(range(tiles))}}}

    def test_matching_state_is_silent(self):
        self.assertEqual(ro.dark_mismatches(self.META, self.state()), [])

    def test_no_metadata_no_comparison(self):
        self.assertEqual(ro.dark_mismatches(None, self.state()), [])

    def test_dark_from_the_old_software_filter_must_be_retaken(self):
        meta = dict(self.META, bad_pixel_filter={"enabled": True, "threshold": 0})   # dark_meta of a dark made before 2026-12
        text = ro.dark_mismatches(meta, self.state())
        self.assertEqual(len(text), 1)
        self.assertIn("old software bad-pixel filter", text[0])
        self.assertEqual(ro.dark_mismatches(dict(self.META, bad_pixel_filter={"enabled": False}), self.state()), [])

    def test_each_difference_is_reported(self):
        self.assertIn("sensor map", ro.dark_mismatches(self.META, self.state(remap="10c-site1-H5"))[0])
        self.assertIn("with 30 tiles, the receiver expects 60", ro.dark_mismatches(self.META, self.state(tiles=60))[0])

    @staticmethod
    def with_gain(state, words, ok=True):
        state["instrument"] = {"camera": {"zlp_gain": {"words": words, "ok": ok, "source": "set_gain", "sent_at": 1.7e9}}}
        return state

    def test_zlp_gain_difference_is_reported(self):
        import zlp_gain
        high, low = [0] * 6, [0xFFFFFFFF] * 6
        dark_ctx = zlp_gain.dark_context(self.with_gain(self.state(), high))
        self.assertEqual((dark_ctx["words"], dark_ctx["label"]), (high, "HIGH (all 0)"))
        meta = dict(self.META, context=dict(self.META["context"], zlp_gain=dark_ctx))
        self.assertEqual(ro.dark_mismatches(meta, self.with_gain(self.state(), high)), [])
        text = ro.dark_mismatches(meta, self.with_gain(self.state(), low))
        self.assertEqual(len(text), 1)
        self.assertIn("ZLP gain HIGH (all 0)", text[0])
        self.assertIn("LOW (all 0xFFFFFFFF)", text[0])

    def test_zlp_gain_unknown_on_either_side_is_not_compared(self):
        import zlp_gain
        high, low = [0] * 6, [0xFFFFFFFF] * 6
        old_dark = self.META  # taken before gains were recorded
        self.assertEqual(ro.dark_mismatches(old_dark, self.with_gain(self.state(), low)), [])
        unknown = zlp_gain.dark_context(self.state())  # no instrument block (service off) -> words None
        self.assertIsNone(unknown["words"])
        meta = dict(self.META, context=dict(self.META["context"], zlp_gain=unknown))
        self.assertEqual(ro.dark_mismatches(meta, self.with_gain(self.state(), low)), [])
        meta = dict(self.META, context=dict(self.META["context"], zlp_gain={"words": high}))
        self.assertEqual(ro.dark_mismatches(meta, self.state()), [])  # gain unknown now (not sent since service start)
        self.assertEqual(ro.dark_mismatches(meta, self.with_gain(self.state(), low, ok=False)), [])  # failed send


if __name__ == "__main__":
    unittest.main()
