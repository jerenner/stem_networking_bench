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


if __name__ == "__main__":
    unittest.main()
