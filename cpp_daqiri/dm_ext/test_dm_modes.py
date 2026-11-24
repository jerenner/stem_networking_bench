#!/usr/bin/env python3
"""Acquisition modes in DM, driven against the mock DAQ's real request handler (gui/mock_stem_daq.py). No DM, no network."""

import copy
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "gui"))

import mock_stem_daq as mock  # noqa: E402
import stem_dm_control as ctl  # noqa: E402
import stem_dm_modes as modes  # noqa: E402
from test_dm_control import FakeTags  # noqa: E402


class MockClient(object):
    """REQ/REP client that answers like the mock DAQ process (same handle(), errors -> ok False)."""

    def __init__(self, always_float=False, running=True):
        self.state = mock.initial_state("tcp://127.0.0.1:15556", "tcp://127.0.0.1:15557")
        mock.handle(self.state, {"command": "get_state"})  # creates processor_state / bad_pixel_filter sections
        if always_float:
            self.state["processor_state"].update({"always_float": True, "runtime_switchable": True})
        mock.handle(self.state, {"command": "start_acquisition" if running else "stop_acquisition"})
        self.requests = []
        self.refuse = None  # command name to refuse once

    def request(self, request):
        self.requests.append(copy.deepcopy(request))
        if self.refuse and request.get("command") == self.refuse:
            self.refuse = None
            return {"ok": False, "error": "refused by test"}
        try:
            return copy.deepcopy(mock.handle(self.state, copy.deepcopy(request)))
        except Exception as error:
            return {"ok": False, "error": str(error)}

    def sent(self):
        return [r for r in self.requests if r.get("command") != "get_state"]


def index_of(name):
    return modes.MODE_NAMES.index(name)


class ModeTests(unittest.TestCase):
    def setUp(self):
        self.tags = FakeTags()
        modes.publish_mode_table(self.tags)

    def controller(self, **kw):
        client = MockClient(**kw)
        return client, modes.ModeController(self.tags, client)

    def st(self, name):
        return self.tags.get_string(modes.MODE_STATE_ROOT + ":" + name)

    def test_mode_table_for_the_palette(self):
        self.assertEqual(self.tags.get_long(modes.MODE_ROOT + ":Count"), len(modes.MODE_NAMES))
        self.assertEqual(self.tags.get_string(modes.MODE_ROOT + ":Label0"), modes.acquisition_modes.MODES[modes.MODE_NAMES[0]]["label"])
        self.assertEqual(self.tags.get_long(modes.MODE_ROOT + ":Index"), 0)

    def test_runtime_switch_float_receiver(self):
        client, ctrl = self.controller(always_float=True)
        reply = ctrl.preview(7, index_of("raw_bursts"))
        self.assertTrue(reply["plan_ok"], reply["text"])
        self.assertEqual(self.tags.get_long(modes.MODE_STATE_ROOT + ":PlanSequence"), 7)
        self.assertIn("burst stage", reply["text"])
        self.assertNotIn("RESTARTED", reply["text"])
        self.assertEqual(client.sent(), [])  # the preview sends nothing
        result = ctrl.apply(index_of("raw_bursts"))
        self.assertTrue(result.get("ok"), result)
        self.assertTrue(all(r["command"] == "set_runtime" for r in client.sent()))
        self.assertEqual(modes.acquisition_modes.matching_mode(client.state), "raw_bursts")
        self.assertIn("Switched", self.st("Message"))
        modes.publish_mode_state(self.tags, client.state)
        self.assertEqual(self.st("Current"), "Raw bursts (filtered)")
        self.assertTrue(self.st("Badge0").startswith("bursts raw_filtered"))

    def test_restart_path_without_float_mode(self):
        client, ctrl = self.controller(always_float=False)
        reply = ctrl.preview(1, index_of("raw_bursts"))
        self.assertTrue(reply["plan_ok"], reply["text"])
        self.assertIn("RESTARTED", reply["text"])
        result = ctrl.apply(index_of("raw_bursts"))
        self.assertTrue(result.get("ok"), result)
        commands = [r["command"] for r in client.sent()]
        self.assertEqual(commands[-2:], ["stage_restart", "restart"])

    def test_apply_needs_a_preview_of_the_same_mode(self):
        client, ctrl = self.controller(always_float=True)
        self.assertFalse(ctrl.apply(index_of("raw_bursts"))["ok"])
        ctrl.preview(1, index_of("raw_bursts"))
        self.assertFalse(ctrl.apply(index_of("live_only"))["ok"])
        self.assertEqual(client.sent(), [])
        self.assertTrue(self.st("Message").startswith("NOT switched"))

    def test_state_change_after_preview_sends_nothing(self):
        client, ctrl = self.controller(always_float=True)
        ctrl.preview(1, index_of("raw_bursts"))
        mock.handle(client.state, {"command": "set_runtime", "bad_pixel_filter": {"enabled": True}})  # someone else changed it
        result = ctrl.apply(index_of("raw_bursts"))
        self.assertFalse(result["ok"])
        self.assertIn("changed", result["error"])
        self.assertEqual(client.sent(), [])

    def test_refused_step_stops_and_reports(self):
        client, ctrl = self.controller(always_float=True)
        ctrl.preview(1, index_of("raw_bursts"))
        client.refuse = "set_runtime"
        result = ctrl.apply(index_of("raw_bursts"))
        self.assertFalse(result["ok"])
        self.assertIn("Step 1 of", result["error"])
        self.assertIn("nothing was changed", result["error"])
        self.assertEqual(len(client.sent()), 1)

    def test_not_running_and_noop_are_not_switchable(self):
        client, ctrl = self.controller(always_float=True, running=False)
        self.assertFalse(ctrl.preview(1, 0)["plan_ok"])
        self.assertIn("must be running", self.tags.get_string(modes.MODE_STATE_ROOT + ":PlanText"))
        client, ctrl = self.controller(always_float=True)
        ctrl.preview(1, index_of("raw_bursts"))
        ctrl.apply(index_of("raw_bursts"))
        self.assertFalse(ctrl.preview(2, index_of("raw_bursts"))["plan_ok"])
        self.assertIn("already", self.tags.get_string(modes.MODE_STATE_ROOT + ":PlanText"))

    def test_bridge_routes_mode_commands_and_publishes_mode_state(self):
        client = MockClient(always_float=True)
        ctl.initialize_defaults(self.tags)
        mailbox = ctl.PersistentTagMailbox(self.tags)
        bridge = ctl.DMControlBridge(mailbox, client, modes=modes.ModeController(self.tags, client))
        bridge.tick(now=0.0)  # first state poll
        self.assertNotEqual(self.st("Current"), "")
        self.tags.set_long(ctl.MODE_ROOT + ":Index", index_of("raw_bursts"))
        for command in ("mode_preview", "mode_apply"):
            self.tags.set_string(ctl.REQUEST_COMMAND, command)
            self.tags.set_long(ctl.REQUEST_SEQUENCE, self.tags.get_long(ctl.REQUEST_SEQUENCE) + 1)
            response = bridge.tick(now=1.0)
            self.assertTrue(response.get("ok"), response)
        bridge.tick(now=10.0)  # state poll after the switch
        self.assertEqual(self.st("Current"), "Raw bursts (filtered)")

    def test_bridge_without_modes_answers_the_palette(self):
        mailbox = ctl.PersistentTagMailbox(self.tags)
        bridge = ctl.DMControlBridge(mailbox, MockClient())
        self.tags.set_string(ctl.REQUEST_COMMAND, "mode_preview")
        self.tags.set_long(ctl.REQUEST_SEQUENCE, 5)
        self.assertFalse(bridge.tick(now=0.0)["ok"])
        self.assertEqual(self.tags.get_long(modes.MODE_STATE_ROOT + ":PlanSequence"), 5)
        self.assertFalse(self.tags.get_bool(modes.MODE_STATE_ROOT + ":PlanOK", True))

    def test_raw_filtered_is_a_palette_stage(self):
        self.assertIn("raw_filtered", ctl.STAGES)
        source = open(os.path.join(HERE, "stem_dm_controls.s")).read()
        self.assertIn('DLGAddChoiceItemEntry("raw_filtered")', source)
        self.assertIn('DLGAddTab("Mode")', source)
        for command in ("mode_preview", "mode_apply"):
            self.assertIn('QueueCommand("{}")'.format(command), source)


if __name__ == "__main__":
    unittest.main()
