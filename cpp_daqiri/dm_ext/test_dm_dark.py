#!/usr/bin/env python3
"""Take dark / load dark (ops sidecar) and the DM dark display, against the mock DAQ's real handler. No DM, no ssh."""

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "gui"))

import mock_stem_daq as mock  # noqa: E402
import stem_dm_control as ctl  # noqa: E402
import stem_ops_sidecar as ops  # noqa: E402
from test_dm_control import FakeTags  # noqa: E402
from test_dm_modes import MockClient  # noqa: E402

OPTIONS = {"host": "daquser@igx-daq2", "repo": "/home/daquser/stem_networking_bench", "archive_dir": "/data/darks_host",
           "container_dir": "/data/darks"}
DARK_META = {"bad_pixel_filter": {"enabled": True, "threshold": 64}, "sensor_remap": {"name": "none"},
             "context": {"tile_ids": None}}


class Run(object):
    def __init__(self, stdout="", stderr=""):
        self.stdout, self.stderr = stdout, stderr


class FakeDarkHost(object):
    """Records the commands; answers the dark builder with a result line and index.jsonl greps with DARK_META."""

    def __init__(self, ok=True, unreachable=False):
        self.commands, self.ok, self.unreachable = [], ok, unreachable

    def __call__(self, command, timeout):
        self.commands.append(command)
        if self.unreachable:
            raise OSError("ssh: connect to host igx-daq2 port 22: timed out")
        if "index.jsonl" in command:
            return Run(json.dumps({"stamp": "x", "dark_meta": DARK_META}) + "\n")
        if not self.ok:
            return Run("", "Traceback ...\nValueError: no complete frames")
        stamp = re.search(r"--stamp (\S+)", command).group(1)
        result = {"ok": True, "container_path": f"/data/darks/dark_{stamp}.h5", "frames_used": 120, "frames_in_burst": 128,
                  "source_burst": "rx0", "coverage": 1.0, "noise_median": 2.5, "noise_p99": 9.0, "blinker_pixels": 3,
                  "dark_meta": DARK_META}
        return Run("building...\n" + json.dumps(result) + "\n")


class SimulatingClient(MockClient):
    """The mock plus its --simulate-bursts behaviour: every sleep of the sidecar lets both receivers publish one product."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.sim = {}

    def tick(self, _seconds):
        for receiver in (0, 1):
            mock.simulate_burst_write(self.state, receiver, self.sim)


def service(client, host=None, tools=None):
    return ops.OpsService({"rx": client.request}, read_regs=None, allow_write=True, run_async=False, sleep=client.tick,
                          dark_options=OPTIONS, dark_runner=host or FakeDarkHost(), dark_tools=tools)


class MockBurstSimulationTests(unittest.TestCase):
    def test_counts_one_capture_per_receiver_then_disarms(self):
        client = MockClient()
        mock.handle(client.state, {"command": "set_runtime", "burst_writer": {"action": "arm", "capture_count": 1,
                                                                              "rearm_after_write": False}})
        sim = {}
        self.assertTrue(mock.simulate_burst_write(client.state, 0, sim))
        self.assertFalse(mock.simulate_burst_write(client.state, 0, sim))  # receiver 0 is done
        self.assertTrue(client.state["burst_writer"]["armed"])
        self.assertTrue(mock.simulate_burst_write(client.state, 1, sim))
        self.assertFalse(client.state["burst_writer"]["armed"])
        self.assertEqual(client.state["burst_writer"]["stats"]["captures_written"], 2)
        self.assertFalse(mock.simulate_burst_write(client.state, 0, sim))  # disarmed: nothing more


class TakeDarkTests(unittest.TestCase):
    def test_full_flow_restores_burst_settings_and_reports_the_dark(self):
        client = SimulatingClient(always_float=True)
        mock.handle(client.state, {"command": "set_runtime", "bad_pixel_filter": {"enabled": True}})
        before = {k: client.state["burst_writer"][k] for k in ops.BURST_KEYS}
        host = FakeDarkHost()
        svc = service(client, host)
        self.assertTrue(svc.take_dark(note="test dark", keep_raw=False)["ok"])
        op = svc.operation.view()
        self.assertEqual(op["state"], "done", op)
        arm = next(r for r in client.sent() if r.get("burst_writer", {}).get("action") == "arm")
        self.assertEqual(arm["burst_writer"]["processing_stage"], "raw_filtered")  # filter on -> filtered samples
        self.assertTrue(arm["burst_writer"]["filepath_template"].startswith("/data/darks/raw/dark_"))
        self.assertEqual({k: client.state["burst_writer"][k] for k in ops.BURST_KEYS}, before)
        build = next(c for c in host.commands if "take_dark_from_bursts" in c)
        self.assertIn("--delete-bursts", build)
        self.assertIn("--note 'test dark'", build)
        self.assertIn('"tile_ids"', build)
        self.assertTrue(op["result"]["name"].startswith("dark_") and op["result"]["name"].endswith(".h5"))
        self.assertIn("120/128 complete frames", op["result"]["summary"])
        self.assertEqual(op["result"]["mismatch"], [])
        self.assertFalse(any(r.get("processor") for r in client.sent()))  # NOT loaded: that is a separate confirmed step

    def test_filter_off_uses_raw(self):
        client = SimulatingClient(always_float=True)
        svc = service(client)
        svc.take_dark()
        arm = next(r for r in client.sent() if r.get("burst_writer", {}).get("action") == "arm")
        self.assertEqual(arm["burst_writer"]["processing_stage"], "raw")
        self.assertIn("filter ON, it is OFF now", svc.operation.view()["result"]["mismatch"][0])  # dark_meta says ON, receiver now OFF

    def test_preconditions_refuse_before_anything_is_sent(self):
        client = SimulatingClient(always_float=False)  # float burst output, no float mode
        reply = service(client).take_dark()
        self.assertFalse(reply["ok"])
        self.assertIn("Dark acquisition", reply["error"])
        client = SimulatingClient(always_float=True)
        mock.handle(client.state, {"command": "set_runtime", "burst_writer": {"action": "arm"}})
        self.assertIn("armed", service(client).take_dark()["error"])
        client = SimulatingClient(always_float=True, running=False)
        self.assertIn("must be running", service(client).take_dark()["error"])
        svc = ops.OpsService({"rx": client.request}, read_regs=None, allow_write=True)
        self.assertIn("no dark host", svc.take_dark()["error"])

    def test_no_capture_aborts_and_restores(self):
        client = SimulatingClient(always_float=True)
        client.tick = lambda _s: None  # bursts never written
        before = {k: client.state["burst_writer"][k] for k in ops.BURST_KEYS}
        svc = service(client)
        svc.take_dark()
        svc_op = svc.operation.view()
        self.assertEqual(svc_op["state"], "failed")
        self.assertIn("0/2 bursts written", svc_op["error"])
        self.assertIn({"command": "set_runtime", "burst_writer": {"action": "abort"}}, client.sent())
        self.assertFalse(client.state["burst_writer"]["armed"])
        self.assertEqual({k: client.state["burst_writer"][k] for k in ops.BURST_KEYS}, before)

    def test_unreachable_dark_host_is_reported_after_restoring(self):
        client = SimulatingClient(always_float=True)
        svc = service(client, FakeDarkHost(unreachable=True))
        svc.take_dark()
        view = svc.operation.view()
        self.assertEqual(view["state"], "failed")
        self.assertIn("unreachable", view["error"])
        self.assertTrue(any("burst settings restored" in line for line in view["log"]))

    def test_build_failure_is_reported(self):
        client = SimulatingClient(always_float=True)
        svc = service(client, FakeDarkHost(ok=False))
        svc.take_dark()
        self.assertIn("no complete frames", svc.operation.view()["error"])


class LoadDarkTests(unittest.TestCase):
    def test_runtime_load_without_restart_copies_first(self):
        client = SimulatingClient(always_float=True)
        copied = []
        svc = service(client, tools=(None, lambda name, host: copied.append((name, host))))
        self.assertTrue(svc.load_dark("dark_20261124_101010.h5")["ok"])
        self.assertEqual(svc.operation.view()["state"], "done", svc.operation.view())
        self.assertEqual(copied, [("dark_20261124_101010.h5", "rx")])
        self.assertNotIn("restart", [r["command"] for r in client.sent()])
        self.assertEqual(client.state["processor_state"]["dark_path"], "/data/darks/dark_20261124_101010.h5")

    def test_restart_load_without_float_mode(self):
        client = SimulatingClient(always_float=False)
        svc = service(client)
        svc.load_dark("dark_20261124_101010.h5")
        self.assertIn("restart", [r["command"] for r in client.sent()])

    def test_bad_name_refused(self):
        self.assertFalse(service(SimulatingClient()).load_dark("../etc/passwd")["ok"])


class DarkDisplayTests(unittest.TestCase):
    def test_receiver_dark_state_and_filter_warning(self):
        client = SimulatingClient(always_float=True)
        tags = FakeTags()
        state = client.request({"command": "get_state"})
        ctl.publish_dark_state(tags, state)
        self.assertEqual(tags.get_string(ctl.DARK_STATE_ROOT + ":Subtracting"), "ON")
        self.assertIn("filter is OFF", tags.get_string(ctl.DARK_STATE_ROOT + ":FilterWarning"))
        mock.handle(client.state, {"command": "set_runtime", "bad_pixel_filter": {"enabled": True}})
        ctl.publish_dark_state(tags, client.request({"command": "get_state"}))
        self.assertEqual(tags.get_string(ctl.DARK_STATE_ROOT + ":FilterWarning"), "")

    def test_ops_status_mismatch_and_take_dark_result_reach_the_palette(self):
        client = SimulatingClient(always_float=True)
        svc = service(client)
        svc.take_dark()
        tags = FakeTags()
        ctl.initialize_defaults(tags)
        mailbox = ctl.PersistentTagMailbox(tags)
        status = svc.status()
        self.assertTrue(status["receivers"]["rx"]["dark_meta_known"])
        mailbox.publish_ops(status)
        self.assertIn("filter ON, it is OFF now -> take a new dark", tags.get_string(ctl.OPS_STATE_ROOT + ":DarkMismatch"))
        name = tags.get_string(ctl.OPS_STATE_ROOT + ":DarkResultName")
        self.assertTrue(name.startswith("dark_"))
        self.assertIn("(no restart)", tags.get_string(ctl.OPS_STATE_ROOT + ":DarkLoadText"))
        self.assertEqual(ctl.build_request("ops_load_new_dark", tags), {"command": "ops.load_dark", "name": name})
        ctl.initialize_defaults(tags)  # viewer restart: a stale result is never offered again
        self.assertEqual(tags.get_string(ctl.OPS_STATE_ROOT + ":DarkResultName"), "")

    def test_latest_dark_reply_goes_to_newest_not_to_the_input_field(self):
        tags = FakeTags()
        ctl.initialize_defaults(tags)
        mailbox = ctl.PersistentTagMailbox(tags)
        mailbox.publish_ops({"ok": True, "name": "dark_20261124_090000.h5"})
        self.assertEqual(tags.get_string(ctl.OPS_STATE_ROOT + ":NewestDark"), "dark_20261124_090000.h5")
        self.assertEqual(tags.get_long(ctl.OPS_STATE_ROOT + ":NewestDarkSequence"), 1)
        self.assertEqual(tags.get_string(ctl.OPS_ROOT + ":ArchivedDark"), "")

    def test_palette_dark_tab(self):
        source = open(os.path.join(HERE, "stem_dm_controls.s")).read()
        self.assertIn('DLGAddTab("Dark")', source)
        tags = FakeTags()
        ctl.initialize_defaults(tags)
        for command in re.findall(r'QueueCommand\("(ops_\w*dark\w*)"\)', source):
            self.assertTrue(ctl.build_request(command, tags)["command"].startswith("ops."), command)


if __name__ == "__main__":
    unittest.main()
