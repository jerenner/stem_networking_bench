#!/usr/bin/env python3
"""Capture set (ops sidecar), the burst counter and cross-host burst numbering in DM, against the mock DAQ's real handler.
No DM, no ssh, no network."""

import base64
import gzip
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "gui"))

import mock_stem_daq as mock  # noqa: E402
import stem_dm_control as ctl  # noqa: E402
import stem_ops_sidecar as ops  # noqa: E402
from test_dm_control import FakeTags  # noqa: E402
from test_dm_dark import Run, SimulatingClient  # noqa: E402
from test_dm_modes import MockClient  # noqa: E402

# as the real site: burst template /data/... maps to the host through the dark mount ~/jrenner/.../bursts/darks <-> /data/darks
OPTIONS = {"host": "daquser@igx-daq2", "repo": "/home/daquser/stem_networking_bench",
           "archive_dir": "~/jrenner/stem_daqiri_run/bursts/darks", "container_dir": "/data/darks"}


class UploadHost(object):
    """Dark-host runner that understands the manifest upload (base64 | gunzip > file) and keeps what was sent."""

    def __init__(self, fail=False):
        self.files, self.fail, self.commands = {}, fail, []

    def __call__(self, command, timeout):
        self.commands.append(command)
        if self.fail:
            raise OSError("ssh: Could not resolve hostname igx-daq2")
        match = re.search(r"echo (\S+) \| base64 -d \| gunzip > (~/)'?([^' ]+)\.part", command)  # ~ left unquoted
        self.files[match.group(2) + match.group(3)] = json.loads(gzip.decompress(base64.b64decode(match.group(1))))
        return Run("copied\n")


class CaptureSetTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)

    def service(self, client, host=None, options=OPTIONS):
        return ops.OpsService({"rx": client.request}, read_regs=None, allow_write=True, run_async=False, sleep=client.tick,
                              dark_options=options, dark_runner=host or UploadHost(), manifest_dir=self.folder)

    def test_full_set_numbers_flags_and_manifest(self):
        client = SimulatingClient(always_float=True)
        client.state["burst_writer"]["next_capture_number"] = 40
        host = UploadHost()
        svc = self.service(client, host)
        self.assertTrue(svc.capture_set("raw_filtered:2, dark_blr:1")["ok"])
        op = svc.operation.view()
        self.assertEqual(op["state"], "done", op)
        self.assertEqual(op["result"]["numbers"], "raw_filtered 40-41, dark_blr 42-42")
        self.assertEqual(op["result"]["warnings"], [])
        manifest = json.load(open(op["result"]["local_path"]))
        self.assertEqual([e["burst_numbers"] for e in manifest["entries"]], [[40, 41], [42]])
        self.assertEqual(manifest["entries"][0]["files_written"], 4)  # 2 captures x 2 receivers
        self.assertEqual(len(manifest["entries"][0]["files"]), 4)
        proc = client.state["processor_state"]
        self.assertTrue(proc["subtract_dark_frame"] and proc["apply_blr_correction"])  # switched on, stay on
        self.assertTrue(client.state["bad_pixel_filter"]["enabled"])
        self.assertFalse(client.state["burst_writer"]["armed"])
        remote = "~/jrenner/stem_daqiri_run/bursts/capture_sets/" + op["result"]["manifest"]
        self.assertEqual(host.files[remote], manifest)  # same manifest on the receiver host
        self.assertIn("also on daquser@igx-daq2:" + remote, op["result"]["uploaded"])

    def test_upload_failure_keeps_the_local_manifest(self):
        client = SimulatingClient(always_float=True)
        svc = self.service(client, UploadHost(fail=True))
        svc.capture_set("corrected:1")
        op = svc.operation.view()
        self.assertEqual(op["state"], "done", op)
        self.assertIn("FAILED", op["result"]["uploaded"])
        self.assertTrue(os.path.exists(op["result"]["local_path"]))

    def test_no_dark_host_saves_locally_only(self):
        client = SimulatingClient(always_float=True)
        svc = ops.OpsService({"rx": client.request}, read_regs=None, allow_write=True, run_async=False, sleep=client.tick,
                             manifest_dir=self.folder)
        svc.capture_set("corrected:1")
        self.assertIn("not copied", svc.operation.view()["result"]["uploaded"])

    def test_refusals_send_nothing(self):
        cases = (
            (dict(always_float=False, flags_off=True), "dark_blr:1", "without a restart"),
            (dict(always_float=True, running=False), "corrected:1", "must be running"),
            (dict(always_float=True), "bogus:1", "unknown stage"),
            (dict(always_float=True), "corrected:0", "bad count"),
        )
        for kw, spec, reason in cases:
            flags_off = kw.pop("flags_off", False)
            client = SimulatingClient(**kw)
            if flags_off:
                client.state["processor_state"].update({"subtract_dark_frame": False, "apply_blr_correction": False})
            sent_before = len(client.sent())
            reply = self.service(client).capture_set(spec)
            self.assertFalse(reply["ok"], spec)
            self.assertIn(reason, reply["error"])
            self.assertEqual(len(client.sent()), sent_before, spec)
        client = SimulatingClient(always_float=True)
        mock.handle(client.state, {"command": "set_runtime", "burst_writer": {"action": "arm"}})
        self.assertIn("armed", self.service(client).capture_set("corrected:1")["error"])

    def test_timeout_aborts_and_reports(self):
        client = SimulatingClient(always_float=True)
        client.tick = lambda _s: None  # nothing is ever written
        svc = self.service(client)
        svc.capture_timeout_s = 0.05
        svc.sleep = lambda _s: None
        svc.capture_set("corrected:1")
        op = svc.operation.view()
        self.assertEqual(op["state"], "failed")
        self.assertIn("0/2 burst files written", op["error"])
        self.assertFalse(client.state["burst_writer"]["armed"])

    def test_result_and_refusal_reach_the_palette(self):
        client = SimulatingClient(always_float=True)
        svc = self.service(client)
        tags = FakeTags()
        ctl.initialize_defaults(tags)
        mailbox = ctl.PersistentTagMailbox(tags)
        self.assertEqual(ctl.build_request("ops_capture_set", tags), {"command": "ops.capture_set", "spec": ctl.DEFAULT_CAPTURE_SPEC})
        tags.set_string(ctl.OPS_ROOT + ":CaptureSpec", "bogus:1")
        mailbox.publish_ops(svc.handle(ctl.build_request("ops_capture_set", tags)))
        self.assertIn("unknown stage", tags.get_string(ctl.OPS_STATE_ROOT + ":Message"))
        mailbox.publish_ops(svc.status())  # the periodic status poll keeps the refusal visible
        self.assertIn("unknown stage", tags.get_string(ctl.OPS_STATE_ROOT + ":Message"))
        tags.set_string(ctl.OPS_ROOT + ":CaptureSpec", "corrected:2")
        svc.handle(ctl.build_request("ops_capture_set", tags))
        mailbox.publish_ops(svc.status())
        text = tags.get_string(ctl.OPS_STATE_ROOT + ":CaptureSetResult")
        self.assertTrue(text.startswith("Done: corrected 1-2; manifest capture_set_"), text)
        ctl.initialize_defaults(tags)  # viewer restart clears the old result
        self.assertEqual(tags.get_string(ctl.OPS_STATE_ROOT + ":CaptureSetResult"), "")

    def test_palette_capture_set_box(self):
        source = open(os.path.join(HERE, "stem_dm_controls.s")).read()
        self.assertIn('QueueCommand("ops_capture_set")', source)
        self.assertIn('"burst-next"', source)
        self.assertIn("self.CreateCaptureSetBox()", source)
        self.assertIn(ctl.DEFAULT_CAPTURE_SPEC, source)


class BurstCounterTests(unittest.TestCase):
    def test_mock_counter_one_number_per_capture_and_base_floor(self):
        client = MockClient(always_float=True)
        burst = client.state["burst_writer"]
        start = burst["next_capture_number"]
        mock.handle(client.state, {"command": "set_runtime", "burst_writer": {"action": "arm", "capture_count": 2,
                                                                              "rearm_after_write": False}})
        sim = {}
        for receiver in (0, 1, 0, 1):
            mock.simulate_burst_write(client.state, receiver, sim)
        self.assertEqual(burst["next_capture_number"], start + 2)  # 2 captures, shared by both receivers
        mock.handle(client.state, {"command": "set_runtime", "burst_writer": {"action": "arm", "capture_index_base": 100}})
        self.assertEqual(burst["next_capture_number"], 100)
        self.assertNotIn("capture_index_base", burst)
        mock.handle(client.state, {"command": "set_runtime", "burst_writer": {"action": "abort"}})
        mock.handle(client.state, {"command": "set_runtime", "burst_writer": {"action": "arm", "capture_index_base": 5}})
        self.assertEqual(burst["next_capture_number"], 100)  # never lowered

    def test_counter_text(self):
        tags = FakeTags()
        client = MockClient()
        ctl.publish_burst_counter(tags, client.request({"command": "get_state"}))
        self.assertTrue(tags.get_string(ctl.BURST_STATE_ROOT + ":NextNumber").startswith("1 (idle;"))
        ctl.publish_burst_counter(tags, {"burst_writer": {}})
        self.assertIn("not reported", tags.get_string(ctl.BURST_STATE_ROOT + ":NextNumber"))

    def bridge(self, aux):
        tags = FakeTags()
        ctl.initialize_defaults(tags)
        main = MockClient(always_float=True)
        main.state["burst_writer"]["next_capture_number"] = 5
        bridge = ctl.DMControlBridge(ctl.PersistentTagMailbox(tags), main, aux_clients=aux)
        bridge.tick(now=0.0)  # first state poll: the main host's counter
        tags.set_string(ctl.REQUEST_COMMAND, "arm_burst")
        tags.set_long(ctl.REQUEST_SEQUENCE, tags.get_long(ctl.REQUEST_SEQUENCE) + 1)
        bridge.tick(now=1.0)
        return tags, main

    def test_arm_gives_every_host_the_same_first_number(self):
        aux = MockClient(always_float=True)
        aux.state["burst_writer"]["next_capture_number"] = 9
        tags, main = self.bridge([aux])
        for client in (main, aux):
            arm = [r for r in client.sent() if (r.get("burst_writer") or {}).get("action") == "arm"]
            self.assertEqual(arm[-1]["burst_writer"]["capture_index_base"], 9)
            self.assertEqual(client.state["burst_writer"]["next_capture_number"], 9)
            self.assertTrue(client.state["burst_writer"]["armed"])

    def test_unreachable_aux_still_arms_the_main_host_and_says_so(self):
        class Down(object):
            endpoint = "tcp://igx-daq:15557"

            def request(self, _request):
                raise OSError("timed out")
        tags, main = self.bridge([Down()])
        self.assertTrue(main.state["burst_writer"]["armed"])
        self.assertIn("aux host tcp://igx-daq:15557 not reachable", tags.get_string(ctl.TAG_ROOT + ":State:Message"))

    def test_single_host_arm_is_unchanged(self):
        tags, main = self.bridge([])
        arm = [r for r in main.sent() if (r.get("burst_writer") or {}).get("action") == "arm"][-1]
        self.assertNotIn("capture_index_base", arm["burst_writer"])


if __name__ == "__main__":
    unittest.main()
