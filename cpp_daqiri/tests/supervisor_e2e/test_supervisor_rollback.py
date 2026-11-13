#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end test of the supervisor's restore-last-good safety net with a fake receiver child.

Build the supervisor first (needs yaml-cpp + zmq):
  c++ -std=c++17 -I<inc> -Irx -Isupervisor -Icommon supervisor/stem_supervisor_main.cpp rx/stem_control_server.cpp -lyaml-cpp -lzmq -o <bin>
Usage: test_supervisor_rollback.py <supervisor binary>   (skipped with exit 0 if no binary is given)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml
import zmq

HERE = Path(__file__).resolve().parent
BINARY = sys.argv.pop(1) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else os.environ.get("SUPERVISOR_BIN", "")


def call(endpoint, request, timeout_ms=4000):
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    sock.connect(endpoint)
    try:
        sock.send_string(json.dumps(request))
        return json.loads(sock.recv().decode())
    finally:
        sock.close()


@unittest.skipUnless(BINARY and os.path.exists(BINARY), "no supervisor binary given")
class RollbackTest(unittest.TestCase):
    saved_settings = None      # dict written to last_good.yaml before the supervisor starts (None = no saved settings)
    saved_is_newer = True
    extra_env = {}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sup_e2e_"))
        self.public = f"ipc://{self.tmp}/public.ipc"
        base = {"control": {"enabled": True, "endpoint": self.public, "runtime_config_path": str(self.tmp / "runtime.yaml")},
                "processor": {"apply_blr_correction": False}, "fake": {}}
        self.base_path = self.tmp / "base.yaml"
        self.base_path.write_text(yaml.safe_dump(base))
        if self.saved_settings is not None:
            (self.tmp / "last_good.yaml").write_text(yaml.safe_dump(self.saved_settings))
            now = time.time()
            os.utime(self.base_path, (now - 100, now - 100) if self.saved_is_newer else (now, now))
            os.utime(self.tmp / "last_good.yaml", (now - 50, now - 50) if self.saved_is_newer else (now - 200, now - 200))
        env = dict(os.environ, **self.extra_env,
                   STEM_DAQIRI_RX_BIN=str(HERE / "fake_rx.py"),
                   STEM_DAQIRI_CHILD_CONTROL_ENDPOINT=f"ipc://{self.tmp}/child.ipc",
                   STEM_DAQIRI_CHILD_CONFIG=str(self.tmp / "child.yaml"),
                   STEM_DAQIRI_RUNTIME_CONFIG=str(self.tmp / "runtime.yaml"),
                   STEM_DAQIRI_LAST_GOOD_CONFIG=str(self.tmp / "last_good.yaml"),
                   STEM_DAQIRI_STABLE_AFTER_SECONDS="1.0", STEM_DAQIRI_RESTART_DELAY_SECONDS="0.3")
        self.proc = subprocess.Popen([BINARY, str(self.base_path)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(self.cleanup)

    def cleanup(self):
        try:
            call(self.public, {"command": "shutdown_supervisor"}, 1500)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def state(self):
        return call(self.public, {"command": "get_state"})

    def wait_for(self, predicate, timeout=20.0, what=""):
        end = time.time() + timeout
        last = None
        while time.time() < end:
            try:
                last = self.state()
                if predicate(last):
                    return last
            except Exception as error:  # supervisor/child not answering yet
                last = error
            time.sleep(0.25)
        self.fail(f"timeout waiting for {what}: {last}")

    def stable(self):
        """Wait until the running child has been alive long enough to be saved as the last good configuration."""
        return self.wait_for(lambda s: s["supervisor"]["state"] == "running" and s["supervisor"]["restart_guard"]["last_good_saved"],
                             what="a stable running child")

    def test_failing_restart_is_rolled_back(self):
        self.stable()
        # Stage settings that make the next child exit at start-up (simulating a missing dark file), then restart.
        call(self.public, {"command": "stage_restart", "updates": {"fake": {"fail_on_start": True}, "processor": {"apply_blr_correction": True}}})
        call(self.public, {"command": "restart"})
        state = self.wait_for(lambda s: s["supervisor"]["restart_guard"]["failure_id"] >= 1 and s["supervisor"]["state"] == "running",
                              what="rollback to a running receiver")
        guard = state["supervisor"]["restart_guard"]
        self.assertTrue(guard["rolled_back"])
        self.assertIn("status 1", guard["failure"])
        # The restored receiver runs the OLD settings, not the failing ones.
        self.assertFalse(state["effective_config"]["processor"]["apply_blr_correction"])
        self.assertFalse(state["effective_config"]["fake"].get("fail_on_start", False))
        # ... and a good restart afterwards still works (no stuck state).
        call(self.public, {"command": "stage_restart", "updates": {"processor": {"apply_blr_correction": True}}})
        call(self.public, {"command": "restart"})
        state = self.wait_for(lambda s: s["supervisor"]["state"] == "running" and s["effective_config"]["processor"]["apply_blr_correction"],
                              what="good restart")
        self.assertEqual(state["supervisor"]["restart_guard"]["failure_id"], 1)

    def test_good_restart_is_not_rolled_back(self):
        self.stable()
        call(self.public, {"command": "stage_restart", "updates": {"processor": {"apply_blr_correction": True}}})
        call(self.public, {"command": "restart"})
        state = self.wait_for(lambda s: s["supervisor"]["state"] == "running" and s["effective_config"]["processor"]["apply_blr_correction"],
                              what="good restart")
        self.assertEqual(state["supervisor"]["restart_guard"]["failure_id"], 0)
        self.assertFalse(state["supervisor"]["restart_guard"]["rolled_back"])

    def test_runtime_changes_are_saved(self):
        self.stable()
        call(self.public, {"command": "set_runtime", "processor": {"apply_blr_correction": True, "subtract_dark_frame": True}})
        end = time.time() + 15
        while time.time() < end:
            self.state()  # the supervisor saves while the GUI polls
            saved = yaml.safe_load((self.tmp / "last_good.yaml").read_text())
            if saved["processor"]["apply_blr_correction"]:
                break
            time.sleep(0.5)
        self.assertTrue(saved["processor"]["apply_blr_correction"])
        self.assertTrue(saved["processor"]["subtract_dark_frame"])

    def test_stop_start_after_rollback_never_promotes_the_failed_config(self):
        self.stable()
        call(self.public, {"command": "stage_restart", "updates": {"fake": {"fail_on_start": True}, "processor": {"apply_blr_correction": True}}})
        call(self.public, {"command": "restart"})
        self.wait_for(lambda s: s["supervisor"]["restart_guard"]["failure_id"] >= 1 and s["supervisor"]["state"] == "running",
                      what="rollback")
        call(self.public, {"command": "stop_acquisition"})
        self.wait_for(lambda s: s["supervisor"]["state"] == "stopped", what="stopped")
        call(self.public, {"command": "start_acquisition"})
        self.wait_for(lambda s: s["supervisor"]["state"] == "running", what="running again")
        time.sleep(4)  # well past the 1 s stability window, with probes and polls
        self.state()
        saved = yaml.safe_load((self.tmp / "last_good.yaml").read_text())
        self.assertFalse(saved["processor"]["apply_blr_correction"])
        self.assertFalse(saved.get("fake", {}).get("fail_on_start", False))

    def test_unpolled_launch_still_becomes_last_good(self):
        # nobody calls get_state: the supervisor's own probe must promote the launch
        end = time.time() + 15
        while time.time() < end and not (self.tmp / "last_good.yaml").exists():
            time.sleep(0.5)
        self.assertTrue((self.tmp / "last_good.yaml").exists())

    def test_armed_burst_writer_is_never_saved_as_start_armed(self):
        self.stable()
        call(self.public, {"command": "set_runtime", "burst_writer": {"start_armed": True}, "processor": {"subtract_dark_frame": True}})
        end = time.time() + 15
        saved = {}
        while time.time() < end:
            saved = yaml.safe_load((self.tmp / "last_good.yaml").read_text())
            if saved.get("processor", {}).get("subtract_dark_frame"):
                break
            time.sleep(0.5)
        self.assertTrue(saved["processor"]["subtract_dark_frame"])
        self.assertFalse(saved["burst_writer"]["start_armed"])

    def test_last_good_file_holds_the_working_settings(self):
        self.stable()
        saved = yaml.safe_load((self.tmp / "last_good.yaml").read_text())
        self.assertFalse(saved["processor"]["apply_blr_correction"])


class RestoreTest(RollbackTest):
    """Saved settings (tile list, BLR ...) survive a container restart; stale / failing / fresh cases fall back to the base YAML."""
    saved_settings = {"processor": {"apply_blr_correction": True}, "fake": {"marker": "saved"}}
    extra_env = {"STEM_DAQIRI_PERSIST_KEYS": "processor,fake"}

    def test_saved_settings_are_restored_at_start(self):
        state = self.wait_for(lambda s: s["supervisor"]["state"] == "running", what="start")
        self.assertTrue(state["effective_config"]["processor"]["apply_blr_correction"])
        self.assertIn("restored", state["supervisor"]["restart_guard"]["restore_note"])
        self.assertTrue(state["supervisor"]["restart_guard"]["last_good_saved"])

    # the inherited tests assume the base settings (BLR off) and a fresh start: not applicable here
    test_failing_restart_is_rolled_back = None
    test_good_restart_is_not_rolled_back = None
    test_last_good_file_holds_the_working_settings = None
    test_runtime_changes_are_saved = None
    test_stop_start_after_rollback_never_promotes_the_failed_config = None
    test_unpolled_launch_still_becomes_last_good = None
    test_armed_burst_writer_is_never_saved_as_start_armed = None


class RestoreNewerBaseTest(RollbackTest):
    saved_settings = {"processor": {"apply_blr_correction": True}}
    saved_is_newer = False   # the base YAML was edited after the settings were saved
    extra_env = {"STEM_DAQIRI_PERSIST_KEYS": "processor"}

    def test_edited_base_yaml_wins(self):
        state = self.wait_for(lambda s: s["supervisor"]["state"] == "running", what="start")
        self.assertFalse(state["effective_config"]["processor"]["apply_blr_correction"])
        self.assertIn("edited", state["supervisor"]["restart_guard"]["restore_note"])

    test_failing_restart_is_rolled_back = None
    test_good_restart_is_not_rolled_back = None
    test_last_good_file_holds_the_working_settings = None
    test_runtime_changes_are_saved = None
    test_stop_start_after_rollback_never_promotes_the_failed_config = None
    test_unpolled_launch_still_becomes_last_good = None
    test_armed_burst_writer_is_never_saved_as_start_armed = None


class RestoreFreshTest(RestoreTest):
    extra_env = {"STEM_DAQIRI_PERSIST_KEYS": "processor,fake", "STEM_DAQIRI_FRESH": "1"}

    def test_saved_settings_are_restored_at_start(self):
        state = self.wait_for(lambda s: s["supervisor"]["state"] == "running", what="start")
        self.assertFalse(state["effective_config"]["processor"]["apply_blr_correction"])
        self.assertIn("fresh", state["supervisor"]["restart_guard"]["restore_note"])


class RestoreFailingSavedTest(RestoreTest):
    saved_settings = {"processor": {"apply_blr_correction": True}, "fake": {"fail_on_start": True}}

    def test_saved_settings_are_restored_at_start(self):
        state = self.wait_for(lambda s: s["supervisor"]["state"] == "running" and s["supervisor"]["restart_guard"]["failure_id"] >= 1,
                              what="fallback to the base YAML")
        self.assertFalse(state["effective_config"]["processor"]["apply_blr_correction"])
        self.assertIn("saved settings did not start", state["supervisor"]["restart_guard"]["failure"])
        self.assertTrue((self.tmp / "last_good.yaml.failed").exists())


if __name__ == "__main__":
    unittest.main()
