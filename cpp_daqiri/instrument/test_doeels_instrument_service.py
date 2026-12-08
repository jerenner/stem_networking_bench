#!/usr/bin/env python3
"""Hardware-free tests of the DoEELS instrument service (doeels_instrument_service.py)."""

import threading
import time
import unittest

import doeels_camera_head as head
from doeels_instrument_service import BoardChecker, DoeelsInstrumentService
from stem_instrument_readonly import HardwareReader

TEMPERATURES = "Q1: 44.1\nQ2: 45.0\nQ3: {q3}\nQ4: 46.2\nB1: 30.0\nB2: 31.0\nHS1: 28.0\nHS2: 29.0\n"
MASK = 0x03F00000  # links 20-25 masked


class Camera:
    """Records every line; selected lines can fail or block until released."""

    def __init__(self):
        self.lines, self.replies, self.q3 = [], {}, "54.6"
        self.gate, self.block_on = threading.Event(), None

    def run_line(self, line):
        self.lines.append(line)
        if line == self.block_on:
            self.gate.wait(2)
        return self.replies.get(line, (0, "done\n"))

    def read(self, argv, timeout, stdin=None, env=None):
        return TEMPERATURES.format(q3=self.q3)


class Boards:
    def __init__(self, rx_valid=None):
        self.rx_valid = rx_valid or {"master": ~MASK & 0x3FFFFFFF, "slave": ~MASK & 0x3FFFFFFF}

    def __call__(self, board, ops):
        name = board["name"]
        if self.rx_valid[name] is None:
            raise RuntimeError("no reply from " + board["ip"])
        return [MASK, self.rx_valid[name]]


BOARDS = {"boards": [{"name": "master", "ip": "192.168.1.128"},
                     {"name": "slave", "ip": "192.168.1.129", "ssh_host": "igx-daq.dhcp.lbl.gov",
                      "ssh_user": "daquser", "identity_file": "/run/camera_ssh/mothership2_key"}]}


def service(camera, boards=None, mode="doeels_hardware", doeels=None, clock=None):
    config = {"mode": mode, "readonly": {"stale_after_seconds": 120}, "doeels": dict(BOARDS, **(doeels or {}))}
    reader = HardwareReader({"camera": {"host": "camera-head"}}, camera.read)
    return DoeelsInstrumentService(config, reader=reader, camera_runner=camera.run_line,
                                   boards=BoardChecker(BOARDS, boards or Boards()),
                                   clock=clock or time.time, sleep=lambda s: None)


class OperationTest(unittest.TestCase):
    def setUp(self):
        self.camera = Camera()
        self.service = service(self.camera)

    def tearDown(self):
        self.camera.gate.set()
        self.service.close()

    def run_op(self, command, svc=None):
        svc = svc or self.service
        reply = svc.handle({"command": command})
        svc.tasks.join()
        return reply, svc.snapshot()

    def test_capabilities_announce_control(self):
        caps = self.service.snapshot()["capabilities"]
        self.assertFalse(caps["read_only"])
        self.assertTrue(caps["camera_control"] and caps["detector_control"])
        self.assertIn("camera.power_up", caps["commands"])
        self.assertIn("camera.read_temperature", caps["commands"])

    def test_power_up_sends_the_reviewed_sequence(self):
        reply, state = self.run_op("camera.power_up")
        self.assertTrue(reply["accepted"])
        self.assertEqual(self.camera.lines, [s.line for s in head.plan_power_up(head.Settings())])
        self.assertEqual(state["operation"]["state"], "completed")
        self.assertEqual(state["camera"]["power_state"], "configured_unsynced")
        self.assertEqual(len(state["operation"]["steps"]), 48)  # + card 5 ADC offset (2026-12-08)
        self.assertEqual(self.camera.lines[-1], "dsh gain 0 0 0 0 0 0")
        gain = state["camera"]["zlp_gain"]
        self.assertEqual((gain["words"], gain["source"], gain["ok"], gain["read_back"]), ([0] * 6, "power_up", True, False))

    def test_zlp_gain_is_unknown_until_sent(self):
        gain = self.service.snapshot()["camera"]["zlp_gain"]
        self.assertIsNone(gain["words"])
        self.assertEqual(gain["power_up_words"], [0] * 6)
        self.assertIn("camera.set_gain", self.service.snapshot()["capabilities"]["commands"])

    def test_set_gain_sends_only_the_gain_line(self):
        reply = self.service.handle({"command": "camera.set_gain", "words": [0xFFFFFFFF] * 6})
        self.service.tasks.join()
        state = self.service.snapshot()
        self.assertTrue(reply["accepted"])
        self.assertEqual(self.camera.lines, ["dsh gain " + " ".join(["0xFFFFFFFF"] * 6)])  # no resync
        self.assertEqual(state["operation"]["state"], "completed")
        gain = state["camera"]["zlp_gain"]
        self.assertEqual((gain["words"], gain["source"], gain["label"]), ([0xFFFFFFFF] * 6, "set_gain", "LOW (all 0xFFFFFFFF)"))

    def test_set_gain_failure_is_reported(self):
        self.camera.replies["dsh gain 0 0 0 0 0 0"] = (0, "Error: unknown command gain\n")
        self.service.handle({"command": "camera.set_gain", "words": [0] * 6})
        self.service.tasks.join()
        state = self.service.snapshot()
        self.assertEqual(state["operation"]["state"], "failed")
        self.assertFalse(state["camera"]["zlp_gain"]["ok"])
        self.assertIn("FAILED", state["camera"]["zlp_gain"]["label"])

    def test_set_gain_rejects_bad_words_and_other_parameters(self):
        for request in ({"command": "camera.set_gain"}, {"command": "camera.set_gain", "words": [0] * 5},
                        {"command": "camera.set_gain", "words": ["0xFFFFFFFF"] * 6},
                        {"command": "camera.set_gain", "words": [0] * 6, "line": "reboot"},
                        {"command": "camera.power_up", "words": [0] * 6}):
            reply = self.service.handle(request)
            self.assertFalse(reply["ok"], request)
        self.assertEqual(self.camera.lines, [])

    def test_gain_default_from_yaml_settings(self):
        svc = service(self.camera, doeels={"settings": {"zlp_gain_words": [0xFFFFFFFF] * 6}})
        try:
            self.run_op("camera.power_up", svc)
            self.assertEqual(self.camera.lines[-1], "dsh gain " + " ".join(["0xFFFFFFFF"] * 6))
        finally:
            svc.close()

    def test_resync_checks_both_boards(self):
        reply, state = self.run_op("detector.resync")
        self.assertEqual(state["operation"]["state"], "completed")
        self.assertTrue(state["detector"]["synchronized"])
        self.assertEqual(state["operation"]["steps"][-1]["name"], "HTG-940 rx_valid on enabled tiles")

    def test_resync_reports_unlocked_tiles_and_board_errors(self):
        rx = ~MASK & 0x3FFFFFFF & ~(1 << 27)
        svc = service(self.camera, Boards({"master": rx, "slave": None}))
        try:
            _, state = self.run_op("detector.resync", svc)
        finally:
            svc.close()
        self.assertEqual(state["operation"]["state"], "failed")
        self.assertFalse(state["detector"]["synchronized"])
        self.assertIn("master [27]", state["operation"]["error"])
        self.assertIn("no reply", state["operation"]["error"])

    def test_failed_fatal_step_stops_resync_without_board_check(self):
        self.camera.replies["dsh adc write all all 0x4D 0x0008"] = (0, "Error: ADC 3 not responding\n")
        _, state = self.run_op("detector.resync")
        self.assertEqual(len(self.camera.lines), 3)
        self.assertEqual(state["operation"]["state"], "failed")
        self.assertIsNone(state["detector"]["synchronized"])

    def test_one_operation_at_a_time_and_abort_between_steps(self):
        self.camera.block_on = "dsh tec stop"
        self.assertTrue(self.service.handle({"command": "camera.power_up"})["accepted"])
        deadline = time.monotonic() + 2
        while "dsh tec stop" not in self.camera.lines and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(self.service.handle({"command": "detector.resync"})["ok"])
        self.assertFalse(self.service.handle({"command": "camera.read_temperature"})["ok"])
        self.assertEqual(self.service.snapshot()["operation"]["step"], "TEC loop off")
        self.service.handle({"command": "operation.abort"})
        self.camera.gate.set()
        self.service.tasks.join()
        state = self.service.snapshot()
        self.assertEqual(self.camera.lines, ["start.sh", "dsh tec stop"])
        self.assertEqual(state["operation"]["state"], "failed")
        self.assertEqual(state["operation"]["error"], "aborted")

    def test_parameters_are_rejected(self):
        reply = self.service.handle({"command": "camera.power_up", "biasn": "1.0"})
        self.assertFalse(reply["ok"])
        self.assertEqual(self.camera.lines, [])

    def test_dry_run_mode_sends_nothing(self):
        config = {"mode": "doeels_dryrun", "readonly": {}, "doeels": BOARDS}
        svc = DoeelsInstrumentService(config, reader=HardwareReader({"camera": {"host": "camera-head"}}, self.camera.read),
                                      boards=BoardChecker(BOARDS, Boards()), sleep=lambda s: None)
        try:
            _, state = self.run_op("camera.power_up", svc)
        finally:
            svc.close()
        self.assertEqual(self.camera.lines, [])
        self.assertEqual(state["operation"]["state"], "completed")
        self.assertTrue(state["capabilities"]["dry_run"])

    def test_mode_from_doeels_block_with_supervisor_mode_readonly(self):
        config = {"mode": "hardware_readonly", "readonly": {}, "doeels": dict(BOARDS, mode="doeels_dryrun")}
        svc = DoeelsInstrumentService(config, reader=HardwareReader({"camera": {"host": "camera-head"}}, self.camera.read),
                                      boards=BoardChecker(BOARDS, Boards()), sleep=lambda s: None)
        try:
            self.assertEqual(svc.snapshot()["mode"], "doeels_dryrun")
        finally:
            svc.close()

    def test_board_entries_are_validated(self):
        with self.assertRaises(ValueError):
            BoardChecker({"boards": [{"name": "master", "ip": "192.168.1.128", "command": "rm -rf /"}]})

    def test_reads_still_work(self):
        _, state = self.run_op("camera.read_temperature")
        self.assertEqual(state["reads"]["temperature"]["status"], "ok")
        self.assertEqual(state["camera"]["temperature_c"], 54.6)


if __name__ == "__main__":
    unittest.main()
