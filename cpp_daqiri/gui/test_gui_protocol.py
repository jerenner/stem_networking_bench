#!/usr/bin/env python3
"""Hardware-free protocol tests for the STEM DAQ console."""

from __future__ import annotations

import json
import threading
import time
import os
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets
from mock_stem_daq import handle, initial_state
from stem_daq_gui import MainWindow, decode_product, operation_text, plan_alignment, step_log_text


class InstrumentHost(QtWidgets.QWidget):
    """Exercise real instrument widgets without DAQ network workers."""

    _slow_control_page = MainWindow._slow_control_page
    _pending_slow_mask = MainWindow._pending_slow_mask
    _select_slow_board = MainWindow._select_slow_board
    _edit_slow_mask = MainWindow._edit_slow_mask
    _read_slow_control = MainWindow._read_slow_control
    _apply_slow_mask = MainWindow._apply_slow_mask
    _apply_slow_fault = MainWindow._apply_slow_fault
    _update_slow_control = MainWindow._update_slow_control
    _paint_slow_control = MainWindow._paint_slow_control


class ControlProtocolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.state = initial_state("tcp://*:5556", "tcp://*:5557")

    def test_runtime_controls_are_independent(self) -> None:
        response = handle(
            self.state,
            {
                "command": "set_runtime",
                "thinned_stream": {
                    "publishing": False,
                    "processing_stage": "dark_blr",
                    "total_refresh_hz": 7.5,
                },
                "burst_writer": {"action": "arm"},
            },
        )
        self.assertFalse(response["thinned_stream"]["publishing"])
        self.assertEqual(response["thinned_stream"]["processing_stage"], "dark_blr")
        self.assertEqual(response["thinned_stream"]["total_refresh_hz"], 7.5)
        self.assertTrue(response["burst_writer"]["armed"])

    def test_restart_staging_can_be_discarded(self) -> None:
        handle(
            self.state,
            {
                "command": "stage_restart",
                "updates": {
                    "processor": {"apply_blr_correction": False},
                    "stem_rx": {"payload_size": 8192},
                },
            },
        )
        self.assertTrue(self.state["acquisition"]["restart_pending"])
        self.assertFalse(
            self.state["pending_config"]["processor"]["apply_blr_correction"]
        )
        handle(self.state, {"command": "discard_restart"})
        self.assertFalse(self.state["acquisition"]["restart_pending"])
        self.assertTrue(
            self.state["pending_config"]["processor"]["apply_blr_correction"]
        )

    def test_persistent_supervisor_start_stop(self) -> None:
        response = handle(self.state, {"command": "stop_acquisition"})
        self.assertFalse(response["acquisition"]["running"])
        self.assertEqual(response["supervisor"]["state"], "stopped")
        response = handle(self.state, {"command": "start_acquisition"})
        self.assertTrue(response["acquisition"]["running"])
        self.assertEqual(response["supervisor"]["state"], "running")

    def test_mock_instrument_controls_and_scan_configuration(self) -> None:
        response = handle(self.state, {"command": "camera.power_up"})
        self.assertEqual(response["instrument"]["camera"]["power_state"], "ready")
        response = handle(self.state, {"command": "detector.resync"})
        self.assertTrue(response["instrument"]["detector"]["synchronized"])
        response = handle(
            self.state,
            {
                "command": "scan.configure",
                "scan": {"read_count": 2, "positions_x": 4, "rows": 8},
            },
        )
        self.assertEqual(response["instrument"]["scan"]["expected_frames"], 64)
        response = handle(self.state, {"command": "scan.start"})
        self.assertTrue(response["instrument"]["scan"]["running"])


class StreamProtocolTest(unittest.TestCase):
    def test_optional_payload_decoding(self) -> None:
        image = np.arange(12, dtype="<f4").reshape(3, 4)
        metadata = {
            "schema": "stem.thinned.v1",
            "height": 3,
            "width": 4,
            "parts": ["metadata", "sum"],
        }
        topic, decoded, arrays = decode_product(
            [b"stem/rx/0/corrected", json.dumps(metadata).encode(), image.tobytes()]
        )
        self.assertEqual(topic, "stem/rx/0/corrected")
        self.assertEqual(decoded["height"], 3)
        np.testing.assert_array_equal(arrays["sum"], image)
        self.assertFalse(arrays["sum"].flags.owndata)
        self.assertFalse(arrays["sum"].flags.writeable)


class InstrumentPanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_slow_masks_preserve_drafts_show_readback_and_never_enable_live_writes(self):
        host = InstrumentHost()
        requests = []
        host.send_control = lambda tag, request: requests.append(request)
        panel = MainWindow._instrument_tab(host)
        data = {
            "disable_mask": 0, "role": "master", "stalled": False, "frame_number": 12,
            "blocking_mask": 0, "sync_active_high": True,
            "inputs": [{"index": i, "enabled": True, "rx_valid": True, "fifo_empty": False,
                        "sync_raw": True, "synchronized": True, "blocking": False} for i in range(8)],
        }
        payload = {
            "enabled": True, "service_online": True, "mode": "emulated_readonly", "simulated": True,
            "capabilities": {"simulated_mask_write": True, "commands": ["detector.read_slow_control",
                                                                          "detector.set_input_mask"]},
            "slow_control": {"enabled": True, "boards": [
                {"board_id": i, "label": "Top" if i == 0 else "Bottom", "data": data,
                 "read": {"status": "ok", "stale": False, "simulated": True}, "mask_verified": None}
                for i in (0, 1)
            ]},
        }
        try:
            MainWindow._update_instrument(host, payload)
            self.assertTrue(host.slow_apply.isEnabled())
            self.assertIn("active-high (assumed)", host.slow_summary.text())
            host.slow_mask_boxes[6].setChecked(False)
            host.slow_mask_boxes[7].setChecked(False)
            MainWindow._update_instrument(host, payload)
            self.assertEqual(host._pending_slow_mask(), 0xC0)
            host.slow_apply.click()
            self.assertEqual(requests[-1], {"command": "detector.set_input_mask", "board_id": 0,
                                           "disable_mask": 0xC0})
            host.slow_board.setCurrentIndex(1)
            self.assertEqual(host._pending_slow_mask(), 0)
            host.slow_read.click()
            self.assertEqual(requests[-1], {"command": "detector.read_slow_control", "board_id": 1})
            host.slow_fault.setCurrentText("stalled")
            host.slow_fault_apply.click()
            self.assertEqual(requests[-1]["scenario"], "stalled")
            self.assertEqual(requests[-1]["board_id"], 1)
            payload["slow_control"]["boards"][1]["read"]["stale"] = True
            MainWindow._update_instrument(host, payload)
            self.assertFalse(host.slow_apply.isEnabled())
            payload["mode"] = "hardware_readonly"
            payload["slow_control"]["boards"][1]["read"]["stale"] = False
            MainWindow._update_instrument(host, payload)
            self.assertFalse(host.slow_apply.isEnabled())
            self.assertFalse(host.slow_fault_apply.isEnabled())
        finally:
            panel.close()
            host.close()

    def test_small_camera_panel_can_scroll_to_bottom_on_every_page(self):
        host = InstrumentHost()
        host.send_control = lambda *_: None
        panel = MainWindow._instrument_tab(host)
        try:
            self.assertIsInstance(panel, QtWidgets.QScrollArea)
            self.assertTrue(panel.widgetResizable())
            self.assertEqual(panel.horizontalScrollBarPolicy(),
                             QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            panel.resize(420, 260)
            panel.show()
            pages = panel.widget().findChild(QtWidgets.QTabWidget)
            layout = panel.widget().layout()
            bottom_note = layout.itemAt(layout.count() - 1).widget()
            for index in range(pages.count()):
                with self.subTest(page=pages.tabText(index)):
                    pages.setCurrentIndex(index)
                    self.app.processEvents()
                    scrollbar = panel.verticalScrollBar()
                    self.assertGreater(scrollbar.maximum(), 0)
                    scrollbar.setValue(scrollbar.maximum())
                    self.app.processEvents()
                    bottom = bottom_note.mapTo(panel.viewport(),
                                               QtCore.QPoint(0, bottom_note.height() - 1))
                    self.assertGreaterEqual(bottom.y(), 0)
                    self.assertLess(bottom.y(), panel.viewport().height())
        finally:
            panel.close()
            host.close()

    def test_emulated_service_is_explicitly_labeled(self):
        host = InstrumentHost()
        host.send_control = lambda *_: None
        panel = MainWindow._instrument_tab(host)
        try:
            MainWindow._update_instrument(host, {
                "enabled": True, "service_online": True, "mode": "emulated_readonly",
                "reads": {"temperature": {"status": "ok", "simulated": True}},
            })
            self.assertIn("emulated_readonly", host.instrument_badge.text())
            self.assertIn("SIMULATED", host.instrument_read_status["temperature"].text())
            self.assertTrue(host.instrument_read_buttons["camera.read_temperature"].isEnabled())
        finally:
            panel.close()
            host.close()

    def test_reads_work_without_acquisition_and_show_units_errors_and_capabilities(self):
        host = InstrumentHost()
        requests = []
        host.send_control = lambda tag, request: requests.append(request)
        panel = MainWindow._instrument_tab(host)
        payload = {
            "enabled": True, "service_online": True, "mode": "hardware_readonly",
            "capabilities": {"read_only": True, "commands": ["camera.read_temperature", "camera.read_biases"]},
            "camera": {"temperatures": {"Q3": {"value": 198.86, "unit": "C", "valid": False}},
                       "biases": {"BIASN": {"value": .4, "unit": "mA"}}},
            "reads": {"temperature": {"status": "error", "stale": True, "error": "SSH timed out"}},
            "operation": {"state": "completed"},
        }
        try:
            MainWindow._update_instrument(host, payload)
            self.assertTrue(host.instrument_read_buttons["camera.read_temperature"].isEnabled())
            self.assertFalse(host.instrument_read_buttons["detector.read_link_status"].isEnabled())
            self.assertIn("suspect", host.instrument_temperature_table.item(0, 1).text())
            self.assertEqual(host.instrument_biases_table.item(0, 1).text(), "0.4 mA")
            self.assertIn("SSH timed out", host.instrument_read_status["temperature"].text())
            host.instrument_read_buttons["camera.read_temperature"].click()
            self.assertEqual(requests, [{"command": "camera.read_temperature"}])
            payload["operation"]["state"] = "running"
            MainWindow._update_instrument(host, payload)
            self.assertFalse(host.instrument_read_buttons["camera.read_biases"].isEnabled())
        finally:
            panel.close()
            host.close()


class CameraControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    DOEELS = {
        "enabled": True, "service_online": True, "mode": "doeels_hardware",
        "capabilities": {"read_only": False, "dry_run": False, "commands": [
            "camera.read_temperature", "camera.read_biases", "camera.power_up", "camera.power_down",
            "detector.resync", "operation.abort"]},
        "camera": {"power_state": "configured_unsynced", "power_state_source": "commanded"},
        "detector": {"boards": [{"name": "master", "status": "ready"}, {"name": "slave", "status": "ready"}]},
        "operation": {"state": "completed"},
    }

    def panel(self):
        host = InstrumentHost()  # the instrument tab also builds the slow-control page
        host.requests = []
        host.send_control = lambda tag, request: host.requests.append(request)
        host.panel = MainWindow._instrument_tab(host)  # keep the returned widget alive
        return host

    GAIN = {"words": None, "label": "unknown", "source": "", "sent_at": None, "ok": None, "read_back": False,
            "power_up_words": [0] * 6, "power_up_label": "HIGH (all 0)"}

    def with_gain(self, gain=None, commands_extra=("camera.set_gain",)):
        state = json.loads(json.dumps(self.DOEELS))
        state["capabilities"]["commands"] += list(commands_extra)
        state["camera"]["zlp_gain"] = dict(self.GAIN, **(gain or {}))
        return state

    def test_zlp_gain_status_and_apply_enabled_only_with_set_gain(self):
        host = self.panel()
        MainWindow._update_instrument(host, self.with_gain())
        self.assertTrue(host.zlp_gain_apply.isEnabled())
        self.assertIn("unknown (not sent", host.zlp_gain_status.text())
        self.assertIn("power-up sends HIGH (all 0)", host.zlp_gain_status.text())
        self.assertIn("not read back", host.zlp_gain_status.text())
        MainWindow._update_instrument(host, self.with_gain({"words": [0xFFFFFFFF] * 6, "label": "LOW (all 0xFFFFFFFF)",
                                                            "source": "set_gain", "sent_at": 1.7e9, "ok": True}))
        self.assertIn("last sent: LOW (all 0xFFFFFFFF) by Apply", host.zlp_gain_status.text())
        MainWindow._update_instrument(host, dict(self.DOEELS))  # older service: no camera.set_gain
        self.assertFalse(host.zlp_gain_apply.isEnabled())
        self.assertIn("not reported", host.zlp_gain_status.text())

    def test_zlp_gain_apply_sends_checked_words_after_confirmation(self):
        host = self.panel()
        MainWindow._update_instrument(host, self.with_gain())
        yes, no = QtWidgets.QMessageBox.StandardButton.Yes, QtWidgets.QMessageBox.StandardButton.No
        host.zlp_gain_preset.setCurrentIndex(host.zlp_gain_preset.findData("low"))
        self.assertFalse(host.zlp_gain_words.isEnabled())
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=no):
            host.zlp_gain_apply.click()
        self.assertEqual(host.requests, [])
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=yes) as asked:
            host.zlp_gain_apply.click()
        self.assertIn("no ADC resync", asked.call_args[0][2])
        self.assertEqual(host.requests, [{"command": "camera.set_gain", "words": [0xFFFFFFFF] * 6}])
        host.zlp_gain_preset.setCurrentIndex(host.zlp_gain_preset.findData("custom"))
        self.assertTrue(host.zlp_gain_words.isEnabled())
        host.zlp_gain_words.setText("0 0 0xFFFFFFFF 0 0")  # five words
        with mock.patch.object(QtWidgets.QMessageBox, "warning") as warned, \
                mock.patch.object(QtWidgets.QMessageBox, "question", return_value=yes):
            host.zlp_gain_apply.click()
        self.assertIn("need 6 words", warned.call_args[0][2])
        host.zlp_gain_words.setText("0 0 0xFFFFFFFF 0 0 16")
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=yes):
            host.zlp_gain_apply.click()
        self.assertEqual(host.requests[-1], {"command": "camera.set_gain", "words": [0, 0, 0xFFFFFFFF, 0, 0, 16]})

    def test_mock_camera_control_gain(self):
        from mock_stem_daq import enable_camera_control
        state = initial_state("tcp://127.0.0.1:1", "tcp://127.0.0.1:2")
        enable_camera_control(state)
        handle(state, {"command": "camera.power_up"})
        self.assertEqual(state["instrument"]["camera"]["zlp_gain"]["source"], "power_up")
        handle(state, {"command": "camera.set_gain", "words": [0xFFFFFFFF] * 6})
        gain = state["instrument"]["camera"]["zlp_gain"]
        self.assertEqual((gain["words"], gain["label"]), ([0xFFFFFFFF] * 6, "LOW (all 0xFFFFFFFF)"))
        for bad in ({"command": "camera.set_gain", "words": [0] * 5},
                    {"command": "camera.set_gain", "words": ["0"] * 6},
                    {"command": "camera.set_gain", "words": [0] * 6, "line": "x"}):
            with self.assertRaises(ValueError):
                handle(state, bad)

    def test_group_shown_only_for_a_service_with_operations(self):
        host = self.panel()
        MainWindow._update_instrument(host, dict(self.DOEELS))
        self.assertFalse(host.camera_control.isHidden())
        self.assertTrue(host.camera_buttons["detector.resync"].isEnabled())
        self.assertFalse(host.camera_abort_button.isEnabled())
        self.assertIn("slave ready", host.camera_state_label.text())
        readonly = dict(self.DOEELS, mode="hardware_readonly",
                        capabilities={"read_only": True, "commands": ["camera.read_temperature"]})
        MainWindow._update_instrument(host, readonly)
        self.assertTrue(host.camera_control.isHidden())

    def test_busy_service_disables_operations_and_enables_abort(self):
        host = self.panel()
        busy = dict(self.DOEELS, operation={"name": "camera.power_up", "state": "running",
                                            "completed_steps": 4, "total_steps": 46, "step": "bias avdd 2.5"})
        MainWindow._update_instrument(host, busy)
        self.assertFalse(host.camera_buttons["camera.power_up"].isEnabled())
        self.assertTrue(host.camera_abort_button.isEnabled())
        self.assertEqual(host.instrument_operation.text(), "camera.power_up: running, step 5/46: bias avdd 2.5")
        host.camera_abort_button.click()
        self.assertEqual(host.requests, [{"command": "operation.abort"}])

    def test_dry_run_is_labelled(self):
        host = self.panel()
        dry = dict(self.DOEELS, capabilities=dict(self.DOEELS["capabilities"], dry_run=True))
        MainWindow._update_instrument(host, dry)
        self.assertIn("DRY RUN", host.camera_control.title())

    def test_step_log_shows_steps_errors_and_known_replies(self):
        text = step_log_text({"name": "camera.power_up", "id": "op-00003", "state": "running", "step": "bias avdd 2.5",
                              "steps": [{"name": "start.sh", "ok": True, "seconds": 33.1, "detail": "exit 0 (not checked)"},
                                        {"name": "ADC phase -9000.0 ps", "ok": True, "seconds": 1.1, "detail": "ok",
                                         "reply": "Error: soft reset 255(-2)"}]})
        self.assertIn(" 1 ok    33.1s  start.sh  [exit 0 (not checked)]", text)
        self.assertIn("reply: Error: soft reset 255(-2)", text)
        self.assertTrue(text.endswith("... bias avdd 2.5"))

    def test_operation_text_lists_failed_steps(self):
        text = operation_text({"name": "detector.resync", "state": "failed", "error": "slave [3]",
                               "steps": [{"name": "ADC 0x04 0x0000", "ok": True},
                                         {"name": "HTG-940 rx_valid on enabled tiles", "ok": False}]})
        self.assertEqual(text, "detector.resync: failed (failed steps: HTG-940 rx_valid on enabled tiles)\nslave [3]")
        self.assertEqual(operation_text({}), "No instrument operation")


class BoardJobTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def window(self):
        w = MainWindow("tcp://127.0.0.1:1", "tcp://127.0.0.1:2", "stem/", 1.0, True,
                       {"host": "x", "repo": "x", "archive_dir": "x", "container_dir": "x"}, None)
        w.board_options = {"master": ("h", "ip"), "slave": ("h", "ip"), "daq_server": "localhost", "receivers": []}
        w._board_ops = lambda board, *ops: [{"0x0420": 0}]
        w._show_board_status = lambda status, t: None
        self.addCleanup(w.close)
        return w

    def test_pasted_mask_with_invisible_characters_is_read(self):
        w = self.window()
        w.board_mask.setText("\u200b0x03f00000\u00a0 ")
        self.assertEqual(w._board_mask_value(), 0x03F00000)
        w.board_mask.setText("03f00000")
        self.assertIsNone(w._board_mask_value())
        fresh = MainWindow("tcp://127.0.0.1:1", "tcp://127.0.0.1:2", "stem/", 1.0, True, None, None)
        self.addCleanup(fresh.close)
        self.assertEqual(fresh.board_mask.text(), "0")  # default since 2026-11-02: nothing always disabled, Auto mask discovers
        self.assertEqual(fresh._board_mask_value(), 0)

    def test_user_job_during_refresh_is_queued_then_run(self):
        w = self.window()
        ran = []
        w.board_busy, w.board_busy_title = True, ""  # a silent refresh is running
        w._board_job("Full bring-up", lambda log: ran.append(1))
        self.assertIsNotNone(w.board_pending)
        self.assertIn("queued: Full bring-up", w.board_log.toPlainText())
        w.on_board_result({"kind": "done", "title": "", "ok": True, "status": {}, "t": 0})
        self.assertIsNone(w.board_pending)
        deadline = time.monotonic() + 2
        while not ran and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(ran, [1])

    def test_user_job_during_another_user_job_is_refused_visibly(self):
        w = self.window()
        w.board_busy, w.board_busy_title = True, "Align frames"
        w._board_job("Full bring-up", lambda log: None)
        self.assertIsNone(w.board_pending)
        self.assertIn("not started: Full bring-up (busy with Align frames)", w.board_log.toPlainText())

    def test_badge_follows_a_user_job(self):
        w = self.window()
        gate = threading.Event()
        w._board_job("Full bring-up", lambda log: (log("ADC resync"), gate.wait(2)))
        self.assertEqual(w.board_job_badge.text(), "FULL BRING-UP RUNNING")
        deadline = time.monotonic() + 2
        while "ADC resync" not in w.board_job_detail.text() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(0.01)
        self.assertEqual(w.board_job_detail.text(), "ADC resync")
        gate.set()
        while w.board_busy and time.monotonic() < deadline + 2:
            self.app.processEvents(); time.sleep(0.01)
        self.assertTrue(w.board_job_badge.text().startswith("FULL BRING-UP DONE"))

    def test_refresh_does_not_disable_buttons(self):
        w = self.window()
        for button in w.board_buttons:
            button.setEnabled(True)
        w._board_job("", lambda log: time.sleep(0.2))
        self.assertTrue(all(button.isEnabled() for button in w.board_buttons))


def link_rows(positions: dict[int, int], conf: float = 3.0, edges: dict | None = None) -> list[dict]:
    return [
        {"link": link, "pos": pos, "period": 2048 if link < 6 else 8192, "conf": conf,
         "edge": (edges or {}).get(link, pos)}
        for link, pos in positions.items()
    ]


def all_but(*links: int) -> int:
    return 0x3FFFFFFF & ~sum(1 << link for link in links)


class AlignmentPlanTest(unittest.TestCase):
    def test_power_cycle_case_uses_core_as_reference_for_zlp(self) -> None:
        # 2026-10-30 after a power cycle: CORE ~+1690..+1703, ZLP reported mod 2048 (-355 == +1693)
        positions = {0: -355, 3: -350, 6: 1696, 7: 1690, 16: 1702, 29: 1702}
        plan = plan_alignment(link_rows(positions), [0] * 30, all_but(*positions))
        self.assertEqual(plan["problems"], [])
        self.assertFalse(plan["aligned"])
        self.assertEqual(plan["offsets"][0], 1693)
        self.assertEqual(plan["coarse"], 1690)
        self.assertEqual([plan["deskew"][link] for link in positions], [3, 8, 6, 0, 12, 12])

    def test_current_deskew_counts_and_aligned_board_is_reported(self) -> None:
        deskew = [0] * 30
        deskew[7] = 5
        plan = plan_alignment(link_rows({6: 0, 7: 1, 8: -1}), deskew, all_but(6, 7, 8))
        self.assertTrue(plan["aligned"])
        self.assertEqual(plan["coarse"], 8191)  # minimum intrinsic -1: drop 8191 = move 1 later
        self.assertEqual(plan["deskew"][6:9], [1, 7, 0])

    def test_unreliable_or_missing_links_are_reported(self) -> None:
        rows = link_rows({6: 4, 7: 9}, conf=1.2, edges={6: 4, 7: 40})
        plan = plan_alignment(rows, [0] * 30, all_but(6, 7, 8))
        self.assertIn("l8 enabled but no data", plan["problems"])
        self.assertTrue(any(p.startswith("l7 unreliable") for p in plan["problems"]))
        self.assertFalse(any(p.startswith("l6") for p in plan["problems"]))

    def test_wrap_around_frame_edge(self) -> None:
        plan = plan_alignment(link_rows({6: 4095, 7: -4095}), [0] * 30, all_but(6, 7))
        self.assertEqual(plan["problems"], [])
        self.assertEqual(sorted(plan["offsets"].values()), [4095, 4097])
        self.assertEqual(plan["deskew"][6:8], [0, 2])

    def test_deskew_range_is_checked(self) -> None:
        plan = plan_alignment(link_rows({6: 0, 7: 100}), [0] * 30, all_but(6, 7))
        self.assertTrue(any("deskew above 63" in p for p in plan["problems"]))


if __name__ == "__main__":
    unittest.main()
