#!/usr/bin/env python3
"""Hardware-free protocol tests for the STEM DAQ console."""

from __future__ import annotations

import json
import os
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets
from mock_stem_daq import handle, initial_state
from stem_daq_gui import MainWindow, decode_product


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


if __name__ == "__main__":
    unittest.main()
