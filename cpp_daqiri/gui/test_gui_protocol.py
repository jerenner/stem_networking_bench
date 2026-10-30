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
from stem_daq_gui import MainWindow, decode_product, operation_text, plan_alignment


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

    def test_small_camera_panel_can_scroll_to_bottom_on_every_page(self):
        host = QtWidgets.QWidget()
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
        host = QtWidgets.QWidget()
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
        host = QtWidgets.QWidget()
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
        host = QtWidgets.QWidget()
        host.requests = []
        host.send_control = lambda tag, request: host.requests.append(request)
        host.panel = MainWindow._instrument_tab(host)  # keep the returned widget alive
        return host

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

    def test_operation_text_lists_failed_steps(self):
        text = operation_text({"name": "detector.resync", "state": "failed", "error": "slave [3]",
                               "steps": [{"name": "ADC 0x04 0x0000", "ok": True},
                                         {"name": "HTG-940 rx_valid on enabled tiles", "ok": False}]})
        self.assertEqual(text, "detector.resync: failed (failed steps: HTG-940 rx_valid on enabled tiles)\nslave [3]")
        self.assertEqual(operation_text({}), "No instrument operation")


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
