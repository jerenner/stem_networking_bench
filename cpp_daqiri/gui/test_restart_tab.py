#!/usr/bin/env python3
"""Hardware-free tests of the Apply-on-restart tab: loading from the receiver, and staging only what changed."""

from __future__ import annotations

import copy
import os
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets
from mock_stem_daq import initial_state
from stem_daq_gui import MainWindow

YES = QtWidgets.QMessageBox.StandardButton.Yes
NO = QtWidgets.QMessageBox.StandardButton.No


def window() -> MainWindow:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    return MainWindow("tcp://127.0.0.1:59556", "tcp://127.0.0.1:59557", "stem/", 1.0, False)


class RestartTabTest(unittest.TestCase):
    def setUp(self) -> None:
        self.w = window()
        self.addCleanup(self.w.close)
        self.sent: list[tuple[str, dict]] = []
        self.w.send_control = lambda tag, request: self.sent.append((tag, request))
        self.state = initial_state("tcp://*:5556", "tcp://*:5557")

    def loaded(self) -> MainWindow:
        self.w.update_state(self.state, populate=True)
        self.assertIsNotNone(self.w.restart_baseline)
        return self.w

    def test_complete_state_loads_the_tab_and_takes_a_baseline(self) -> None:
        self.w.update_state(self.state, populate=True)
        self.assertTrue(self.w.initialized_from_state)
        self.assertIsNotNone(self.w.restart_baseline)
        self.assertEqual(self.w.restart_baseline["thinned_stream"]["total_refresh_hz"],
                         self.state["thinned_stream"]["total_refresh_hz"])

    def test_partial_state_does_not_mark_the_tab_as_loaded(self) -> None:
        broken = copy.deepcopy(self.state)
        del broken["thinned_stream"]["total_refresh_hz"]  # what a stopped supervisor can report
        self.w.update_state(broken, populate=True)  # must not raise
        self.assertFalse(self.w.initialized_from_state)
        self.assertIsNone(self.w.restart_baseline)
        self.w.update_state(self.state, populate=True)  # the next poll retries and succeeds
        self.assertTrue(self.w.initialized_from_state)
        self.assertIsNotNone(self.w.restart_baseline)

    def test_nothing_is_sent_before_the_tab_is_loaded(self) -> None:
        with mock.patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.w.stage_restart(True)
        self.assertEqual(self.sent, [])
        self.assertTrue(warning.called)

    def test_only_changed_fields_are_staged(self) -> None:
        w = self.loaded()
        flipped = not w.restart_dark.isChecked()  # the mock state may already have the dark on
        w.restart_dark.setChecked(flipped)
        w.restart_dark_path.setText("/data/darks/new.h5")
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=YES) as question:
            w.stage_restart(True)
        self.assertEqual(self.sent, [("stage_and_restart", {"command": "stage_restart", "updates": {
            "processor": {"subtract_dark_frame": flipped, "dark_frame_path": "/data/darks/new.h5"}}})])
        text = question.call_args[0][2]
        self.assertIn("processor.dark_frame_path", text)
        self.assertIn("/data/darks/new.h5", text)

    def test_declining_the_confirmation_sends_nothing(self) -> None:
        w = self.loaded()
        w.restart_dark_path.setText("/data/darks/new.h5")
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=NO):
            w.stage_restart(False)
        self.assertEqual(self.sent, [])

    def test_no_change_sends_nothing(self) -> None:
        w = self.loaded()
        with mock.patch.object(QtWidgets.QMessageBox, "information") as info:
            w.stage_restart(True)
        self.assertEqual(self.sent, [])
        self.assertTrue(info.called)

    def test_already_staged_settings_can_be_restarted_without_resending(self) -> None:
        w = self.loaded()
        w.last_state = {"acquisition": {"running": True, "restart_pending": True}}
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=YES):
            w.stage_restart(True)
        self.assertEqual(self.sent, [("restart", {"command": "restart"})])

    def test_stage_without_restart_uses_the_stage_tag(self) -> None:
        w = self.loaded()
        w.restart_noop.setChecked(not w.restart_noop.isChecked())
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=YES):
            w.stage_restart(False)
        self.assertEqual([t for t, _ in self.sent], ["stage"])
        self.assertEqual(list(self.sent[0][1]["updates"]), ["processor"])

    def test_starting_acquisition_reloads_the_tab(self) -> None:
        stopped = copy.deepcopy(self.state)
        stopped["acquisition"]["running"] = False
        stopped.get("supervisor", {}).update({"acquisition_running": False, "state": "stopped"})
        self.w.update_state(stopped, populate=True)
        self.w.restart_dark_path.setText("/typed/by/mistake.h5")
        running = copy.deepcopy(self.state)
        running["acquisition"]["running"] = True
        running.get("supervisor", {}).update({"acquisition_running": True, "state": "running"})
        self.w.update_state(running, populate=False)  # a plain poll, but the receiver just started
        self.assertNotEqual(self.w.restart_dark_path.text(), "/typed/by/mistake.h5")

    def test_sensor_map_dropdown_lists_the_receiver_maps_and_stages_the_choice(self) -> None:
        self.state["sensor_remap"] = {"name": "none", "enabled": False, "available": ["10c", "10c-site1-H5"]}
        w = self.loaded()
        items = [w.restart_sensor_map.itemText(i) for i in range(w.restart_sensor_map.count())]
        self.assertEqual(items, ["none", "10c", "10c-site1-H5"])
        self.assertEqual(w.restart_sensor_map.currentText(), "none")
        w.restart_sensor_map.setCurrentText("10c-site1-H5")
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=YES) as question:
            w.stage_restart(True)
        self.assertEqual(self.sent, [("stage_and_restart", {"command": "stage_restart", "updates": {
            "sensor_remap": {"map": "10c-site1-H5"}}})])
        self.assertIn("retake the dark", question.call_args[0][2])

    def test_sensor_map_not_in_the_receiver_file_is_refused(self) -> None:
        self.state["sensor_remap"] = {"name": "none", "enabled": False, "available": []}
        w = self.loaded()
        w.restart_sensor_map.addItem("10c-site1-H5")
        w.restart_sensor_map.setCurrentText("10c-site1-H5")
        with mock.patch.object(QtWidgets.QMessageBox, "warning") as warning, \
                mock.patch.object(QtWidgets.QMessageBox, "question", return_value=YES):
            w.stage_restart(True)
        self.assertEqual(self.sent, [])
        self.assertTrue(warning.called)

    def test_receiver_remapped_frames_disable_the_gui_map(self) -> None:
        w = self.loaded()
        name, column_map = w._active_column_map({"sensor_remap": {"name": "10c-site1-H5", "enabled": True}})
        self.assertEqual(name, "receiver:10c-site1-H5")
        self.assertEqual(len(column_map["columns"]), 3264)
        self.assertFalse(w.column_map.isEnabled())
        name, column_map = w._active_column_map({})
        self.assertTrue(w.column_map.isEnabled())
        self.assertEqual(name, w.column_map.currentText())

    def test_mode_switch_confirms_then_sends_the_requests_one_by_one(self) -> None:
        self.state["processor_state"] = {"always_float": True, "runtime_switchable": True, "subtract_dark_frame": False,
                                          "apply_blr_correction": False, "dark_loaded": False, "dark_path": ""}
        self.state["bad_pixel_filter"] = {"available": True, "enabled": True, "threshold": 0, "radius": 2, "candidates": 1,
                                          "replaced": 0, "frames_filtered": 0}
        w = self.loaded()
        self.assertIn("runtime switching", w.mode_badge.text())
        w.mode_combo.setCurrentIndex(w.mode_names.index("processed_bursts"))
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=YES) as question:
            w.switch_mode()
        self.assertIn("dark subtraction: off -> on", question.call_args[0][2])
        self.assertEqual([t for t, _ in self.sent], ["apply_mode"])               # only the first request so far
        self.assertIn("processor", self.sent[0][1])
        w.on_control_response("apply_mode", self.state)                          # accepted -> the next one goes out
        self.assertEqual([t for t, _ in self.sent], ["apply_mode", "apply_mode"])
        self.assertIn("thinned_stream", self.sent[1][1])

    def test_mode_switch_stops_at_a_refused_step(self) -> None:
        self.state["processor_state"] = {"always_float": True, "runtime_switchable": True, "subtract_dark_frame": False,
                                          "apply_blr_correction": False, "dark_loaded": False, "dark_path": ""}
        w = self.loaded()
        w.mode_combo.setCurrentIndex(w.mode_names.index("processed_bursts"))
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=YES):
            w.switch_mode()
        with mock.patch.object(QtWidgets.QMessageBox, "warning"):
            w.on_control_response("apply_mode", {"ok": False, "error": "refused"})
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(w._mode_queue, [])

    def test_sensor_map_list_follows_the_receiver_state_after_the_first_fill(self) -> None:
        w = self.loaded()                                         # first fill: the receiver reports no maps yet
        self.assertEqual([w.restart_sensor_map.itemText(i) for i in range(w.restart_sensor_map.count())], ["none"])
        later = copy.deepcopy(self.state)
        later["sensor_remap"] = {"name": "none", "enabled": False, "available": ["10c", "10c-site1-H5"]}
        w.update_state(later, populate=False)                     # a plain poll: the list must still fill in
        self.assertEqual([w.restart_sensor_map.itemText(i) for i in range(w.restart_sensor_map.count())],
                         ["none", "10c", "10c-site1-H5"])


if __name__ == "__main__":
    unittest.main()
