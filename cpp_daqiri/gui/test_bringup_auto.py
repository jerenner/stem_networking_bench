#!/usr/bin/env python3
"""Hardware-free test of the Full bring-up auto mask: the real GUI method with simulated boards."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets
from stem_daq_gui import ALL_TILES, MainWindow

BASE = 0x03F00000


def window() -> MainWindow:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    return MainWindow("tcp://127.0.0.1:59556", "tcp://127.0.0.1:59557", "stem/", 1.0, False)


class BringupAutoMaskTest(unittest.TestCase):
    def run_bringup(self, rx_valid: dict[str, int], auto: bool, sync: bool = False):
        w = window()
        self.addCleanup(w.close)
        applied: dict[str, list[int]] = {"master": [], "slave": []}
        log: list[str] = []

        def board_ops(board, *ops):
            out = []
            for op in ops:
                if op == "read:0x0421":
                    out.append(rx_valid[board])
                elif op.startswith("mask:"):
                    applied[board].append(int(op[5:], 0))
                    out.append(applied[board][-1])
                else:
                    out.append(0)
            return out

        w._require_mask = lambda action: BASE
        w._board_confirm = lambda title, text: True
        w._ping_paths = lambda log_fn: None
        w._instrument_resync = lambda log_fn: None
        w._restart_and_link = lambda log_fn: None
        w._sync_receiver_tiles = lambda log_fn: log_fn("sync called")
        w._board_ops = board_ops
        w._board_job = lambda title, steps: steps(log.append)
        w.last_state = {"instrument": {"capabilities": {"commands": ["detector.resync"]}}}
        w.board_bringup_align.setChecked(False)
        w.board_bringup_auto.setChecked(auto)
        w.board_bringup_sync.setChecked(sync)
        error = None
        try:
            w.board_full_bringup()
        except RuntimeError as caught:
            error = caught
        return applied, log, error

    def test_defaults_are_mask_zero_auto_and_sync_on(self) -> None:
        w = window()
        self.addCleanup(w.close)
        self.assertEqual(w.board_mask.text(), "0")
        self.assertTrue(w.board_bringup_auto.isChecked())
        self.assertTrue(w.board_bringup_sync.isChecked())

    def test_all_locked_applies_the_typed_mask_to_both(self) -> None:
        good = ALL_TILES & ~BASE
        applied, log, error = self.run_bringup({"master": good, "slave": good}, auto=False)
        self.assertIsNone(error)
        self.assertEqual(applied["master"][-1], BASE)
        self.assertEqual(applied["slave"][-1], BASE)

    def test_unlocked_tile_without_auto_still_fails_and_leaves_all_masked(self) -> None:
        good = ALL_TILES & ~BASE
        applied, log, error = self.run_bringup({"master": good & ~(1 << 3), "slave": good}, auto=False)
        self.assertIsNotNone(error)
        self.assertIn("not locked after 3 resyncs", str(error))
        self.assertEqual(applied["master"], [ALL_TILES])
        self.assertEqual(applied["slave"], [ALL_TILES])

    def test_auto_masks_unlocked_tiles_per_board(self) -> None:
        good = ALL_TILES & ~BASE
        applied, log, error = self.run_bringup(
            {"master": good & ~(1 << 3), "slave": good & ~(1 << 27) & ~(1 << 5)}, auto=True
        )
        self.assertIsNone(error)
        self.assertEqual(applied["master"][-1], BASE | (1 << 3))
        self.assertEqual(applied["slave"][-1], BASE | (1 << 27) | (1 << 5))
        text = "\n".join(log)
        self.assertIn("master: auto-masked tiles 3", text)
        self.assertIn("slave: auto-masked tiles 5,27", text)
        self.assertIn("receiver still expects the old tile list", text)

    def test_auto_with_sync_syncs_the_receiver_and_has_no_reminder(self) -> None:
        good = ALL_TILES & ~BASE
        applied, log, error = self.run_bringup({"master": good & ~(1 << 3), "slave": good}, auto=True, sync=True)
        self.assertIsNone(error)
        self.assertIn("sync called", log)
        self.assertNotIn("receiver still expects", "\n".join(log))

    def test_auto_refuses_when_a_board_has_nothing_locked(self) -> None:
        good = ALL_TILES & ~BASE
        applied, log, error = self.run_bringup({"master": good, "slave": 0}, auto=True)
        self.assertIsNotNone(error)
        self.assertIn("slave", str(error))
        self.assertEqual(applied["slave"], [ALL_TILES])  # nothing auto-applied; boards stay fully masked

    def test_auto_with_everything_locked_changes_nothing(self) -> None:
        good = ALL_TILES & ~BASE
        applied, log, error = self.run_bringup({"master": good, "slave": good}, auto=True)
        self.assertIsNone(error)
        self.assertEqual((applied["master"][-1], applied["slave"][-1]), (BASE, BASE))
        self.assertNotIn("receiver still expects", "\n".join(log))


if __name__ == "__main__":
    unittest.main()
