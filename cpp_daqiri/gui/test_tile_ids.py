#!/usr/bin/env python3
"""Hardware-free tests for scripts/tile_ids.py (FPGA mask <-> receiver expected_tile_ids)."""

from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "scripts")))
sys.path.insert(0, HERE)

import tile_ids  # noqa: E402
from mock_stem_daq import handle, initial_state  # noqa: E402

ALL = tile_ids.ALL_TILES


class MaskIdTest(unittest.TestCase):
    def test_nothing_masked_is_all_sixty(self) -> None:
        ids = tile_ids.expected_tile_ids(0, 0)
        self.assertEqual(ids, list(range(30)) + list(range(128, 158)))

    def test_current_bench_mask(self) -> None:
        ids = tile_ids.expected_tile_ids(0x03F00000, 0x03F00000)  # tiles 20-25 on both boards
        self.assertEqual(len(ids), 48)
        for t in range(20, 26):
            self.assertNotIn(t, ids)
            self.assertNotIn(128 + t, ids)
        self.assertIn(19, ids)
        self.assertIn(128 + 26, ids)

    def test_boards_differ(self) -> None:
        ids = tile_ids.expected_tile_ids(1 << 3, 1 << 7)
        self.assertNotIn(3, ids)
        self.assertIn(131, ids)
        self.assertNotIn(135, ids)
        self.assertIn(7, ids)

    def test_everything_masked(self) -> None:
        self.assertEqual(tile_ids.expected_tile_ids(ALL, ALL), [])

    def test_roundtrip(self) -> None:
        for master, slave in ((0, 0), (0x03F00000, 0x03F00000), (0x1234567 & ALL, 0x0F0F0F0 & ALL), (ALL, 0)):
            self.assertEqual(tile_ids.masks_from_ids(tile_ids.expected_tile_ids(master, slave)), (master, slave))

    def test_masks_from_ids_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            tile_ids.masks_from_ids([1, 1])
        with self.assertRaises(ValueError):
            tile_ids.masks_from_ids([30])
        with self.assertRaises(ValueError):
            tile_ids.masks_from_ids([158])

    def test_unlocked_mask_adds_tiles_without_lock(self) -> None:
        # tiles 20-25 masked, tile 3 and 27 are enabled but have no rx_valid
        rx_valid = ALL & ~(1 << 3) & ~(1 << 27) & ~0x03F00000
        got = tile_ids.unlocked_mask(0x03F00000, rx_valid)
        self.assertEqual(got, 0x03F00000 | (1 << 3) | (1 << 27))
        self.assertEqual(tile_ids.unlocked_mask(0, ALL), 0)


class DiscoverTest(unittest.TestCase):
    def test_each_board_gets_its_own_unlocked_tiles(self) -> None:
        base = 0x03F00000
        rx = {"master": ALL & ~base & ~(1 << 3), "slave": ALL & ~base & ~(1 << 27) & ~(1 << 5)}
        got = tile_ids.discover_masks(base, rx)
        self.assertEqual(got["master"], base | (1 << 3))
        self.assertEqual(got["slave"], base | (1 << 27) | (1 << 5))

    def test_all_locked_keeps_the_base_mask(self) -> None:
        got = tile_ids.discover_masks(0x03F00000, {"master": ALL, "slave": ALL})
        self.assertEqual(got, {"master": 0x03F00000, "slave": 0x03F00000})

    def test_empty_base_discovers_everything(self) -> None:
        got = tile_ids.discover_masks(0, {"master": 0x000FFFFF, "slave": ALL & ~0x03F00000})
        self.assertEqual(got["master"], ALL & ~0x000FFFFF)
        self.assertEqual(got["slave"], 0x03F00000)

    def test_nothing_locked_on_a_board_is_an_error(self) -> None:
        with self.assertRaises(RuntimeError) as caught:
            tile_ids.discover_masks(0x03F00000, {"master": ALL, "slave": 0x03F00000})  # slave: only masked tiles "valid"
        self.assertIn("slave", str(caught.exception))
        with self.assertRaises(RuntimeError):
            tile_ids.discover_masks(0, {"master": 0, "slave": ALL})

    def test_locked_masked_tiles_do_not_count_as_locked(self) -> None:
        # rx_valid on a tile that is in the base mask must not satisfy the "something locked" guard
        with self.assertRaises(RuntimeError):
            tile_ids.discover_masks(0x03F00000, {"master": ALL, "slave": 0x03F00000})

    def test_everything_masked_in_base_is_not_an_error(self) -> None:
        self.assertEqual(tile_ids.discover_masks(ALL, {"master": 0, "slave": 0}), {"master": ALL, "slave": ALL})

    def test_mask_feeds_the_receiver_ids(self) -> None:
        base = 0x03F00000
        got = tile_ids.discover_masks(base, {"master": ALL & ~base & ~(1 << 3), "slave": ALL & ~base})
        ids = tile_ids.expected_tile_ids(got["master"], got["slave"])
        self.assertNotIn(3, ids)
        self.assertIn(131, ids)
        self.assertEqual(len(ids), 47)


class FakeReceiver:
    """Control endpoint stand-in that records requests; scripted replies per command."""

    def __init__(self, running=True, stage_ok=True, restart_ok=True, come_back_after=2):
        self.requests, self.running, self.stage_ok, self.restart_ok = [], running, stage_ok, restart_ok
        self.come_back_after, self.state_calls_after_restart, self.restarted = come_back_after, 0, False

    def __call__(self, request):
        self.requests.append(request)
        command = request["command"]
        if command == "get_state":
            if self.restarted:
                self.state_calls_after_restart += 1
                if self.state_calls_after_restart <= self.come_back_after:
                    raise ConnectionError("control endpoint down")
            return {"ok": True, "acquisition": {"running": self.running, "restart_requested": False}}
        if command == "stage_restart":
            return {"ok": self.stage_ok, "error": None if self.stage_ok else "bad ids"}
        if command == "restart":
            self.restarted = self.restart_ok
            return {"ok": self.restart_ok, "error": None if self.restart_ok else "no restart"}
        return {"ok": True}

    def commands(self):
        return [r["command"] for r in self.requests]


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class SyncTest(unittest.TestCase):
    def run_sync(self, receiver, masks=None, timeout=90.0):
        masks = masks or {"master": 0x03F00000, "slave": 0x03F00000}
        clock, lines = FakeClock(), []
        result = tile_ids.sync_receiver_tiles(
            lambda board: masks[board], receiver, lines.append, sleep=clock.sleep, now=clock.now, timeout=timeout
        )
        return result, lines

    def test_stages_then_restarts_with_the_right_ids(self) -> None:
        receiver = FakeReceiver()
        ids, lines = self.run_sync(receiver)
        self.assertEqual(len(ids), 48)
        stage = next(r for r in receiver.requests if r["command"] == "stage_restart")
        self.assertEqual(stage["updates"], {"stem_rx": {"expected_tile_ids": ids},
                                            "burst_writer": {"processing_stage": "raw"}})
        order = receiver.commands()
        self.assertLess(order.index("stage_restart"), order.index("restart"))
        self.assertNotIn("discard_restart", order)
        self.assertTrue(any("retake the dark" in line for line in lines))

    def test_master_only_expects_only_master_tiles_and_never_reads_the_slave(self) -> None:
        receiver, clock, lines, read = FakeReceiver(), FakeClock(), [], []

        def read_mask(board):
            read.append(board)
            return 0x03F00000

        ids = tile_ids.sync_receiver_tiles(
            read_mask, receiver, lines.append, sleep=clock.sleep, now=clock.now, boards=("master",)
        )
        self.assertEqual(read, ["master"])
        self.assertEqual(ids, list(range(0, 20)) + list(range(26, 30)))
        self.assertTrue(all(i < 128 for i in ids))
        self.assertTrue(any("only master in use" in line for line in lines))

    def test_not_running_changes_nothing(self) -> None:
        receiver = FakeReceiver(running=False)
        ids, lines = self.run_sync(receiver)
        self.assertEqual(ids, [])
        self.assertEqual(receiver.commands(), ["get_state"])
        self.assertTrue(any("NOT updated" in line for line in lines))

    def test_all_masked_is_an_error(self) -> None:
        receiver = FakeReceiver()
        with self.assertRaises(RuntimeError):
            self.run_sync(receiver, masks={"master": ALL, "slave": ALL})
        self.assertEqual(receiver.requests, [])

    def test_rejected_stage_raises_and_does_not_restart(self) -> None:
        receiver = FakeReceiver(stage_ok=False)
        with self.assertRaises(RuntimeError):
            self.run_sync(receiver)
        self.assertNotIn("restart", receiver.commands())

    def test_rejected_restart_discards_staged_changes(self) -> None:
        receiver = FakeReceiver(restart_ok=False)
        with self.assertRaises(RuntimeError):
            self.run_sync(receiver)
        self.assertEqual(receiver.commands()[-1], "discard_restart")

    def test_receiver_never_comes_back(self) -> None:
        receiver = FakeReceiver(come_back_after=10**6)
        with self.assertRaises(RuntimeError) as caught:
            self.run_sync(receiver, timeout=20.0)
        self.assertIn("did not come back", str(caught.exception))
        self.assertEqual(receiver.commands()[-1], "discard_restart")

    def test_against_the_mock_daq_server(self) -> None:
        state = initial_state("tcp://*:5556", "tcp://*:5557")

        def call(request):
            reply = handle(state, request)
            return reply if isinstance(reply, dict) else __import__("json").loads(reply)

        clock, lines = FakeClock(), []
        ids = tile_ids.sync_receiver_tiles(
            lambda board: 0x03F00000, call, lines.append, sleep=clock.sleep, now=clock.now
        )
        self.assertEqual(len(ids), 48)
        self.assertTrue(state["acquisition"]["running"])
        self.assertFalse(state["acquisition"]["restart_pending"])


if __name__ == "__main__":
    unittest.main()
