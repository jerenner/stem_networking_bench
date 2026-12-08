#!/usr/bin/env python3
"""Hardware-free tests for the DM extension (column map + ops sidecar). Run: python -m unittest test_dm_ext"""

import copy
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import stem_column_map as cm  # noqa: E402
import stem_ops_sidecar as ops  # noqa: E402


class ColumnMapTests(unittest.TestCase):
    def test_default_map_loads_and_is_permutation_like(self):
        maps = cm.load_column_maps()
        self.assertIn("10c", maps)
        self.assertNotIn("H2r5Z-10c", maps)  # hidden in the GUI
        self.assertEqual(len(maps["10c"]["columns"]), 3264)

    def test_shape_passthrough_and_output_shape(self):
        m = cm.load_column_maps()["10c"]
        small = np.zeros((4, 4), dtype=np.float32)
        self.assertIs(cm.apply_column_map(small, m), small)
        out = cm.apply_column_map(np.zeros(cm.FRAME_SHAPE, np.float32), m)
        self.assertEqual(out.shape, (1024, 3264))

    def test_columns_follow_map_without_rowops(self):
        m = {"columns": np.array([5, 3, 1]), "row_ops": {}}
        img = np.zeros(cm.FRAME_SHAPE, np.float32)
        img[:, 5], img[:, 3], img[:, 1] = 50, 30, 10
        out = cm.apply_column_map(img, m)
        self.assertEqual([out[0, 0], out[0, 1], out[0, 2]], [50, 30, 10])

    def test_vflip_and_zlp_average(self):
        img = np.zeros(cm.FRAME_SHAPE, np.float32)
        img[:, 0] = np.arange(1024)
        out = cm.apply_column_map(img, {"columns": np.array([0, 1]), "row_ops": {"V": np.array([0])}})
        self.assertEqual(out[0, 0], 1023)
        self.assertEqual(out[1023, 0], 0)
        img = np.zeros(cm.FRAME_SHAPE, np.float32)
        for k in range(4):
            img[:, k * 192] = k  # same ZLP column in 4 passes
        out = cm.apply_column_map(img, {"columns": np.array([0]), "zlp_sum_passes": True})
        self.assertAlmostEqual(float(out[0, 0]), 1.5)

    def test_select_map(self):
        self.assertIsNone(cm.select_map("Off"))
        self.assertIsNone(cm.select_map("nonsense"))
        self.assertIsNotNone(cm.select_map("10c"))

    def test_identical_to_qt_gui_function_when_importable(self):
        gui_dir = os.path.abspath(os.path.join(HERE, "..", "gui"))
        sys.path.insert(0, gui_dir)
        try:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            import stem_daq_gui as gui
        except Exception as error:  # no Qt in this interpreter
            self.skipTest(f"Qt GUI not importable here: {error}")
        finally:
            sys.path.remove(gui_dir)
        rng = np.random.default_rng(1)
        img = rng.random(cm.FRAME_SHAPE, dtype=np.float32)
        for name, gui_map in gui.COLUMN_MAPS.items():
            if name not in cm.load_column_maps():
                continue
            np.testing.assert_array_equal(cm.apply_column_map(img, cm.load_column_maps()[name]),
                                          gui.apply_column_map(img, gui_map), err_msg=name)


def merge(target, update):
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            merge(target[k], v)
        else:
            target[k] = copy.deepcopy(v)


class FakeRx:
    def __init__(self, running=True, down=False):
        self.eff = {"processor": {"subtract_dark_frame": False, "dark_frame_path": ""},
                    "stem_rx": {"expected_tile_ids": list(range(60))}, "thinned_stream": {}}
        self.pen, self.running, self.down, self.log = copy.deepcopy(self.eff), running, down, []
        self.stage = "corrected"

    def __call__(self, req):
        if self.down:
            raise ConnectionError("down")
        c = req["command"]
        self.log.append(c)
        if c == "get_state":
            return {"ok": True, "acquisition": {"running": self.running, "restart_requested": False},
                    "supervisor": {"state": "running"}, "effective_config": copy.deepcopy(self.eff),
                    "pending_config": copy.deepcopy(self.pen), "thinned_stream": {"processing_stage": self.stage,
                                                                                   "total_refresh_hz": 1.0}}
        if c == "stage_restart":
            merge(self.pen, req["updates"])
            return {"ok": True}
        if c == "restart":
            self.eff = copy.deepcopy(self.pen)
            return {"ok": True}
        if c == "discard_restart":
            self.pen = copy.deepcopy(self.eff)
            return {"ok": True}
        if c == "set_runtime":
            self.stage = req["thinned_stream"]["processing_stage"]
            return {"ok": True, "thinned_stream": {"processing_stage": self.stage}}
        return {"ok": False, "error": "unknown"}


def regs(mask, valid):
    return {"0x0420": mask, "0x0421": valid}


class OpsTests(unittest.TestCase):
    def make(self, allow=True, rx=None, aux=None, **kw):
        self.rx, self.aux = rx or FakeRx(), aux or FakeRx()
        board = {"master": regs(0, 0x3FFFFFFF & ~0x03F00000), "slave": regs(0, 0x3FFFFFFF & ~0x03F00000)}
        return ops.OpsService({"rx": self.rx, "aux": self.aux}, lambda b: board[b], allow_write=allow,
                              sleep=lambda s: None, run_async=False, **kw)

    def test_status_aggregates_and_survives_a_dead_receiver(self):
        svc = self.make(aux=FakeRx(down=True))
        st = svc.status()
        self.assertTrue(st["receivers"]["rx"]["online"])
        self.assertFalse(st["receivers"]["aux"]["online"])
        self.assertEqual(st["receivers"]["rx"]["tiles"], 60)

    def test_read_only_refuses_writes_and_touches_nothing(self):
        svc = self.make(allow=False)
        for req in ({"command": "ops.set_stage", "stage": "raw"}, {"command": "ops.sync_tiles"},
                    {"command": "ops.apply_dark", "path": "/data/darks/d.h5"}, {"command": "ops.bringup"}):
            reply = svc.handle(req)
            self.assertFalse(reply["ok"], req)
            self.assertIn("read-only", reply["error"])
        self.assertEqual(self.rx.log, [])
        self.assertEqual(self.aux.log, [])

    def test_plan_masks_is_read_only(self):
        svc = self.make()
        plan = svc.handle({"command": "ops.plan_masks"})
        self.assertEqual(plan["automatic"]["master"], "0x03f00000")
        self.assertEqual(plan["expected_tiles"], 48)
        self.assertEqual(self.rx.log, [])

    def test_set_stage_validates_and_broadcasts(self):
        svc = self.make()
        self.assertFalse(svc.handle({"command": "ops.set_stage", "stage": "bogus"})["ok"])
        self.assertTrue(svc.handle({"command": "ops.set_stage", "stage": "raw"})["ok"])
        self.assertEqual((self.rx.stage, self.aux.stage), ("raw", "raw"))
        self.assertEqual(svc.operation.state, "done")

    def test_apply_dark_path_rules(self):
        svc = self.make()
        for bad in ("/etc/passwd", "/data/darks/../x.h5", "/data/darks/d.txt", ""):
            self.assertFalse(svc.handle({"command": "ops.apply_dark", "path": bad})["ok"], bad)
        self.assertEqual(self.rx.log, [])

    def test_apply_dark_both_receivers_then_stage(self):
        svc = self.make()
        self.assertTrue(svc.handle({"command": "ops.apply_dark", "path": "/data/darks/dark_1.h5"})["ok"])
        self.assertEqual(svc.operation.state, "done", svc.operation.view())
        for rx in (self.rx, self.aux):
            self.assertTrue(rx.eff["processor"]["subtract_dark_frame"])
            self.assertEqual(rx.eff["processor"]["dark_frame_path"], "/data/darks/dark_1.h5")
            self.assertEqual(rx.stage, "dark_subtracted")

    def test_apply_dark_stops_when_first_receiver_fails(self):
        svc = self.make(rx=FakeRx(running=False))
        svc.handle({"command": "ops.apply_dark", "path": "/data/darks/dark_1.h5"})
        self.assertEqual(svc.operation.state, "failed")
        self.assertNotIn("stage_restart", self.aux.log)  # second receiver untouched

    def test_sync_tiles_uses_board_masks(self):
        board = {"master": regs(0x03F00000, 0x3FFFFFFF), "slave": regs(0x03F00000, 0x3FFFFFFF)}
        rx, aux = FakeRx(), FakeRx()
        svc = ops.OpsService({"rx": rx, "aux": aux}, lambda b: board[b], allow_write=True, sleep=lambda s: None,
                             run_async=False)
        svc.handle({"command": "ops.sync_tiles"})
        self.assertEqual(svc.operation.state, "done", svc.operation.view())
        self.assertEqual(len(rx.eff["stem_rx"]["expected_tile_ids"]), 48)
        self.assertEqual(len(aux.eff["stem_rx"]["expected_tile_ids"]), 48)

    def test_bringup_runs_script_validates_mask_and_reports_failure(self):
        calls = []

        def runner(argv, emit, should_abort):
            calls.append(argv)
            emit("fake line")
            return 0 if "0x03f00000" in argv else 3
        svc = self.make(bringup_runner=runner)
        self.assertFalse(svc.handle({"command": "ops.bringup", "mask": "zzz"})["ok"])
        self.assertFalse(svc.handle({"command": "ops.bringup", "mask": "0x7fffffff"})["ok"])
        self.assertEqual(calls, [])
        self.assertTrue(svc.handle({"command": "ops.bringup"})["ok"])
        self.assertEqual(svc.operation.state, "done")
        self.assertTrue(calls[0][1].endswith("tlbbtc_full_bringup.py"))
        svc.handle({"command": "ops.bringup", "mask": "0x1"})
        self.assertEqual(svc.operation.state, "failed")

    def test_named_dark_copies_to_every_host_then_applies(self):
        copied = []
        svc = self.make(dark_tools=(lambda: "dark_20261102_1.h5", lambda n, h: copied.append((n, h))))
        self.assertEqual(svc.handle({"command": "ops.latest_dark"})["name"], "dark_20261102_1.h5")
        for bad in ("x.h5", "dark_a/../b.h5", "dark_a.txt"):
            self.assertFalse(svc.handle({"command": "ops.apply_dark", "name": bad})["ok"], bad)
        self.assertEqual(copied, [])
        self.assertTrue(svc.handle({"command": "ops.apply_dark", "name": "dark_20261102_1.h5"})["ok"])
        self.assertEqual(svc.operation.state, "done", svc.operation.view())
        self.assertEqual(copied, [("dark_20261102_1.h5", "rx"), ("dark_20261102_1.h5", "aux")])
        self.assertEqual(self.aux.eff["processor"]["dark_frame_path"], "/data/darks/dark_20261102_1.h5")

    def test_named_dark_copy_failure_applies_nothing(self):
        def boom(n, h):
            raise RuntimeError("md5 differs")
        svc = self.make(dark_tools=(lambda: "d", boom))
        svc.handle({"command": "ops.apply_dark", "name": "dark_1.h5"})
        self.assertEqual(svc.operation.state, "failed")
        self.assertNotIn("stage_restart", self.rx.log)

    def test_one_operation_at_a_time_and_abort(self):
        svc = self.make()
        svc.operation = ops.Operation("busy")
        self.assertIn("still running", svc.handle({"command": "ops.set_stage", "stage": "raw"})["error"])
        self.assertTrue(svc.handle({"command": "ops.abort"})["ok"])
        self.assertTrue(svc.operation.abort)

    def test_unknown_command(self):
        self.assertFalse(self.make().handle({"command": "ops.nope"})["ok"])
        self.assertFalse(self.make().handle("junk")["ok"])


import json  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402

import stem_dm_control as ctl  # noqa: E402
from test_dm_control import FakeClient, FakeTags  # noqa: E402
from test_dm_viewer import FakeDM, product_parts  # noqa: E402
from stem_dm_viewer import DigitalMicrographViewer  # noqa: E402
from stem_stream_protocol import decode_product  # noqa: E402


class BridgeOpsTests(unittest.TestCase):
    def setUp(self):
        self.tags = FakeTags()
        ctl.initialize_defaults(self.tags)
        self.mailbox = ctl.PersistentTagMailbox(self.tags)

    def queue(self, command):
        seq = self.tags.get_long(ctl.REQUEST_SEQUENCE) + 1
        self.tags.set_string(ctl.REQUEST_COMMAND, command)
        self.tags.set_long(ctl.REQUEST_SEQUENCE, seq)

    def test_build_requests(self):
        self.tags.set_string(ctl.OPS_ROOT + ":DarkPath", " /data/darks/d.h5 ")
        self.assertEqual(ctl.build_request("ops_apply_dark", self.tags), {"command": "ops.apply_dark", "path": "/data/darks/d.h5"})
        self.tags.set_string(ctl.OPS_ROOT + ":DarkPath", "dark_20261102_1.h5")
        self.assertEqual(ctl.build_request("ops_apply_dark", self.tags), {"command": "ops.apply_dark", "name": "dark_20261102_1.h5"})
        self.assertEqual(ctl.build_request("ops_bringup", self.tags), {"command": "ops.bringup", "mask": "0x03f00000"})
        self.assertEqual(ctl.build_request("ops_set_stage", self.tags)["stage"], "dark_subtracted")
        self.tags.set_string(ctl.OPS_ROOT + ":Stage", "bogus")
        with self.assertRaises(ValueError):
            ctl.build_request("ops_set_stage", self.tags)

    def test_ops_command_goes_to_ops_client_only(self):
        rx, ops_client = FakeClient({"ok": True}), FakeClient({"ok": True, "started": "sync_tiles"})
        bridge = ctl.DMControlBridge(self.mailbox, rx, ops_client=ops_client)
        self.queue("ops_sync_tiles")
        bridge.tick(now=10.0)
        self.assertEqual(ops_client.requests, [{"command": "ops.sync_tiles"}])
        self.assertEqual(rx.requests, [])
        self.assertEqual(self.tags.get_string(ctl.OPS_STATE_ROOT + ":Message"), "sync_tiles")

    def test_ops_without_sidecar_reports_error_not_exception(self):
        rx = FakeClient({"ok": True})
        bridge = ctl.DMControlBridge(self.mailbox, rx)
        self.queue("ops_refresh")
        bridge.tick(now=10.0)
        self.assertEqual(rx.requests, [])
        self.assertIn("no ops sidecar", self.tags.get_string(ctl.OPS_STATE_ROOT + ":Message"))

    def test_dead_sidecar_does_not_break_the_daq_poll(self):
        rx = FakeClient({"ok": True})
        bridge = ctl.DMControlBridge(self.mailbox, rx, ops_client=FakeClient(ConnectionError("down")))
        bridge.tick(now=10.0)
        self.assertEqual(rx.requests, [{"command": "get_state"}])
        self.assertIn("unreachable", self.tags.get_string(ctl.OPS_STATE_ROOT + ":Message"))

    def test_status_reply_is_published(self):
        reply = {"ok": True, "allow_write": False,
                 "receivers": {"rx": {"online": True, "lifecycle": "running", "stage": "raw", "dark": False, "tiles": 48},
                               "aux": {"online": False, "error": "timeout"}},
                 "operation": {"name": "apply_dark", "state": "running", "step": "rx: staged", "log": ["a", "b"]}}
        self.mailbox.publish_ops(reply)
        self.assertIn("aux: OFFLINE", self.tags.get_string(ctl.OPS_STATE_ROOT + ":Receivers"))
        self.assertEqual(self.tags.get_string(ctl.OPS_STATE_ROOT + ":OperationState"), "running")
        self.assertFalse(self.tags.get_bool(ctl.OPS_STATE_ROOT + ":WriteAllowed"))


class PaletteTests(unittest.TestCase):
    def test_every_looked_up_element_exists_and_ops_tab_present(self):
        source = open(os.path.join(HERE, "stem_dm_controls.s")).read()
        made = set(re.findall(r'DLGIdentifier\("([^"]+)"\)', source)) | set(re.findall(r'STEMStageChoice\("([^"]+)"', source))
        looked = set(re.findall(r'(?:LookupElement|DLGValue)\("([^"]+)"', source))
        self.assertEqual(sorted(looked - made), [])
        self.assertIn('DLGAddTab("Ops")', source)
        handlers = set(re.findall(r'DLGCreatePushButton\("[^"]*", "(On\w+)"\)', source))
        defined = set(re.findall(r"void (On\w+)\(object self\)", source))
        self.assertEqual(sorted(handlers - defined), [])
        queued = set(re.findall(r'QueueCommand\("(ops_\w+)"\)', source))
        for command in queued:
            self.assertTrue(ctl.build_request(command, _ops_tags()), command)


def _ops_tags():
    tags = FakeTags()
    ctl.initialize_defaults(tags)
    return tags


class ViewerMapTests(unittest.TestCase):
    def test_viewer_shows_mapped_frame_and_two_receivers(self):
        dm = FakeDM()
        viewer = DigitalMicrographViewer(dm, ("representative",), column_map=cm.select_map("10c"), profile_products=())
        for receiver in (0, 1):
            frame = np.zeros(cm.FRAME_SHAPE, np.float32)
            _t, meta, arrays = decode_product(product_parts(frame, receiver=receiver))
            viewer.display(meta, arrays)
        self.assertEqual(len(dm.images), 2)
        self.assertEqual(dm.images[0].array.shape, (1024, 3264))
        viewer.release()


class LoopbackTests(unittest.TestCase):
    def test_real_zmq_roundtrip_with_sidecar(self):
        try:
            import zmq
        except ImportError:
            self.skipTest("pyzmq missing")
        svc = OpsTests().make()
        svc.use_cache = True
        sock = zmq.Context.instance().socket(zmq.REP)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        stop = threading.Event()

        def loop():
            sock.setsockopt(zmq.RCVTIMEO, 200)
            while not stop.is_set():
                try:
                    request = sock.recv_json()
                except zmq.Again:
                    continue
                sock.send_json(svc.handle(request))
        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            client = ctl.ZmqControlClient(zmq, f"tcp://127.0.0.1:{port}", receive_timeout_ms=3000)
            reply = client.request({"command": "ops.status"})
            self.assertTrue(reply["ok"])
            self.assertEqual(sorted(reply["receivers"]), ["aux", "rx"])
            reply = client.request({"command": "ops.set_stage", "stage": "raw"})
            self.assertTrue(reply["ok"], reply)
            json.dumps(client.request({"command": "ops.status"}))
        finally:
            stop.set()
            thread.join(2)
            sock.close(0)


class ReceiverRemapTests(unittest.TestCase):
    """The receiver's own sensor remap (thinned metadata `sensor_remap`) wins over the viewer's map: never map twice."""

    def frame(self, remap=None):
        source = np.arange(cm.FRAME_SHAPE[0] * cm.FRAME_SHAPE[1], dtype=np.float32).reshape(cm.FRAME_SHAPE)
        _topic, metadata, arrays = decode_product(product_parts(source))
        if remap is not None:
            metadata["sensor_remap"] = remap
        return source, metadata, arrays

    def own_map(self):
        return {"columns": np.arange(cm.FRAME_SHAPE[1])[::-1].copy(), "row_ops": {}, "zlp_sum_passes": False}

    def test_effective_map_rules(self):
        own = self.own_map()
        on = {"name": "10c-site1-H5", "enabled": True, "hash": "x"}
        self.assertEqual(cm.effective_map({"sensor_remap": on}, own), ("receiver:10c-site1-H5", cm.RECEIVER_MAPPED))
        self.assertEqual(cm.effective_map({"sensor_remap": {"name": "none", "enabled": False}}, own), ("gui", own))
        self.assertEqual(cm.effective_map({}, None), ("off", None))
        self.assertEqual(cm.effective_map(None, own), ("gui", own))

    def test_receiver_remap_wins_over_own_map(self):
        dm = FakeDM()
        viewer = DigitalMicrographViewer(dm, ("representative",), column_map=self.own_map(), profile_products=())
        source, metadata, arrays = self.frame({"name": "10c-site1-H5", "enabled": True})
        viewer.display(metadata, arrays)
        shown = dm.images[0].array
        self.assertEqual(shown.shape, (1024, 3264))
        np.testing.assert_allclose(shown[:, :192], source[:, :768].reshape(1024, 4, 192).mean(axis=1))
        np.testing.assert_array_equal(shown[:, 192:], source[:, 768:])
        self.assertEqual(viewer.last_map_label, "receiver:10c-site1-H5")
        viewer.release()

    def test_own_map_used_when_receiver_does_not_remap(self):
        dm = FakeDM()
        viewer = DigitalMicrographViewer(dm, ("representative",), column_map=self.own_map(), profile_products=())
        source, metadata, arrays = self.frame({"name": "none", "enabled": False})
        viewer.display(metadata, arrays)
        np.testing.assert_array_equal(dm.images[0].array, source[:, ::-1])
        self.assertEqual(viewer.last_map_label, "gui")
        viewer.release()

    def test_off_shows_receiver_order(self):
        dm = FakeDM()
        viewer = DigitalMicrographViewer(dm, ("representative",), column_map=cm.select_map("off"), profile_products=())
        source, metadata, arrays = self.frame()
        viewer.display(metadata, arrays)
        np.testing.assert_array_equal(dm.images[0].array, source)
        self.assertEqual(viewer.last_map_label, "off")
        viewer.release()

    def test_map_change_opens_a_new_image_and_keeps_the_old(self):
        dm = FakeDM()
        viewer = DigitalMicrographViewer(dm, ("representative",), profile_products=())
        _s, metadata, arrays = self.frame()
        viewer.display(metadata, arrays)
        viewer.display(metadata, arrays)
        self.assertEqual(len(dm.images), 1)
        _s, metadata, arrays = self.frame({"name": "10c", "enabled": True})
        viewer.display(metadata, arrays)
        self.assertEqual(len(dm.images), 2)
        self.assertEqual(dm.images[0].array.shape, cm.FRAME_SHAPE)
        self.assertEqual(dm.images[1].array.shape, (1024, 3264))
        viewer.display(metadata, arrays)
        self.assertEqual(len(dm.images), 2)
        self.assertGreaterEqual(dm.images[1].updates, 1)
        viewer.release()


def cumulative_parts(frame, receiver=0, frames=256, epoch=3, sum_too=True):
    """A thinned message like the receiver's: representative + sum (optional) + cumulative, with accumulation metadata."""
    names = ["representative"] + (["sum"] if sum_too else []) + ["cumulative"]
    metadata = {"schema": "stem.thinned.v1", "receiver_id": receiver, "processing_stage": "dark_blr",
                "height": frame.shape[0], "width": frame.shape[1], "dtype": "float32", "byte_order": "little",
                "parts": ["metadata"] + names,
                "accumulation": {"epoch": epoch, "buckets": frames // 128, "frames": frames, "effective_frames": frames}}
    payloads = {"representative": frame, "sum": frame * 128, "cumulative": frame * frames}
    return [b"stem/rx/0/dark_blr", json.dumps(metadata).encode()] + [np.asarray(payloads[n], "<f4").tobytes() for n in names]


class CumulativeAndProfileTests(unittest.TestCase):
    def frame(self):
        rng = np.random.default_rng(2)
        frame = rng.random(cm.FRAME_SHAPE, dtype=np.float32)
        frame[100, 5] = np.nan  # a NaN pixel must not spoil its column
        frame[:, 7] = np.nan  # a column without any finite pixel -> NaN in the profile
        return frame

    def by_name(self, dm):
        return {image.name: image for image in dm.images}

    def test_profile_matches_qt_gui_definition(self):
        frame = self.frame()
        profile = cm.column_profile(frame)
        rows = frame[32:992]
        self.assertEqual(profile.shape, (cm.FRAME_SHAPE[1],))
        self.assertTrue(np.isnan(profile[7]))
        good = [c for c in range(cm.FRAME_SHAPE[1]) if c != 7]
        with np.errstate(all="ignore"):
            np.testing.assert_allclose(profile[good], np.nanmean(rows.astype(np.float64), axis=0)[good], rtol=1e-12)
        self.assertEqual(cm.column_profile(np.ones((3, 4))).tolist(), [1.0] * 4)

    def test_profile_identical_to_qt_gui_when_importable(self):
        gui_dir = os.path.abspath(os.path.join(HERE, "..", "gui"))
        sys.path.insert(0, gui_dir)
        try:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            import stem_daq_gui as gui
        except Exception as error:
            self.skipTest("Qt GUI not importable here: {}".format(error))
        finally:
            sys.path.remove(gui_dir)
        frame = self.frame()
        np.testing.assert_array_equal(cm.column_profile(frame), gui.MainWindow.column_profile(frame))

    def test_cumulative_image_and_both_profiles(self):
        dm = FakeDM()
        viewer = DigitalMicrographViewer(dm)
        frame = self.frame()
        _t, meta, arrays = decode_product(cumulative_parts(frame))
        self.assertEqual(viewer.display(meta, arrays), 5)
        names = self.by_name(dm)
        self.assertIn("STEM RX0 - dark_blr - Cumulative (256 frames, epoch 3)", names)
        sum_profile = names["STEM RX0 - dark_blr - Column profile (128-frame sum)"].array
        cum_profile = names["STEM RX0 - dark_blr - Column profile (cumulative (256 frames, epoch 3))"].array
        self.assertEqual(sum_profile.shape, (cm.FRAME_SHAPE[1],))
        np.testing.assert_allclose(sum_profile, cm.column_profile(frame * 128).astype(np.float32), rtol=1e-6)
        np.testing.assert_allclose(cum_profile, cm.column_profile(frame * 256).astype(np.float32), rtol=1e-6)
        viewer.release()

    def test_new_epoch_updates_the_same_windows(self):
        dm = FakeDM()
        viewer = DigitalMicrographViewer(dm)
        frame = self.frame()
        for frames, epoch in ((256, 3), (128, 4)):
            _t, meta, arrays = decode_product(cumulative_parts(frame, frames=frames, epoch=epoch))
            viewer.display(meta, arrays)
        self.assertEqual(len(dm.images), 5)
        self.assertIn("STEM RX0 - dark_blr - Cumulative (128 frames, epoch 4)", self.by_name(dm))
        viewer.release()

    def test_palette_cumulative_controls(self):
        tags = _ops_tags()
        self.assertEqual(ctl.build_request("restart_accumulation", tags),
                         {"command": "set_runtime", "thinned_stream": {"accumulation": {"action": "restart"}}})
        self.assertTrue(ctl.build_request("apply_visualization", tags)["thinned_stream"]["include_cumulative"])
        tags.set_bool(ctl.VISUALIZATION_ROOT + ":IncludeCumulative", False)
        self.assertFalse(ctl.build_request("apply_visualization", tags)["thinned_stream"]["include_cumulative"])
        source = open(os.path.join(HERE, "stem_dm_controls.s")).read()
        self.assertIn('QueueCommand("restart_accumulation")', source)

    def test_profile_falls_back_to_single_frame_and_follows_receiver_remap(self):
        dm = FakeDM()
        viewer = DigitalMicrographViewer(dm, ("representative",), profile_products=("profile",))
        frame = self.frame()
        _t, meta, arrays = decode_product(cumulative_parts(frame, sum_too=False))
        meta["sensor_remap"] = {"name": "10c-site1-H5", "enabled": True}
        viewer.display(meta, arrays)
        names = self.by_name(dm)
        profile = names["STEM RX0 - dark_blr - Column profile (single frame)"].array
        self.assertEqual(profile.shape, (3264,))  # profile of the displayed (ZLP-averaged) image
        expected = cm.column_profile(cm.apply_column_map(frame, cm.RECEIVER_MAPPED)).astype(np.float32)
        np.testing.assert_allclose(profile, expected, rtol=1e-6)
        viewer.release()


if __name__ == "__main__":
    unittest.main()
