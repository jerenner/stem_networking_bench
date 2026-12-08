#!/usr/bin/env python3
"""Live STEM DAQ viewer and ZeroMQ control client."""

from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
import zmq
from PySide6 import QtCore, QtGui, QtWidgets


STREAM_PROTOCOL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "dm")
)
if STREAM_PROTOCOL_DIR not in sys.path:
    sys.path.insert(0, STREAM_PROTOCOL_DIR)
from stem_stream_protocol import decode_product  # noqa: E402
from stem_instrument_protocol import (  # noqa: E402
    instrument_view, measurement_text, read_status, slow_board_summary,
)


BOARD_CTL_SCRIPT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "fpga", "board_ctl.py")
)
SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import doeels_site  # noqa: E402  (site/*.json: hosts, endpoints, board cabling)
import tile_ids  # noqa: E402  (FPGA tile masks <-> receiver expected_tile_ids)
import receiver_ops  # noqa: E402  (minimal, verified receiver changes; diff of the restart tab)
import acquisition_modes  # noqa: E402  (named acquisition modes: plan + badge)
import capture_set  # noqa: E402  (N bursts per stage + manifest)
import netbooter  # noqa: E402  (AC power switch of the HTG boards: power cycle before bring-up)
import zlp_gain  # noqa: E402  (ZLP gain words: presets, parsing, status text for the camera tab)
BOARDS = ("master", "slave")
ALL_TILES = 0x3FFFFFFF  # 30 JESD tiles


def tile_list(value: int) -> str:
    """Bit set -> compact tile list such as "16-17,26-29"."""
    tiles = [i for i in range(30) if value >> i & 1]
    runs: list[str] = []
    for tile in tiles:
        if runs and int(runs[-1].split("-")[-1]) == tile - 1:
            runs[-1] = f"{runs[-1].split('-')[0]}-{tile}"
        else:
            runs.append(str(tile))
    return ",".join(runs) or "none"


def _load_column_maps() -> dict[str, dict]:
    """Display-only maps from sensor_column_map.json: name -> {"columns": display col -> receiver col,
    "row_ops": {"V" full flip | "S" halves swapped | "M" each half mirrored | "X" imaging halves
    swapped | "I" imaging rows mirrored within each half: display columns},
    "zlp_sum_passes": average the 4 ZLP read passes into columns 0..191 first}."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sensor_column_map.json")
    try:
        with open(path) as handle:
            data = json.load(handle)
        h1 = np.array(data["H1"])
    except (OSError, ValueError, KeyError):
        return {}
    if sorted(h1.tolist()) != list(range(3840)):
        return {}
    maps = {"H1": {"columns": h1}, "H2": {"columns": np.concatenate([h1[:768], h1[768:][::-1]])}}
    for name, entry in data.items():
        if isinstance(entry, dict) and "columns" in entry:
            columns = np.array(entry["columns"], dtype=int)
            if columns.min() < 0 or columns.max() >= 3840:
                continue
            ops = {k: np.array(v, dtype=int) for k, v in entry.get("row_ops", {}).items() if v}
            if entry.get("vflip_columns"):
                ops["V"] = np.array(entry["vflip_columns"], dtype=int)
            maps[name] = {"columns": columns, "row_ops": ops,
                          "zlp_sum_passes": bool(entry.get("zlp_sum_passes"))}
    for name in data.get("hidden_in_gui", []):  # kept in the file (data, 10b fallback) but not offered in the selector
        maps.pop(name, None)
    return maps


def apply_column_map(image: np.ndarray, column_map: dict) -> np.ndarray:
    if image.ndim != 2 or image.shape != (1024, 3840):
        return image
    if column_map.get("zlp_sum_passes"):
        image = image.copy()
        image[:, :192] = image[:, :768].reshape(1024, 4, 192).mean(axis=1)
    out = image[:, column_map["columns"]]
    for op, cols in column_map.get("row_ops", {}).items():
        if op == "V":
            out[:, cols] = out[::-1, cols]
        elif op == "S":
            out[:, cols] = np.roll(out[:, cols], 512, axis=0)
        elif op == "M":
            out[:, cols] = np.concatenate([out[:512][::-1][:, cols], out[512:][::-1][:, cols]])
        elif op == "X":  # swap the imaging rows of the two halves; reference rows stay at the edges
            top, bottom = out[32:512][:, cols], out[512:992][:, cols]
            out[32:512, cols], out[512:992, cols] = bottom, top
        elif op == "I":  # mirror the imaging rows within each half; reference rows stay at the edges
            out[32:512, cols] = out[32:512][::-1][:, cols]
            out[512:992, cols] = out[512:992][::-1][:, cols]
    return out


COLUMN_MAPS = _load_column_maps()


def receiver_mapped_column_map(remap_info: dict | None) -> dict | None:
    """Display map for frames the RECEIVER already remapped (sensor_remap in the state / thinned metadata), else None.

    The receiver keeps the four ZLP read passes side by side (columns 0-767) and the core at 768-3839; the GUI only averages the
    passes for display (-> 3264 columns). The row-flipped (V) columns are listed in "flipped_columns" for the top-half demo."""
    if not remap_info or not remap_info.get("enabled"):
        return None
    base = COLUMN_MAPS.get(str(remap_info.get("name", "")), {})
    v = base.get("row_ops", {}).get("V")
    return {"columns": np.concatenate([np.arange(192), np.arange(768, 3840)]), "row_ops": {}, "zlp_sum_passes": True,
            "flipped_columns": v}

# Control endpoints of further receiver hosts (e.g. igx-daq next to igx-daq2): burst arms are coordinated so that a capture
# has the same {capture} number on every host. Empty = single host (set by main() from --aux-control-endpoint / the site file).
AUX_CONTROL_ENDPOINTS: list[str] = []


def _default_column_map(maps: dict | None = None) -> str:
    """Map selected at start: 'default_map' of sensor_column_map.json, else '10c' (build10c), else the first map; "" if none."""
    maps = COLUMN_MAPS if maps is None else maps
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sensor_column_map.json")
    try:
        with open(path) as handle:
            wanted = json.load(handle).get("default_map", "")
    except (OSError, ValueError, AttributeError):
        wanted = ""
    for name in (wanted, "10c"):
        if name in maps:
            return name
    return sorted(maps)[0] if maps else ""


def _signed(value: int, period: int) -> int:
    value %= period
    return value - period if value > period // 2 else value


def operation_text(operation: dict) -> str:
    """One line for the instrument operation: progress while running, failed steps afterwards."""
    name, state = operation.get("name", ""), operation.get("state", "idle")
    if not name:
        return "No instrument operation"
    if state == "running":
        total = operation.get("total_steps") or 0
        done = operation.get("completed_steps", 0)
        return "{}: running, step {}/{}: {}".format(name, min(done + 1, total) if total else done + 1,
                                                  total or "?", operation.get("step", ""))
    text = "{}: {}".format(name, state)
    failed = [step["name"] for step in operation.get("steps", []) if not step.get("ok", True)]
    if failed:
        text += " (failed steps: {})".format(", ".join(failed[:4]) + (" ..." if len(failed) > 4 else ""))
    if operation.get("error"):
        text += "\n" + operation["error"]
    return text


def step_log_text(operation: dict) -> str:
    """Per-step lines of an instrument operation (filled in live by the DoEELS service)."""
    lines = ["{} ({}){}".format(operation.get("name", ""), operation.get("id", ""),
                                "  DRY RUN" if operation.get("dry_run") else "")]
    for number, step in enumerate(operation.get("steps", []), 1):
        lines.append("{:2d} {} {:5.1f}s  {}{}".format(
            number, "ok  " if step.get("ok") else "FAIL", step.get("seconds", 0), step.get("name", ""),
            "" if step.get("ok") and step.get("detail") in ("ok", None) else "  [{}]".format(step.get("detail", ""))))
        if step.get("reply") and (not step.get("ok") or "Error" in step["reply"]):
            lines.append("      reply: " + step["reply"])
    if operation.get("state") == "running":
        lines.append("   ... {}".format(operation.get("step", "")))
    elif operation.get("state"):
        lines.append(operation["state"].upper() + ("  " + operation["error"] if operation.get("error") else ""))
    return "\n".join(lines)


def plan_alignment(
    rows: list[dict],
    deskew_now: list[int],
    mask: int,
    tolerance: int = 1,
    max_deskew: int = 63,
    min_confidence: float = 1.5,
) -> dict:
    """Coarse + per-link fine deskew for one board from a find_pattern_rows.py --json measurement.

    rows: {"link", "pos", "period", "conf", "edge"} per link; pos = pattern-row start in samples, signed mod period
    (8192 CORE, 2048 ZLP: 4 read passes per frame). The CORE median is the reference, so each ZLP link is taken in
    the 2048 window around it. A link's intrinsic offset is pos + its current deskew (deskew d moves a link d
    samples earlier). New deskew = intrinsic - board minimum; coarse = board minimum (drop that many samples).
    """
    enabled = [link for link in range(30) if not mask >> link & 1]
    by_link = {r["link"]: r for r in rows if r["link"] in enabled}
    problems = [f"l{link} enabled but no data" for link in enabled if link not in by_link]
    core = [r["pos"] for link, r in by_link.items() if link >= 6]
    if not core:
        return {"problems": problems + ["no CORE link to use as reference"]}
    ref = core[0] + int(np.median([_signed(p - core[0], 8192) for p in core]))
    offsets, intrinsic = {}, {}
    for link, r in sorted(by_link.items()):
        edge = r.get("edge")
        edge_agrees = edge is not None and abs(_signed(edge - r["pos"], r["period"])) <= 3
        if r["conf"] < min_confidence and not edge_agrees:
            problems.append(f"l{link} unreliable (confidence {r['conf']:.2f}, edge {edge})")
            continue
        offsets[link] = ref + _signed(r["pos"] - ref, r["period"])
        intrinsic[link] = offsets[link] + deskew_now[link]
    if not intrinsic:
        return {"problems": problems + ["no usable link"]}
    low = min(intrinsic.values())
    deskew = list(deskew_now)
    for link, value in intrinsic.items():
        deskew[link] = value - low
    too_big = {link: deskew[link] for link in intrinsic if deskew[link] > max_deskew}
    if too_big:
        problems.append(f"deskew above {max_deskew}: {too_big}")
    return {
        "problems": problems,
        "aligned": all(abs(v) <= tolerance for v in offsets.values()),
        "offsets": offsets,
        "coarse": low % 8192,
        "deskew": deskew,
    }


STAGES = [
    "raw",
    "dark_subtracted",
    "dark_blr",
    "corrected",
    "thresholded",
]


class StreamWorker(QtCore.QObject):
    product = QtCore.Signal(str, object, object)
    status = QtCore.Signal(str, bool)

    def __init__(self, endpoint: str, topic: str) -> None:
        super().__init__()
        self.endpoint = endpoint
        self.topic = topic
        self._timer: QtCore.QTimer | None = None
        self._socket: zmq.Socket | None = None

    @QtCore.Slot()
    def start(self) -> None:
        try:
            self._socket = zmq.Context.instance().socket(zmq.SUB)
            self._socket.setsockopt(zmq.SUBSCRIBE, self.topic.encode())
            self._socket.setsockopt(zmq.RCVHWM, 2)
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.connect(self.endpoint)
            self._timer = QtCore.QTimer(self)
            self._timer.timeout.connect(self.poll)
            self._timer.start(20)
            # ZeroMQ connect is asynchronous; receipt of a product establishes
            # that the data endpoint is actually online.
            self.status.emit(f"Waiting for data on {self.endpoint}", False)
        except Exception as error:  # pragma: no cover - environment dependent
            self.status.emit(str(error), False)

    @QtCore.Slot()
    def poll(self) -> None:
        if self._socket is None:
            return
        try:
            newest = None
            while True:
                try:
                    newest = self._socket.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
            if newest is not None:
                topic, metadata, arrays = decode_product(newest)
                self.product.emit(topic, metadata, arrays)
        except Exception as error:
            self.status.emit(f"Stream error: {error}", False)

    @QtCore.Slot()
    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
        if self._socket is not None:
            self._socket.close()
            self._socket = None


class ControlWorker(QtCore.QObject):
    response = QtCore.Signal(str, object)
    status = QtCore.Signal(str, bool)

    def __init__(self, endpoint: str) -> None:
        super().__init__()
        self.endpoint = endpoint
        self.requests: queue.Queue[tuple[str, dict]] = queue.Queue()
        self._timer: QtCore.QTimer | None = None

    @QtCore.Slot()
    def start(self) -> None:
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.process_one)
        self._timer.start(30)

    @QtCore.Slot(str, object)
    def enqueue(self, tag: str, request: dict) -> None:
        self.requests.put((tag, request))

    @QtCore.Slot()
    def process_one(self) -> None:
        try:
            tag, request = self.requests.get_nowait()
        except queue.Empty:
            return
        context = zmq.Context.instance()
        socket = context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 1500)
        socket.setsockopt(zmq.SNDTIMEO, 1000)
        try:
            socket.connect(self.endpoint)
            socket.send_json(request)
            response = socket.recv_json()
            self.status.emit(f"Control connected: {self.endpoint}", True)
        except Exception as error:
            response = {"ok": False, "error": str(error)}
            self.status.emit(f"Control unavailable: {error}", False)
        finally:
            socket.close()
        self.response.emit(tag, response)

    @QtCore.Slot()
    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()


class Badge(QtWidgets.QLabel):
    def set_state(self, text: str, good: bool | None) -> None:
        """good: True green, False red, None amber (transition in progress)."""
        self.setText(text)
        color, background = {
            True: ("#17735b", "#dff4ec"),
            False: ("#a13c2f", "#fae5df"),
            None: ("#8a5a00", "#fbefd5"),
        }[good]
        self.setStyleSheet(
            f"color:{color}; background:{background}; border-radius:9px;"
            "padding:4px 9px; font-weight:600;"
        )


class ElidedLabel(QtWidgets.QLabel):
    """One-line label whose text length never changes the layout: it ignores its text for sizing and elides on the right
    (full text in the tooltip), so a longer product line cannot resize the toolbar row or rescale the image pane."""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self._full = ""
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API name)
        self._full = text
        self.setToolTip(text)
        self._elide()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        width = max(self.width() - 4, 10)
        super().setText(self.fontMetrics().elidedText(self._full, QtCore.Qt.TextElideMode.ElideRight, width))

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        return QtCore.QSize(200, super().sizeHint().height())

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802
        return QtCore.QSize(40, super().sizeHint().height())


def imaging_rows(image: np.ndarray) -> np.ndarray:
    """Rows 32..991 of a full 1024-row detector image (the first/last 32 are reference/BLR rows); other shapes unchanged."""
    if image.ndim == 2 and image.shape[0] == 1024:
        return image[32:992]
    return image


class DetectorImageView(pg.PlotWidget):
    """Lean detector image canvas without ImageView histogram/LUT recomputation."""

    def __init__(self) -> None:
        super().__init__()
        self.image_item = pg.ImageItem()
        self.addItem(self.image_item)
        self.setLabel("bottom", "Detector column")
        self.setLabel("left", "Detector row")
        # Fixed axis sizes: changing tick-label widths (e.g. 999 -> 1000) must not shift the plot area.
        self.getAxis("left").setWidth(64)
        self.getAxis("bottom").setHeight(44)
        self.showGrid(x=True, y=True, alpha=0.12)
        self.getViewBox().invertY(True)
        self.limited_shape: tuple[int, ...] | None = None

    def _limit_view(self, shape: tuple[int, ...]) -> None:
        # Zoom out at most to 2x the frame in each dimension, frame centered,
        # so the view can't get lost far from the image.
        if shape == self.limited_shape:
            return
        self.limited_shape = shape
        rows, cols = shape[0], shape[1]
        self.getViewBox().setLimits(
            xMin=-cols / 2, xMax=1.5 * cols, maxXRange=2 * cols,
            yMin=-rows / 2, yMax=1.5 * rows, maxYRange=2 * rows,
        )

    def set_image(
        self,
        image: np.ndarray,
        levels: tuple[float, float] | None,
        auto_range: bool,
    ) -> None:
        self._limit_view(image.shape)
        self.image_item.setImage(image, autoLevels=False, levels=levels)
        if auto_range:
            self.getViewBox().autoRange()


def combo(items: list[str]) -> QtWidgets.QComboBox:
    widget = QtWidgets.QComboBox()
    widget.addItems(items)
    return widget


def spin(minimum: int, maximum: int, value: int = 0) -> QtWidgets.QSpinBox:
    widget = QtWidgets.QSpinBox()
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    return widget


def double_spin(
    minimum: float, maximum: float, value: float = 0.0, decimals: int = 3
) -> QtWidgets.QDoubleSpinBox:
    widget = QtWidgets.QDoubleSpinBox()
    widget.setRange(minimum, maximum)
    widget.setDecimals(decimals)
    widget.setValue(value)
    return widget


def add_row(layout: QtWidgets.QFormLayout, label: str, widget) -> Any:
    layout.addRow(label, widget)
    return widget


def stacked_form(parent: QtWidgets.QWidget) -> QtWidgets.QFormLayout:
    layout = QtWidgets.QFormLayout(parent)
    layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows)
    layout.setFieldGrowthPolicy(
        QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
    )
    return layout


@dataclass
class Product:
    topic: str
    metadata: dict
    arrays: dict[str, np.ndarray]
    received_at: float


class MainWindow(QtWidgets.QMainWindow):
    control_request = QtCore.Signal(str, object)
    dark_result = QtCore.Signal(object)
    board_result = QtCore.Signal(object)
    save_message = QtCore.Signal(str)
    capture_set_done = QtCore.Signal()

    def __init__(
        self,
        stream_endpoint: str,
        control_endpoint: str,
        topic: str,
        max_render_hz: float,
        controls_only: bool = False,
        dark_options: dict | None = None,
        board_options: dict | None = None,
    ):
        super().__init__()
        self.controls_only = controls_only
        # "Take dark": raw burst -> dark built and archived on the RX host over SSH -> RX restart with it.
        self.dark_options = dark_options or {}
        self.dark_job: dict | None = None
        self.dark_result.connect(self.on_dark_result)
        # "FPGA boards": TLBBTC slow control over SSH to the host on each board's 1G cable.
        self.board_options = board_options or {}
        # Master-only operation: the slave HTG is unavailable (set by the checkbox on the FPGA boards tab).
        self.master_only = bool(self.board_options.get("master_only", False))
        try:
            saved = QtCore.QSettings("lbl-doeels", "stem_daq_gui").value("master_only")
            if saved is not None:
                self.master_only = self.master_only or str(saved).lower() in ("true", "1")
        except Exception:  # settings store unavailable: the command-line / site default stands
            pass
        self.board_busy = False
        self.board_busy_title = ""
        self.board_pending: tuple | None = None  # user job requested during a status refresh
        self.dark_after_bringup = False  # Full bring-up was started with "Take dark afterwards"
        self.dark_after_raw_restart = False  # Take dark asked for a raw-burst restart first
        self.board_status: dict[str, dict | None] = {}
        self.board_last_frame: dict[str, tuple[float, int]] = {}
        self.board_restarts_at_dark: dict[str, int] | None = None
        self.aligned_since_dark = False  # coarse/deskew changed by "Align frames" after the dark
        self.control_endpoint = control_endpoint
        self.board_result.connect(self.on_board_result)
        self.save_message.connect(lambda text: self.statusBar().showMessage(text, 20000))
        self.capture_set_done.connect(lambda: self.capture_set_button.setEnabled(True))
        self.setWindowTitle(
            "STEM DAQ Control" if controls_only else "STEM DAQ Console"
        )
        self.resize(680 if controls_only else 1540, 920 if controls_only else 960)
        self.products: dict[int, Product] = {}
        # receiver -> (accumulation metadata, float32 cumulative image)
        self.cumulative: dict[int, tuple[dict, np.ndarray]] = {}
        self.accumulation_started: float | None = None
        self.cumulative_levels: dict[int, tuple[float, float]] = {}  # epoch -> locked levels
        self.dirty_receivers: set[int] = set()
        self.rendered_views: set[tuple[int, int]] = set()
        self.acquisition_running: bool | None = None
        self.supervised = False
        self.initialized_from_state = False
        self.restart_baseline: dict | None = None  # restart-tab values as loaded from the receiver
        self.restart_after_stage = False
        self.control_poll_pending = False
        self.next_control_poll_at = 0.0
        # Lifecycle command sent but not yet reflected by the supervisor: (verb, sent at).
        self.lifecycle_request: tuple[str, float] | None = None
        self._build_ui(stream_endpoint, control_endpoint)
        self._start_workers(stream_endpoint, control_endpoint, topic)
        self.render_timer: QtCore.QTimer | None = None
        if not controls_only:
            self.render_timer = QtCore.QTimer(self)
            self.render_timer.timeout.connect(self.render_latest)
            self.render_timer.start(max(20, round(1000.0 / max_render_hz)))
        self.poll_timer = QtCore.QTimer(self)
        self.poll_timer.timeout.connect(self.poll_control)
        self.poll_timer.start(1000)
        self.poll_control(initial=True)
        self.board_timer = QtCore.QTimer(self)
        self.board_timer.timeout.connect(self.board_auto_refresh)
        self.board_timer.start(10000)
        if self.board_options:
            self.refresh_boards()

    def _build_ui(self, stream_endpoint: str, control_endpoint: str) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        header = QtWidgets.QHBoxLayout()
        title_box = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel(
            "STEM DAQ CONTROL" if self.controls_only else "STEM DAQ CONSOLE"
        )
        title.setObjectName("title")
        subtitle = QtWidgets.QLabel(
            "Acquisition lifecycle, controlled bursts, and runtime configuration"
            if self.controls_only
            else "Live detector products, controlled bursts, and acquisition lifecycle"
        )
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()
        self.stream_badge: Badge | None = None
        self.control_badge = Badge("Control connecting")
        if not self.controls_only:
            self.stream_badge = Badge("Stream connecting")
            header.addWidget(self.stream_badge)
        header.addWidget(self.control_badge)
        root.addLayout(header)

        endpoint_text = (
            f"CONTROL  {control_endpoint}"
            if self.controls_only
            else f"DATA  {stream_endpoint}     CONTROL  {control_endpoint}"
        )
        endpoints = QtWidgets.QLabel(endpoint_text)
        endpoints.setObjectName("endpoint")
        root.addWidget(endpoints)

        if self.controls_only:
            root.addWidget(self._build_controls(), 1)
        else:
            splitter = QtWidgets.QSplitter()
            splitter.setOrientation(QtCore.Qt.Orientation.Horizontal)
            splitter.addWidget(self._build_viewer())
            splitter.addWidget(self._build_controls())
            splitter.setSizes([940, 560])
            root.addWidget(splitter, 1)
        self.statusBar().showMessage("Waiting for DAQ state")

        self.setStyleSheet(
            """
            QMainWindow, QWidget { background:#f4f1e9; color:#172321;
              font-family:'Avenir Next','IBM Plex Sans','Helvetica Neue'; }
            QLabel#title { font-size:25px; font-weight:750; letter-spacing:2px; }
            QLabel#subtitle { color:#52605d; font-size:13px; }
            QLabel#endpoint { color:#5d6866; background:#e8e3d7;
              border-radius:7px; padding:7px 11px; font-family:Menlo; }
            QGroupBox { border:1px solid #cbc5b8; border-radius:8px;
              margin-top:12px; padding:12px 8px 8px; font-weight:700; }
            QGroupBox::title { subcontrol-origin:margin; left:10px;
              padding:0 5px; color:#1b6658; }
            QTabWidget::pane { border:1px solid #cbc5b8; border-radius:8px;
              background:#fbfaf5; }
            QTabBar::tab { background:#ddd7ca; padding:8px 13px; margin-right:2px; }
            QTabBar::tab:selected { background:#1b6658; color:white; }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
              background:#fffefa; border:1px solid #bbb4a7; border-radius:5px;
              padding:5px; selection-background-color:#e49c54; }
            QPushButton { background:#1b6658; color:white; border:0;
              border-radius:6px; padding:7px 12px; font-weight:650; }
            QPushButton:hover { background:#237d6b; }
            QPushButton#danger { background:#a13c2f; }
            QPushButton#secondary { background:#6a716e; }
            QScrollArea { border:0; }
            """
        )

    def _build_viewer(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        tools = QtWidgets.QHBoxLayout()
        tools.addWidget(QtWidgets.QLabel("Receiver"))
        self.receiver = combo(["0", "1"])
        self.receiver.currentIndexChanged.connect(self.refresh_view)
        tools.addWidget(self.receiver)
        self.product_label = ElidedLabel("No products received")
        self.product_label.setObjectName("subtitle")
        tools.addWidget(self.product_label, 1)
        self.auto_levels = QtWidgets.QCheckBox("Auto levels")
        self.auto_levels.setChecked(True)
        tools.addWidget(self.auto_levels)
        tools.addWidget(QtWidgets.QLabel("Column map"))
        self.column_map = combo(["Off"] + sorted(COLUMN_MAPS, reverse=True))
        if _default_column_map():  # 'default_map' of sensor_column_map.json (10c-site1-H5), fallback 10c
            self.column_map.setCurrentText(_default_column_map())
        self.column_map.setMinimumWidth(220)  # wider selector and pull-down list
        self.column_map.view().setMinimumWidth(220)
        self.column_map.setMinimumContentsLength(14)
        self.column_map.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.column_map.setToolTip(
            "Display only: reorder the CORE columns by JESD lane (64 columns) as measured from a "
            "light line (sensor_column_map.json). The start-up default is 'default_map' of that file (10c-site1-H5: build10c "
            "with the installation-site fibre patch, from the ZLP scans of 2026-11); '10c' is the plain build10c map. "
            "Files and dark subtraction are unchanged."
        )
        self._column_map_tooltip = self.column_map.toolTip()
        self.column_map.currentIndexChanged.connect(self.refresh_view)
        tools.addWidget(self.column_map)
        self.restart_accum = QtWidgets.QPushButton("Restart accumulation")
        self.restart_accum.setToolTip(
            "Start a new cumulative sum in the receiver (no receiver restart). "
            "The Cumulative tab shows, for the receiver selected at the top left, the sum of all "
            "128-frame buckets that receiver has seen since."
        )
        self.restart_accum.clicked.connect(self.restart_accumulation)
        tools.addWidget(self.restart_accum)
        self.save_cum = QtWidgets.QPushButton("Save cumulative")
        self.save_cum.setToolTip(
            "Save the current cumulative image of the selected receiver, and its column profile "
            "(mean over imaging rows 32..991), time stamped, as .npz files: in 'cumulative_saves' next to the GUI "
            "and in '<burst folder>/cumulative_saves' on the receiver host (ssh)."
        )
        self.save_cum.clicked.connect(self.save_cumulative)
        tools.addWidget(self.save_cum)
        self.lock_cum_levels = QtWidgets.QCheckBox("Lock cumulative levels")
        self.lock_cum_levels.setToolTip(
            "Keep the colour scale of the Cumulative tab fixed at the first image after a restart, "
            "so the growth of the sum is visible as brightening (auto levels hide it)."
        )
        tools.addWidget(self.lock_cum_levels)
        layout.addLayout(tools)

        self.viewer_tabs = QtWidgets.QTabWidget()
        self.representative_view = DetectorImageView()
        self.sum_view = DetectorImageView()
        self.cumulative_view = DetectorImageView()
        self.profile_plot = pg.PlotWidget()
        self.profile_plot.setLabel("bottom", "Detector column")
        self.profile_plot.setLabel("left", "Mean signal")
        self.profile_plot.showGrid(x=True, y=True, alpha=0.2)
        self.viewer_tabs.addTab(self.representative_view, "Single frame")
        self.viewer_tabs.addTab(self.sum_view, "128-frame sum")
        self.viewer_tabs.addTab(self.cumulative_view, "Cumulative")
        self.viewer_tabs.addTab(self.profile_plot, "Column profile")
        self.cum_profile_plot = pg.PlotWidget()
        self.cum_profile_plot.setLabel("bottom", "Detector column")
        self.cum_profile_plot.setLabel("left", "Mean cumulative signal (imaging rows)")
        self.cum_profile_plot.showGrid(x=True, y=True, alpha=0.2)
        self.viewer_tabs.addTab(self.cum_profile_plot, "Cumulative profile")
        # One persistent curve per profile plot, updated with setData (clear()+plot() every refresh re-created the item and
        # re-ran the auto-range/tick layout; a 1.5 px antialiased pen is also the slow path of the Qt stroker).
        self.profile_curve = self.profile_plot.plot(pen=pg.mkPen("#e1763f", width=1), antialias=False, connect="finite")
        self.cum_profile_curve = self.cum_profile_plot.plot(pen=pg.mkPen("#3f8fe1", width=1), antialias=False, connect="finite")
        self.viewer_tabs.currentChanged.connect(self.refresh_view)
        layout.addWidget(self.viewer_tabs, 1)
        return panel

    def _build_controls(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)

        lifecycle = QtWidgets.QGroupBox("Acquisition lifecycle")
        lifecycle_layout = QtWidgets.QVBoxLayout(lifecycle)
        self.acquisition_state = Badge("Connecting")
        lifecycle_layout.addWidget(self.acquisition_state)
        self.start_acquisition_button = QtWidgets.QPushButton("Start acquisition")
        self.start_acquisition_button.clicked.connect(
            lambda: self.send_control(
                "start_acquisition", {"command": "start_acquisition"}
            )
        )
        self.stop_acquisition_button = QtWidgets.QPushButton("Stop acquisition")
        self.stop_acquisition_button.setObjectName("danger")
        self.stop_acquisition_button.clicked.connect(self.stop_acquisition)
        lifecycle_layout.addWidget(self.start_acquisition_button)
        lifecycle_layout.addWidget(self.stop_acquisition_button)
        # Long multi-step jobs, visible from every tab: FPGA board jobs (bring-up, align, ...) and camera operations.
        self.board_job_badge = Badge("FPGA BOARDS: IDLE")
        self.board_job_badge.set_state("FPGA BOARDS: IDLE", True)
        self.board_job_detail = QtWidgets.QLabel("")
        self.board_job_detail.setWordWrap(True)
        self.board_job_detail.setObjectName("subtitle")
        self.camera_job_badge = Badge("CAMERA: IDLE")
        self.camera_job_badge.set_state("CAMERA: IDLE", True)
        self.camera_job_detail = QtWidgets.QLabel("")
        self.camera_job_detail.setWordWrap(True)
        self.camera_job_detail.setObjectName("subtitle")
        for widget in (self.board_job_badge, self.board_job_detail, self.camera_job_badge, self.camera_job_detail):
            lifecycle_layout.addWidget(widget)
        layout.addWidget(lifecycle)

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self._runtime_tab(), "Live controls")
        tabs.addTab(self._boards_tab(), "FPGA boards")
        tabs.addTab(self._restart_tab(), "Apply on restart")
        tabs.addTab(self._instrument_tab(), "Camera / detector")
        status = QtWidgets.QWidget()
        self.status_text = QtWidgets.QPlainTextEdit()
        self.status_text.setReadOnly(True)
        status_layout = QtWidgets.QVBoxLayout(status)
        status_layout.addWidget(self.status_text)
        tabs.addTab(status, "DAQ state")
        layout.addWidget(tabs, 1)
        return panel

    def _instrument_tab(self) -> QtWidgets.QWidget:
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        self.instrument_badge = Badge("INSTRUMENT OFFLINE")
        layout.addWidget(self.instrument_badge)
        description = QtWidgets.QLabel(
            "Read camera temperatures, bias/supply measurements, and FPGA link "
            "status through the supervisor. Reads also work while acquisition is stopped."
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        self.instrument_operation = QtWidgets.QLabel("No instrument operation")
        self.instrument_operation.setWordWrap(True)
        self.instrument_operation.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        layout.addWidget(self.instrument_operation)

        # DoEELS camera control (instrument service doeels_hardware / doeels_dryrun); hidden for read-only services.
        self.camera_control = QtWidgets.QGroupBox("Camera control")
        control_layout = QtWidgets.QGridLayout(self.camera_control)
        self.camera_state_label = QtWidgets.QLabel("")
        self.camera_state_label.setWordWrap(True)
        control_layout.addWidget(self.camera_state_label, 0, 0, 1, 2)
        self.camera_buttons = {}
        for row, column, command, title in (
            (1, 0, "camera.power_up", "Power up camera"),
            (1, 1, "detector.resync", "ADC resync"),
            (2, 0, "camera.power_down", "Power down camera"),
        ):
            button = QtWidgets.QPushButton(title)
            button.setObjectName("danger")
            button.clicked.connect(lambda _checked=False, c=command: self.camera_operation(c))
            control_layout.addWidget(button, row, column)
            self.camera_buttons[command] = button
        self.camera_abort_button = QtWidgets.QPushButton("Abort (between steps)")
        self.camera_abort_button.setObjectName("secondary")
        self.camera_abort_button.clicked.connect(
            lambda: self.send_control("instrument_abort", {"command": "operation.abort"})
        )
        control_layout.addWidget(self.camera_abort_button, 2, 1)
        control_layout.addWidget(MainWindow._zlp_gain_group(self), 3, 0, 1, 2)  # class call: tests build this tab on a bare widget
        self.camera_step_log = QtWidgets.QPlainTextEdit()
        self.camera_step_log.setReadOnly(True)
        self.camera_step_log.setMinimumHeight(180)
        self.camera_step_log.setPlaceholderText("Step log of the last camera operation")
        control_layout.addWidget(self.camera_step_log, 4, 0, 1, 2)
        self.camera_control.hide()
        layout.addWidget(self.camera_control)

        pages = QtWidgets.QTabWidget()
        self.instrument_read_buttons = {}
        self.instrument_read_status = {}
        for title, name, command, headings in (
            ("Temperatures", "temperature", "camera.read_temperature", ["Channel", "Readback"]),
            ("Biases / supplies", "biases", "camera.read_biases", ["Name", "Readback"]),
            ("FPGA links", "links", "detector.read_link_status", ["Module", "Host", "Status", "Register 420"]),
        ):
            page = QtWidgets.QWidget()
            page_layout = QtWidgets.QVBoxLayout(page)
            button = QtWidgets.QPushButton("Read " + title.lower())
            button.clicked.connect(
                lambda _checked=False, request=command: self.send_control(
                    "instrument_read", {"command": request}
                )
            )
            button.setEnabled(False)
            self.instrument_read_buttons[command] = button
            page_layout.addWidget(button)
            status = QtWidgets.QLabel("Not read")
            status.setWordWrap(True)
            status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            page_layout.addWidget(status)
            self.instrument_read_status[name] = status
            table = QtWidgets.QTableWidget(0, len(headings))
            table.setHorizontalHeaderLabels(headings)
            table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
            table.setMinimumHeight(230)
            setattr(self, "instrument_" + name + "_table", table)
            page_layout.addWidget(table)
            pages.addTab(page, title)
        pages.addTab(self._slow_control_page(), "Input masks / JESD")
        layout.addWidget(pages, 1)
        note = QtWidgets.QLabel(
            "Temperatures use the camera's Q/B/HS labels (board/head probes). "
            "Legacy link flags are latched; reading them does not clear status or reset links."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll.setWidget(content)
        return scroll

    def _zlp_gain_group(self) -> QtWidgets.QGroupBox:
        """ZLP gain words (`dsh gain`): HIGH / LOW / custom; sent alone by Apply, also at every camera power-up."""
        box = QtWidgets.QGroupBox("ZLP gain (DoEELS chip, before the ADCs)")
        grid = QtWidgets.QGridLayout(box)
        self.zlp_gain_preset = QtWidgets.QComboBox()
        for key in ("high", "low", "custom"):
            self.zlp_gain_preset.addItem(zlp_gain.PRESET_TITLES[key], key)
        self.zlp_gain_words = QtWidgets.QLineEdit(zlp_gain.format_words(zlp_gain.PRESETS["high"]))
        self.zlp_gain_words.setToolTip("Six 32-bit words, hex (0x...) or decimal, separated by spaces. "
                                       "The meaning of single bits is not known yet.")
        self.zlp_gain_words.setEnabled(False)
        self.zlp_gain_preset.currentIndexChanged.connect(lambda _index: MainWindow._zlp_gain_preset_changed(self))
        self.zlp_gain_apply = QtWidgets.QPushButton("Apply ZLP gain")
        self.zlp_gain_apply.setObjectName("danger")
        self.zlp_gain_apply.setEnabled(False)
        self.zlp_gain_apply.clicked.connect(lambda _checked=False: MainWindow.apply_zlp_gain(self))
        self.zlp_gain_status = QtWidgets.QLabel(zlp_gain.status_text({}))
        self.zlp_gain_status.setWordWrap(True)
        self.zlp_gain_status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        grid.addWidget(QtWidgets.QLabel("Setting"), 0, 0)
        grid.addWidget(self.zlp_gain_preset, 0, 1)
        grid.addWidget(self.zlp_gain_apply, 0, 2)
        grid.addWidget(QtWidgets.QLabel("Words"), 1, 0)
        grid.addWidget(self.zlp_gain_words, 1, 1, 1, 2)
        grid.addWidget(self.zlp_gain_status, 2, 0, 1, 3)
        return box

    def _zlp_gain_preset_changed(self) -> None:
        key = self.zlp_gain_preset.currentData()
        self.zlp_gain_words.setEnabled(key == "custom")
        if key in zlp_gain.PRESETS:
            self.zlp_gain_words.setText(zlp_gain.format_words(zlp_gain.PRESETS[key]))

    def apply_zlp_gain(self) -> None:
        try:
            words = zlp_gain.words_for(self.zlp_gain_preset.currentData(), self.zlp_gain_words.text())
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "ZLP gain", "Not sent: " + str(error))
            return
        answer = QtWidgets.QMessageBox.question(self, "ZLP gain", zlp_gain.confirm_text(words))
        if answer == QtWidgets.QMessageBox.StandardButton.Yes:
            self.send_control("instrument_operation", zlp_gain.request(words))

    def _update_instrument(self, instrument: dict) -> None:
        view = instrument_view(instrument)
        self.instrument_badge.set_state(
            "{} / {}".format("ONLINE" if view["online"] else "OFFLINE", view["mode"]),
            view["online"],
        )
        operation = view["operation"]
        busy = operation.get("state") == "running"
        self.instrument_operation.setText(operation_text(operation))
        if hasattr(self, "camera_job_badge") and operation.get("name") in self.CAMERA_LABELS:
            label = self.CAMERA_LABELS[operation["name"]]
            state = operation.get("state")
            if state == "running":
                self.camera_job_badge.set_state("{} RUNNING {}/{}".format(
                    label, min(operation.get("completed_steps", 0) + 1, operation.get("total_steps") or 0),
                    operation.get("total_steps") or "?"), None)
                self.camera_job_detail.setText(operation.get("step", ""))
            elif state in ("completed", "failed"):
                self.camera_job_badge.set_state("{} {}".format(label, "DONE" if state == "completed" else "FAILED"),
                                                state == "completed")
                self.camera_job_detail.setText(operation.get("error", ""))
        controls = [c for c in self.camera_buttons if c in view["commands"]]
        self.camera_control.setVisible(bool(controls))
        if controls:
            dry = instrument.get("capabilities", {}).get("dry_run")
            self.camera_control.setTitle("Camera control" + ("  (DRY RUN: nothing is sent)" if dry else ""))
            camera = instrument.get("camera", {})
            boards = instrument.get("detector", {}).get("boards", [])
            self.camera_state_label.setText(
                "Camera: {} ({}).  HTG tiles after last resync: {}".format(
                    camera.get("power_state", "unknown"), camera.get("power_state_source", "observed"),
                    ", ".join("{} {}".format(b.get("name"), b.get("status")) for b in boards) or "not checked",
                )
            )
            for command, button in self.camera_buttons.items():
                button.setEnabled(view["online"] and not busy and command in controls)
            self.zlp_gain_apply.setEnabled(view["online"] and not busy and zlp_gain.available(instrument))
            self.zlp_gain_apply.setToolTip("" if zlp_gain.available(instrument) else
                                           "The instrument service does not offer camera.set_gain (older version)")
            self.zlp_gain_status.setText(zlp_gain.status_text(instrument))
            if operation.get("name") in self.camera_buttons or operation.get("name") == zlp_gain.COMMAND:
                text = step_log_text(operation)
                if text != self.camera_step_log.toPlainText():
                    self.camera_step_log.setPlainText(text)
                    self.camera_step_log.verticalScrollBar().setValue(
                        self.camera_step_log.verticalScrollBar().maximum())
            self.camera_abort_button.setEnabled(view["online"] and busy)
        for command, button in self.instrument_read_buttons.items():
            button.setEnabled(view["online"] and not busy and command in view["commands"])
            button.setToolTip(
                "Configure FPGA module addresses in the server's instrument settings to enable link reads."
                if command == "detector.read_link_status" and command not in view["commands"]
                else ""
            )
        self.instrument_read_status["temperature"].setText(
            view["temperature_status"] + "\n" + view["temperature_warning"]
        )
        self.instrument_read_status["biases"].setText(view["bias_status"])
        self.instrument_read_status["links"].setText(view["link_status"])
        for name in ("temperature", "biases"):
            measurements = view["temperatures" if name == "temperature" else "biases"]
            table = getattr(self, "instrument_" + name + "_table")
            table.setRowCount(len(measurements))
            for row, (channel, value) in enumerate(measurements.items()):
                table.setItem(row, 0, QtWidgets.QTableWidgetItem(channel))
                table.setItem(row, 1, QtWidgets.QTableWidgetItem(measurement_text(value)))
        table = self.instrument_links_table
        table.setRowCount(len(view["links"]))
        for row, module in enumerate(view["links"]):
            value = module.get("register420")
            values = (module.get("module_id"), module.get("host"), module.get("status"),
                      "unknown" if value is None else "0x{:08x}".format(value))
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(value))
                item.setToolTip(json.dumps(module, indent=2))
                table.setItem(row, column, item)
        self._update_slow_control(instrument)

    def _slow_control_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        note = QtWidgets.QLabel(
            "SIMULATED TLBBTC slow controls. Eight input bits per board, not Ethernet ports "
            "or receiver source IDs. Mask changes do not alter incoming detector data."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.slow_board = QtWidgets.QComboBox()
        layout.addWidget(self.slow_board)
        self.slow_read = QtWidgets.QPushButton("Read selected board status")
        self.slow_read.clicked.connect(self._read_slow_control)
        layout.addWidget(self.slow_read)
        self.slow_read_status = QtWidgets.QLabel("Not enabled")
        self.slow_summary = QtWidgets.QLabel("No board selected")
        self.slow_actual = QtWidgets.QLabel("Actual disable mask: not read")
        self.slow_requested = QtWidgets.QLabel("Requested disable mask: read before editing")
        self.slow_verified = QtWidgets.QLabel("")
        for label in (self.slow_read_status, self.slow_summary, self.slow_actual,
                      self.slow_requested, self.slow_verified):
            label.setWordWrap(True)
            label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            layout.addWidget(label)
        mask = QtWidgets.QGroupBox("Requested inputs (checked = enabled, mask bit = 0)")
        grid = QtWidgets.QGridLayout(mask)
        self.slow_mask_boxes = []
        for index in range(8):
            checkbox = QtWidgets.QCheckBox("Input {} enabled".format(index))
            checkbox.toggled.connect(self._edit_slow_mask)
            self.slow_mask_boxes.append(checkbox)
            grid.addWidget(checkbox, index // 2, index % 2)
        layout.addWidget(mask)
        self.slow_apply = QtWidgets.QPushButton("Apply simulated mask and verify")
        self.slow_apply.clicked.connect(self._apply_slow_mask)
        layout.addWidget(self.slow_apply)
        self.slow_table = QtWidgets.QTableWidget(0, 7)
        self.slow_table.setHorizontalHeaderLabels(["Input", "Enabled", "RX valid", "FIFO empty",
                                                   "JESD raw", "Synced", "Blocking"])
        self.slow_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.slow_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.slow_table.setMinimumHeight(230)
        layout.addWidget(self.slow_table)
        faults = QtWidgets.QGroupBox("Emulator condition (JESD polarity is assumed)")
        form = QtWidgets.QFormLayout(faults)
        self.slow_fault = combo(["healthy", "stalled", "unsynchronized", "timeout",
                                 "malformed_reply", "missing_firmware", "readback_mismatch"])
        self.slow_fault_input = spin(0, 7, 6)
        form.addRow("Condition", self.slow_fault)
        form.addRow("Affected input", self.slow_fault_input)
        self.slow_fault_apply = QtWidgets.QPushButton("Set simulated condition")
        self.slow_fault_apply.clicked.connect(self._apply_slow_fault)
        form.addRow(self.slow_fault_apply)
        layout.addWidget(faults)
        self._slow_view = instrument_view({})
        self._slow_mask_dirty = False
        self._slow_edit_board = None
        self.slow_board.currentIndexChanged.connect(self._select_slow_board)
        self._paint_slow_control()
        return page

    def _pending_slow_mask(self) -> int:
        return sum(1 << index for index, box in enumerate(self.slow_mask_boxes) if not box.isChecked())

    def _select_slow_board(self, *_args) -> None:
        self._slow_mask_dirty = False
        self._paint_slow_control()

    def _edit_slow_mask(self, *_args) -> None:
        self._slow_mask_dirty = True
        self.slow_requested.setText("Requested disable mask: 0x{:02x}".format(self._pending_slow_mask()))

    def _read_slow_control(self) -> None:
        if self.slow_board.currentData() is not None:
            self.send_control("slow_read", {"command": "detector.read_slow_control",
                                             "board_id": self.slow_board.currentData()})

    def _apply_slow_mask(self) -> None:
        if self.slow_apply.isEnabled():
            self.send_control("slow_mask", {"command": "detector.set_input_mask",
                                             "board_id": self.slow_board.currentData(),
                                             "disable_mask": self._pending_slow_mask()})

    def _apply_slow_fault(self) -> None:
        if self.slow_fault_apply.isEnabled():
            self.send_control("slow_fault", {"command": "emulator.set_slow_control_fault",
                                              "board_id": self.slow_board.currentData(),
                                              "scenario": self.slow_fault.currentText(),
                                              "input_index": self.slow_fault_input.value()})

    def _update_slow_control(self, instrument: dict) -> None:
        self._slow_view = instrument_view(instrument)
        boards = self._slow_view["slow_control"].get("boards", [])
        ids = [self.slow_board.itemData(index) for index in range(self.slow_board.count())]
        if ids != [board["board_id"] for board in boards]:
            previous = self.slow_board.currentData()
            with QtCore.QSignalBlocker(self.slow_board):
                self.slow_board.clear()
                for board in boards:
                    self.slow_board.addItem("{} / board {} (configured position)".format(
                        board["label"], board["board_id"]), board["board_id"])
                index = self.slow_board.findData(previous)
                self.slow_board.setCurrentIndex(index if index >= 0 else 0)
            self._slow_mask_dirty = False
        self._paint_slow_control()

    def _paint_slow_control(self) -> None:
        view = self._slow_view
        board_id = self.slow_board.currentData()
        board = next((item for item in view["slow_control"].get("boards", [])
                      if item["board_id"] == board_id), {})
        data = board.get("data")
        record = board.get("read", {})
        busy = view["operation"].get("state") == "running"
        enabled = bool(view["online"] and view["slow_control"].get("enabled") and board and not busy)
        can_write = bool(enabled and view["can_write_simulated_mask"])
        fresh = bool(data is not None and not record.get("stale", True))
        self.slow_read.setEnabled(enabled and "detector.read_slow_control" in view["commands"])
        self.slow_apply.setEnabled(can_write and fresh)
        self.slow_fault_apply.setEnabled(can_write)
        self.slow_read_status.setText(read_status(record) if board else "TLBBTC emulator is not enabled")
        self.slow_summary.setText(slow_board_summary(board))
        self.slow_actual.setText("Actual disable mask: " + (
            "not read" if data is None else "0x{:02x}".format(data["disable_mask"])))
        verified = board.get("mask_verified")
        self.slow_verified.setText("No mask request yet" if verified is None else (
            "Requested mask readback verified" if verified else "Requested mask NOT verified; inspect read status"))
        for box in self.slow_mask_boxes:
            box.setEnabled(can_write and fresh)
        if data is not None and (not self._slow_mask_dirty or self._slow_edit_board != board_id):
            for index, box in enumerate(self.slow_mask_boxes):
                with QtCore.QSignalBlocker(box):
                    box.setChecked(not bool(data["disable_mask"] & (1 << index)))
            self._slow_edit_board = board_id
            self._slow_mask_dirty = False
        self.slow_requested.setText("Requested disable mask: " + (
            "read before editing" if data is None else "0x{:02x}".format(self._pending_slow_mask())))
        rows = [] if data is None else data.get("inputs", [])
        self.slow_table.setRowCount(len(rows))
        for row, item in enumerate(rows):
            values = (item["index"], item["enabled"], item["rx_valid"], item["fifo_empty"],
                      item["sync_raw"], item["synchronized"], item["blocking"])
            for column, value in enumerate(values):
                self.slow_table.setItem(row, column, QtWidgets.QTableWidgetItem(
                    str(value) if column == 0 else ("yes" if value else "no")))
        self.slow_table.setToolTip(json.dumps(data, indent=2))

    def _runtime_tab(self) -> QtWidgets.QWidget:
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)

        modes_box = QtWidgets.QGroupBox("Acquisition mode")
        modes_form = QtWidgets.QFormLayout(modes_box)
        self.mode_badge = QtWidgets.QLabel("state not read yet")
        self.mode_badge.setWordWrap(True)
        self.mode_badge.setObjectName("subtitle")
        modes_form.addRow(self.mode_badge)
        self.mode_current = QtWidgets.QLabel("")
        modes_form.addRow("Current mode", self.mode_current)
        self.mode_names = list(acquisition_modes.MODES)
        self.mode_combo = add_row(modes_form, "Switch to", combo([acquisition_modes.MODES[n]["label"] for n in self.mode_names]))
        self.mode_desc = QtWidgets.QLabel(acquisition_modes.MODES[self.mode_names[0]]["description"])
        self.mode_desc.setWordWrap(True)
        modes_form.addRow(self.mode_desc)
        self.mode_combo.currentIndexChanged.connect(
            lambda index: self.mode_desc.setText(acquisition_modes.MODES[self.mode_names[index]]["description"]))
        self.mode_button = QtWidgets.QPushButton("Switch mode...")
        self.mode_button.setToolTip("Shows exactly what will change (dark, BLR, burst and live stages) before anything is sent. "
                                    "The sensor map is a separate start-up setting (Apply on restart tab).")
        self.mode_button.clicked.connect(self.switch_mode)
        modes_form.addRow(self.mode_button)
        layout.addWidget(modes_box)
        self._mode_queue: list[dict] = []

        sets_box = QtWidgets.QGroupBox("Capture set (N bursts per stage, with manifest)")
        sets_form = QtWidgets.QFormLayout(sets_box)
        self.capture_set_spec = add_row(sets_form, "Stages", QtWidgets.QLineEdit(
            "raw:3,dark_subtracted:3,dark_blr:3,corrected:3,thresholded:3"))
        self.capture_set_spec.setToolTip(
            "stage:count, comma separated. Dark subtraction / BLR are switched on where a stage needs them "
            "(float mode needed). Writes a manifest (burst numbers per stage, flags, dark, sensor map, tiles) next to the bursts "
            "(<burst folder>/capture_sets) and in capture_sets/ beside the GUI.")
        self.capture_set_button = QtWidgets.QPushButton("Run capture set")
        self.capture_set_button.clicked.connect(self.run_capture_set_clicked)
        sets_form.addRow(self.capture_set_button)
        layout.addWidget(sets_box)

        processing = QtWidgets.QGroupBox("Processing (runtime, no restart)")
        proc_form = QtWidgets.QFormLayout(processing)
        self.proc_status = QtWidgets.QLabel("state not read yet")
        self.proc_status.setWordWrap(True)
        self.proc_status.setObjectName("subtitle")
        proc_form.addRow(self.proc_status)
        self.proc_dark = add_row(proc_form, "Subtract dark frame", QtWidgets.QCheckBox())
        self.proc_dark.setToolTip("Subtract the loaded dark (an all-zero dark until one is loaded). Needed by the dark_subtracted and "
                                  "dark_blr stages.")
        self.proc_blr = add_row(proc_form, "Apply BLR correction", QtWidgets.QCheckBox())
        self.proc_blr.setToolTip("Baseline restore from the BLR rows. Needed by the dark_blr stage.")
        self.proc_apply = QtWidgets.QPushButton("Apply processing settings")
        self.proc_apply.clicked.connect(self.apply_processing)
        proc_form.addRow(self.proc_apply)
        layout.addWidget(processing)

        thinned = QtWidgets.QGroupBox("Thinned visualization stream")
        form = QtWidgets.QFormLayout(thinned)
        self.thin_publish = add_row(form, "Publishing", QtWidgets.QCheckBox())
        self.thin_stage = add_row(form, "Processing stage", combo(STAGES))
        self.thin_rate = add_row(
            form, "Total refresh rate (Hz)", double_spin(0, 1000, 10)
        )
        self.thin_rep = add_row(form, "Representative frame", spin(0, 4095, 64))
        self.thin_include_rep = add_row(
            form, "Send single frame", QtWidgets.QCheckBox()
        )
        self.thin_include_sum = add_row(
            form, "Send bucket sum", QtWidgets.QCheckBox()
        )
        self.thin_include_cum = add_row(
            form, "Send cumulative sum", QtWidgets.QCheckBox()
        )
        self.thin_topic = add_row(form, "Topic prefix", QtWidgets.QLineEdit("stem"))
        self.thin_zlp_threshold = double_spin(0, 1e9)
        self.thin_core_threshold = double_spin(0, 1e9)
        form.addRow("ZLP threshold", self.thin_zlp_threshold)
        form.addRow("CoreLoss threshold", self.thin_core_threshold)
        self.thin_apply = QtWidgets.QPushButton("Apply visualization settings")
        self.thin_apply.clicked.connect(self.apply_thinned)
        form.addRow(self.thin_apply)
        layout.addWidget(thinned)

        dark = QtWidgets.QGroupBox("Dark frame")
        form = QtWidgets.QFormLayout(dark)
        self.dark_active = QtWidgets.QLabel("unknown")
        self.dark_active.setWordWrap(True)
        form.addRow("Active dark", self.dark_active)
        self.dark_warning = QtWidgets.QLabel("")
        self.dark_warning.setWordWrap(True)
        self.dark_warning.setStyleSheet("color:#a13c2f;")
        self.dark_warning.hide()
        form.addRow(self.dark_warning)
        self.dark_note = add_row(form, "Note", QtWidgets.QLineEdit())
        self.dark_note.setPlaceholderText("optional, stored with the dark")
        self.dark_keep_raw = add_row(form, "Keep raw bursts", QtWidgets.QCheckBox())
        self.dark_keep_raw.setToolTip(
            "Keep the two raw 128-frame bursts (~1 GB each) next to the archived dark."
        )
        self.dark_button = QtWidgets.QPushButton("Take dark")
        self.dark_button.setToolTip(
            "Capture one raw bucket per receiver, build a timestamped dark in the archive "
            "on the RX host, then offer to restart RX with it. Camera must be dark; do not "
            "restart, resync or re-align the FPGA boards between the dark and the data."
        )
        self.dark_button.clicked.connect(self.take_dark)
        self.dark_load_button = QtWidgets.QPushButton("Load archived dark...")
        self.dark_load_button.setObjectName("secondary")
        self.dark_load_button.setToolTip(
            "Restart RX with a dark from the archive (only valid if the FPGA boards were not "
            "restarted since it was taken)."
        )
        self.dark_load_button.clicked.connect(self.load_archived_dark)
        dark_buttons = QtWidgets.QHBoxLayout()
        dark_buttons.addWidget(self.dark_button)
        dark_buttons.addWidget(self.dark_load_button)
        form.addRow(dark_buttons)
        self.dark_status = QtWidgets.QLabel("Idle")
        self.dark_status.setWordWrap(True)
        self.dark_status.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        form.addRow("Status", self.dark_status)
        layout.addWidget(dark)

        burst = QtWidgets.QGroupBox("Controlled burst capture")
        form = QtWidgets.QFormLayout(burst)
        self.burst_state = Badge("Not armed")
        form.addRow("State", self.burst_state)
        self.burst_stage = add_row(form, "Processing stage", combo(STAGES))
        self.burst_path = add_row(
            form,
            "File template",
            QtWidgets.QLineEdit("/data/stem_burst_rx{receiver}_{capture}_{stage}.h5"),
        )
        self.burst_dataset = add_row(
            form, "Dataset", QtWidgets.QLineEdit("/frames")
        )
        self.burst_buckets = add_row(form, "Buckets / capture", spin(1, 4096, 1))
        self.burst_count = add_row(
            form, "Captures / arm (0 unlimited)", spin(0, 1_000_000, 1)
        )
        self.burst_rearm = add_row(form, "Re-arm after write", QtWidgets.QCheckBox())
        self.burst_strict = add_row(
            form, "Require complete buckets", QtWidgets.QCheckBox()
        )
        self.burst_zlp_threshold = double_spin(0, 1e9)
        self.burst_core_threshold = double_spin(0, 1e9)
        form.addRow("ZLP threshold", self.burst_zlp_threshold)
        form.addRow("CoreLoss threshold", self.burst_core_threshold)
        self.burst_configure = QtWidgets.QPushButton("Apply capture settings")
        self.burst_configure.setToolTip(
            "Update burst settings without starting a capture; accepted only while idle."
        )
        self.burst_configure.clicked.connect(lambda: self.apply_burst(""))
        self.burst_arm = QtWidgets.QPushButton("Apply settings and arm")
        self.burst_arm.setToolTip(
            "Update the settings, then capture the next eligible bucket sequence."
        )
        self.burst_arm.clicked.connect(lambda: self.apply_burst("arm"))
        self.burst_disarm = QtWidgets.QPushButton("Disarm after current burst")
        self.burst_disarm.setObjectName("secondary")
        self.burst_disarm.clicked.connect(lambda: self.burst_action("disarm"))
        self.burst_abort = QtWidgets.QPushButton("Abort current burst")
        self.burst_abort.setObjectName("danger")
        self.burst_abort.clicked.connect(lambda: self.burst_action("abort"))
        self.burst_live_buttons = [
            self.burst_configure,
            self.burst_arm,
            self.burst_disarm,
            self.burst_abort,
        ]
        buttons = QtWidgets.QGridLayout()
        buttons.addWidget(self.burst_configure, 0, 0)
        buttons.addWidget(self.burst_arm, 0, 1)
        buttons.addWidget(self.burst_disarm, 1, 0)
        buttons.addWidget(self.burst_abort, 1, 1)
        form.addRow(buttons)
        layout.addWidget(burst)
        layout.addStretch()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll.setWidget(content)
        return scroll

    BOARD_ROWS = [
        ("cable", "Slow control"),
        ("frame", "Frame number"),
        ("fps", "Frame rate"),
        ("readout", "Readout"),
        ("mask", "Disabled tiles"),
        ("unlocked", "Enabled tiles not locked"),
        ("restarts", "Restarts / align"),
        ("coarse", "Coarse offset"),
        ("link", "Frame link"),
        ("linkcnt", "Link packets / mismatches / errors"),
        ("cmac", "100GE ports aligned"),
        ("destoffset", "Per-port dest offset"),
    ]

    def _boards_tab(self) -> QtWidgets.QWidget:
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)

        use = QtWidgets.QGroupBox("Boards in use")
        use_layout = QtWidgets.QVBoxLayout(use)
        self.board_master_only = QtWidgets.QCheckBox("Master only (slave HTG unavailable)")
        self.board_master_only.setToolTip(
            "Skips the slave in every board step: status, bring-up, ADC lock check, frame-link sync, alignment, "
            "register access, 100GE path check and power cycle (the slave's NetBooter outlet is switched OFF). "
            "The receiver then expects only the master's tiles; the bottom half of the sensor stays empty."
        )
        self.board_master_only.setChecked(self.master_only)
        self.board_master_only.toggled.connect(self.on_master_only_toggled)
        use_layout.addWidget(self.board_master_only)
        self.board_master_note = QtWidgets.QLabel(
            "MASTER ONLY: the bottom half of the frame (slave tiles) is empty. Take a new dark after any change of "
            "this setting and after the next Sync receiver tiles."
        )
        self.board_master_note.setWordWrap(True)
        self.board_master_note.setObjectName("subtitle")
        self.board_master_note.setVisible(self.master_only)
        use_layout.addWidget(self.board_master_note)
        layout.addWidget(use)

        status = QtWidgets.QGroupBox("Board status")
        status_layout = QtWidgets.QVBoxLayout(status)
        self.board_table = QtWidgets.QTableWidget(len(self.BOARD_ROWS), len(BOARDS))
        self.board_table.setHorizontalHeaderLabels([b.capitalize() for b in BOARDS])
        self.board_table.setVerticalHeaderLabels([label for _, label in self.BOARD_ROWS])
        self.board_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.board_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.board_table.setMinimumHeight(390)
        status_layout.addWidget(self.board_table)
        row = QtWidgets.QHBoxLayout()
        self.board_refresh_button = QtWidgets.QPushButton("Refresh")
        self.board_refresh_button.clicked.connect(self.refresh_boards)
        row.addWidget(self.board_refresh_button)
        self.board_auto = QtWidgets.QCheckBox("Auto refresh (10 s)")
        self.board_auto.setChecked(True)
        row.addWidget(self.board_auto)
        row.addStretch()
        status_layout.addLayout(row)
        layout.addWidget(status)

        sync = QtWidgets.QGroupBox("Frame sync")
        sync_layout = QtWidgets.QGridLayout(sync)
        self.board_restart_button = QtWidgets.QPushButton("Restart both + resync link")
        self.board_restart_button.setToolTip(
            "Synchronized deskew FIFO restart on master and slave, master drives the frame "
            "link, slave loads the master frame number, counters cleared. Invalidates the dark."
        )
        self.board_restart_button.clicked.connect(self.board_restart_and_link)
        self.board_resync_button = QtWidgets.QPushButton("Resync frame link")
        self.board_resync_button.setToolTip(
            "Slave loads the master frame number again, then link counters are cleared."
        )
        self.board_resync_button.clicked.connect(self.board_link_resync)
        self.board_clear_button = QtWidgets.QPushButton("Clear link counters")
        self.board_clear_button.setObjectName("secondary")
        self.board_clear_button.clicked.connect(self.board_link_clear)
        sync_layout.addWidget(self.board_restart_button, 0, 0, 1, 2)
        sync_layout.addWidget(self.board_resync_button, 1, 0)
        sync_layout.addWidget(self.board_clear_button, 1, 1)
        layout.addWidget(sync)

        mask = QtWidgets.QGroupBox("Tile mask (both boards)")
        form = QtWidgets.QFormLayout(mask)
        self.board_mask = add_row(form, "Disable mask", QtWidgets.QLineEdit("0"))
        self.board_mask.setToolTip(
            "bit i = tile i ignored (tiles that are always disabled). 0 = none: with 'Auto mask' ticked in Full "
            "bring-up the tiles that do not lock are discovered and masked per board (today: 20-25, "
            "0x03f00000). 'Apply mask to both boards' applies exactly this value to both boards, so with 0 it "
            "enables every tile."
        )
        self.board_mask.textChanged.connect(self._board_mask_hint)
        self.board_mask_tiles = QtWidgets.QLabel("")
        form.addRow("Disabled tiles", self.board_mask_tiles)
        self._board_mask_hint()
        self.board_mask_button = QtWidgets.QPushButton("Apply mask to both boards")
        self.board_mask_button.clicked.connect(self.board_apply_mask)
        form.addRow(self.board_mask_button)
        self.board_sync_button = QtWidgets.QPushButton("Sync receiver tiles to FPGA masks")
        self.board_sync_button.setToolTip(
            "Reads both boards' masks, sets the receiver's expected_tile_ids to the tiles that are not masked "
            "(master i -> i, slave i -> 128+i) and restarts the receiver, so it no longer waits for masked tiles. "
            "Needs a running acquisition. Retake the dark afterwards."
        )
        self.board_sync_button.clicked.connect(self.board_sync_receiver)
        form.addRow(self.board_sync_button)
        layout.addWidget(mask)

        bringup = QtWidgets.QGroupBox("After a power cycle")
        bringup_layout = QtWidgets.QVBoxLayout(bringup)
        note = QtWidgets.QLabel(
            "Pings all 32 receiver/board paths, masks all tiles, resyncs the ADCs (DoEELS instrument "
            "service if it offers it, else resync_once on the old DAQ server), applies the mask above, then restarts both "
            "boards, resyncs the frame link and (if ticked) aligns the frames. Options: Auto mask disables tiles that do "
            "not lock (per board); Sync receiver and Align frames need a running acquisition. Takes about 2-4 minutes."
        )
        note.setWordWrap(True)
        note.setObjectName("subtitle")
        bringup_layout.addWidget(note)
        self.board_bringup_button = QtWidgets.QPushButton("Full bring-up (ADC resync)")
        self.board_bringup_button.setObjectName("danger")
        self.board_bringup_button.clicked.connect(self.board_full_bringup)
        self.board_bringup_align = QtWidgets.QCheckBox("Align frames afterwards")
        self.board_bringup_align.setToolTip("Needs a running acquisition (skipped with a log line otherwise).")
        self.board_bringup_align.setChecked(True)
        bringup_layout.addWidget(self.board_bringup_align)
        self.board_bringup_power = QtWidgets.QCheckBox("Power cycle the boards first (NetBooter; master only: master outlet only)")
        power = self.board_options.get("power") if self.board_options else None
        if power:
            self.board_bringup_power.setToolTip(
                f"Switches outlets {power['outlets']} of the NetBooter {power['host']} off together, waits "
                f"{power['off_seconds']:g} s, switches them on and waits for both FPGAs to load from flash "
                f"(up to {power['boot_wait_s']:g} s) before the steps below. Interrupts the data stream. Reverts to the flash image "
                "(JTAG-loaded firmware is lost)."
            )
            self.board_bringup_power.setChecked(bool(power.get("default_on", False)))
            bringup_layout.addWidget(self.board_bringup_power)
        else:
            self.board_bringup_power.setVisible(False)
        self.board_bringup_auto = QtWidgets.QCheckBox("Auto mask (tiles that do not lock)")
        self.board_bringup_auto.setToolTip(
            "Disable, per board, the tiles that still have no JESD lock after the 3 resyncs (instead of failing). "
            "The mask above then means 'always disabled'; set it to 0 to discover everything. Refuses if a board has "
            "no locked tile at all (camera off / cables)."
        )
        self.board_bringup_auto.setChecked(True)
        bringup_layout.addWidget(self.board_bringup_auto)
        self.board_bringup_sync = QtWidgets.QCheckBox("Sync receiver tiles afterwards (restarts it)")
        self.board_bringup_sync.setToolTip(
            "Set the receiver's expected tiles to the tiles that are not masked and restart the receiver; "
            "needs a running acquisition."
        )
        self.board_bringup_sync.setChecked(True)
        bringup_layout.addWidget(self.board_bringup_sync)
        self.board_bringup_dark = QtWidgets.QCheckBox("Take dark afterwards (camera must be dark; asks to confirm)")
        self.board_bringup_dark.setToolTip(
            "After a successful bring-up (including alignment) the Take dark button is pressed for you, so one press "
            "leaves the system ready. It still asks whether the camera is dark. Needs the receiver running."
        )
        bringup_layout.addWidget(self.board_bringup_dark)
        bringup_layout.addWidget(self.board_bringup_button)
        layout.addWidget(bringup)

        align = QtWidgets.QGroupBox("Frame alignment")
        align_layout = QtWidgets.QVBoxLayout(align)
        note = QtWidgets.QLabel(
            "Automatic: raw burst -> pattern-row position of every enabled link (on the RX host) -> "
            "per-link fine deskew + coarse per board + slave frame-link resync, repeated until every "
            "link is at sample 0 +-1 (at most 4 rounds, ~1 min each). Needs a running acquisition; "
            "invalidates the dark."
        )
        note.setWordWrap(True)
        note.setObjectName("subtitle")
        align_layout.addWidget(note)
        self.board_align_button = QtWidgets.QPushButton("Align frames (automatic)")
        self.board_align_button.setObjectName("danger")
        self.board_align_button.clicked.connect(self.board_align)
        align_layout.addWidget(self.board_align_button)
        layout.addWidget(align)

        regs = QtWidgets.QGroupBox("Register access")
        grid = QtWidgets.QGridLayout(regs)
        self.board_reg_board = combo(list(BOARDS) + ["both"])
        self.board_reg_addr = QtWidgets.QLineEdit("0x0426")
        self.board_reg_value = QtWidgets.QLineEdit()
        self.board_reg_value.setPlaceholderText("value (write only)")
        self.board_read_button = QtWidgets.QPushButton("Read")
        self.board_read_button.clicked.connect(lambda: self.board_register(False))
        self.board_write_button = QtWidgets.QPushButton("Write")
        self.board_write_button.setObjectName("danger")
        self.board_write_button.clicked.connect(lambda: self.board_register(True))
        grid.addWidget(self.board_reg_board, 0, 0)
        grid.addWidget(self.board_reg_addr, 0, 1)
        grid.addWidget(self.board_reg_value, 0, 2)
        grid.addWidget(self.board_read_button, 1, 1)
        grid.addWidget(self.board_write_button, 1, 2)
        layout.addWidget(regs)

        self.board_log = QtWidgets.QPlainTextEdit()
        self.board_log.setReadOnly(True)
        self.board_log.setMinimumHeight(160)
        self.board_log.setMaximumBlockCount(2000)
        layout.addWidget(self.board_log)

        self.board_buttons = [
            self.board_refresh_button,
            self.board_restart_button,
            self.board_resync_button,
            self.board_clear_button,
            self.board_mask_button,
            self.board_sync_button,
            self.board_bringup_button,
            self.board_align_button,
            self.board_read_button,
            self.board_write_button,
        ]
        if not self.board_options:
            for button in self.board_buttons:
                button.setEnabled(False)
            self.board_log.appendPlainText("Board control disabled (no --board-* options).")

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll.setWidget(content)
        return scroll

    def _restart_tab(self) -> QtWidgets.QWidget:
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)

        capabilities = QtWidgets.QGroupBox("Output allocations and endpoints")
        form = stacked_form(capabilities)
        self.restart_burst_enabled = add_row(
            form, "Allocate burst writer", QtWidgets.QCheckBox()
        )
        self.restart_burst_capacity = add_row(
            form, "Maximum burst buckets", spin(1, 4096, 1)
        )
        self.restart_thin_enabled = add_row(
            form, "Allocate thinned stream", QtWidgets.QCheckBox()
        )
        self.restart_thin_endpoint = add_row(
            form, "PUB bind endpoint", QtWidgets.QLineEdit("tcp://*:5556")
        )
        self.restart_thin_depth = add_row(form, "PUB queue depth", spin(1, 128, 2))
        self.restart_control_endpoint = add_row(
            form, "Control bind endpoint", QtWidgets.QLineEdit("tcp://*:5557")
        )
        layout.addWidget(capabilities)

        sensor_map = QtWidgets.QGroupBox("Sensor map (receiver remap, applied first in the tile gather)")
        form = stacked_form(sensor_map)
        self.restart_sensor_map = add_row(form, "Sensor map", QtWidgets.QComboBox())
        self.restart_sensor_map.addItem("none")
        self.restart_sensor_map.setToolTip(
            "none = native FPGA column order (the GUI 'Column map' selector then applies); a named map (e.g. 10c-site1-H5 for the "
            "installation site, 10c for LBNL) makes the RECEIVER remap columns and row-flip columns before any processing, so live view, "
            "bursts and cumulative are in sensor order and the GUI applies no map. Needs a restart; a dark must be retaken with the "
            "same map (it is not converted)."
        )
        layout.addWidget(sensor_map)

        processor = QtWidgets.QGroupBox("GPU processor")
        form = stacked_form(processor)
        self.restart_noop = add_row(form, "No reduction", QtWidgets.QCheckBox())
        self.restart_dark = add_row(
            form, "Subtract dark frame", QtWidgets.QCheckBox()
        )
        self.restart_dark_path = add_row(
            form, "Dark HDF5 path", QtWidgets.QLineEdit("/calibration/dark.h5")
        )
        self.restart_dark_dataset = add_row(
            form, "Dark dataset", QtWidgets.QLineEdit("/processed")
        )
        self.restart_valid = add_row(
            form, "Apply valid-pixel mask", QtWidgets.QCheckBox()
        )
        self.restart_valid_dataset = add_row(
            form, "Mask dataset", QtWidgets.QLineEdit("/valid_pixel_mask")
        )
        self.restart_blr = add_row(form, "Apply BLR", QtWidgets.QCheckBox())
        self.restart_blr_rows = spin(1, 512, 30)
        self.restart_blr_zlp = spin(1, 3840, 768)
        self.restart_blr_zgroup = spin(1, 3840, 4)
        self.restart_blr_cgroup = spin(1, 3840, 16)
        form.addRow("BLR edge rows", self.restart_blr_rows)
        form.addRow("BLR ZLP width", self.restart_blr_zlp)
        form.addRow("BLR ZLP group columns", self.restart_blr_zgroup)
        form.addRow("BLR CoreLoss group columns", self.restart_blr_cgroup)
        self.restart_dynamic = add_row(
            form, "Dynamic half-column mask", QtWidgets.QCheckBox()
        )
        self.restart_dynamic_window = spin(1, 129, 31)
        self.restart_dynamic_ratio = double_spin(0, 1e6, 1)
        self.restart_dynamic_offset = double_spin(0, 1e9, 500)
        self.restart_dynamic_edge = spin(0, 511, 32)
        form.addRow("Dynamic median window", self.restart_dynamic_window)
        form.addRow("Dynamic threshold ratio", self.restart_dynamic_ratio)
        form.addRow("Dynamic threshold offset", self.restart_dynamic_offset)
        form.addRow("Dynamic excluded edge rows", self.restart_dynamic_edge)
        self.restart_two_sided = add_row(
            form, "Two-sided outliers", QtWidgets.QCheckBox()
        )
        layout.addWidget(processor)

        acquisition = QtWidgets.QGroupBox("Acquisition geometry and continuous writer")
        form = stacked_form(acquisition)
        self.restart_receivers = spin(1, 8, 2)
        self.restart_frames = spin(1, 4096, 128)
        self.restart_source_mask = QtWidgets.QLineEdit("0x0f")
        form.addRow("Receivers", self.restart_receivers)
        form.addRow("Frames per bucket", self.restart_frames)
        form.addRow("Expected source mask", self.restart_source_mask)
        self.restart_header = spin(0, 65535, 42)
        self.restart_payload = spin(0, 65535, 7680)
        self.restart_slack = spin(0, 10_000_000, 512)
        form.addRow("Packet header bytes", self.restart_header)
        form.addRow("Packet payload bytes", self.restart_payload)
        form.addRow("Batch-close slack packets", self.restart_slack)
        self.restart_gpu_headers = QtWidgets.QCheckBox()
        self.restart_hds = QtWidgets.QCheckBox()
        self.restart_duplicate = QtWidgets.QCheckBox()
        self.restart_latency = QtWidgets.QCheckBox()
        form.addRow("GPU header extraction", self.restart_gpu_headers)
        form.addRow("Header/data split", self.restart_hds)
        form.addRow("Duplicate tile prefix", self.restart_duplicate)
        form.addRow("Capture latency", self.restart_latency)
        self.restart_writer = add_row(
            form, "Continuous HDF5 writer", QtWidgets.QCheckBox()
        )
        self.restart_writer_path = add_row(
            form, "Continuous file", QtWidgets.QLineEdit("/data/stem_continuous.h5")
        )
        self.restart_writer_dataset = add_row(
            form, "Continuous dataset", QtWidgets.QLineEdit("/processed")
        )
        self.restart_writer_concurrent = add_row(
            form, "Writer buffers", spin(1, 64, 3)
        )
        layout.addWidget(acquisition)

        advanced = QtWidgets.QGroupBox("Advanced restart override")
        advanced_layout = QtWidgets.QVBoxLayout(advanced)
        advanced_help = QtWidgets.QLabel(
            "Optional JSON object merged into the YAML configuration. "
            "Use this for DAQIRI NIC, queue, memory-region, or flow changes."
        )
        advanced_help.setWordWrap(True)
        advanced_layout.addWidget(advanced_help)
        self.restart_override = QtWidgets.QPlainTextEdit()
        self.restart_override.setPlaceholderText(
            '{"daqiri":{"cfg":{"rx_meta_buffers":2048}}}'
        )
        self.restart_override.setMaximumHeight(95)
        advanced_layout.addWidget(self.restart_override)
        layout.addWidget(advanced)

        actions = QtWidgets.QVBoxLayout()
        self.stage_restart_button = QtWidgets.QPushButton("Stage restart settings")
        self.stage_restart_button.clicked.connect(lambda: self.stage_restart(False))
        self.discard_restart_button = QtWidgets.QPushButton("Discard staged changes")
        self.discard_restart_button.setObjectName("secondary")
        self.discard_restart_button.clicked.connect(
            lambda: self.send_control("discard", {"command": "discard_restart"})
        )
        self.restart_acquisition_button = QtWidgets.QPushButton(
            "Apply settings and restart acquisition"
        )
        self.restart_acquisition_button.setObjectName("danger")
        self.restart_acquisition_button.clicked.connect(
            lambda: self.stage_restart(True)
        )
        self.restart_setting_buttons = [
            self.stage_restart_button,
            self.discard_restart_button,
            self.restart_acquisition_button,
        ]
        actions.addWidget(self.stage_restart_button)
        actions.addWidget(self.discard_restart_button)
        actions.addWidget(self.restart_acquisition_button)
        layout.addLayout(actions)
        layout.addStretch()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll.setWidget(content)
        return scroll

    def _start_workers(
        self, stream_endpoint: str, control_endpoint: str, topic: str
    ) -> None:
        self.stream_thread: QtCore.QThread | None = None
        self.stream_worker: StreamWorker | None = None
        if not self.controls_only:
            self.stream_thread = QtCore.QThread(self)
            self.stream_worker = StreamWorker(stream_endpoint, topic)
            self.stream_worker.moveToThread(self.stream_thread)
            self.stream_thread.started.connect(self.stream_worker.start)
            self.stream_worker.product.connect(self.on_product)
            self.stream_worker.status.connect(self.on_stream_status)
            self.stream_thread.start()

        self.control_thread = QtCore.QThread(self)
        self.control_worker = ControlWorker(control_endpoint)
        self.control_worker.moveToThread(self.control_thread)
        self.control_thread.started.connect(self.control_worker.start)
        self.control_request.connect(self.control_worker.enqueue)
        self.control_worker.response.connect(self.on_control_response)
        self.control_worker.status.connect(self.on_control_status)
        self.control_thread.start()

    LIFECYCLE_VERBS = {
        "start_acquisition": "START",
        "restart": "RESTART",
        "stop_acquisition": "STOP",
    }

    def _note(self, text: str) -> None:
        """Status-bar message from the GUI thread; from worker threads (Align) only stderr/log (Qt is not thread safe)."""
        if threading.current_thread() is threading.main_thread():
            self.statusBar().showMessage(text, 8000)
        else:
            print(text, file=sys.stderr, flush=True)

    def _coordinate_arm(self, request: dict) -> dict:
        """Burst arm on several receiver hosts: give every host the same first {capture} number.

        base = max(next_capture_number of this host, of every aux host); the arm is sent to the aux hosts here (best
        effort, failures only warn) and the returned request (with capture_index_base) goes to the main host as usual.
        A host never goes below its own counter, so numbers only ever increase. Single host: request unchanged.
        """
        burst = request.get("burst_writer") if request.get("command") == "set_runtime" else None
        if not burst or burst.get("action") != "arm" or not AUX_CONTROL_ENDPOINTS:
            return request
        base = int((getattr(self, "last_state", None) or {}).get("burst_writer", {}).get("next_capture_number", 0) or 0)
        reachable = []
        for endpoint in AUX_CONTROL_ENDPOINTS:
            try:
                state = self._control_call({"command": "get_state"}, 1500, endpoint)
                base = max(base, int(state.get("burst_writer", {}).get("next_capture_number", 0) or 0))
                reachable.append(endpoint)
            except Exception as error:  # noqa: BLE001 - an aux host that is down must not block the main host
                self._note(f"burst numbering: aux host {endpoint} not reachable ({error})")
        coordinated = {**request, "burst_writer": {**burst, "capture_index_base": base}}
        for endpoint in reachable:
            try:
                reply = self._control_call(coordinated, 5000, endpoint)
                if not reply.get("ok", True):
                    raise RuntimeError(reply.get("error", "refused"))
            except Exception as error:  # noqa: BLE001
                self._note(f"burst arm on aux host {endpoint} failed: {error}")
        return coordinated

    def send_control(self, tag: str, request: dict) -> None:
        request = self._coordinate_arm(request)
        verb = self.LIFECYCLE_VERBS.get(request.get("command", ""))
        if verb:
            self.lifecycle_request = (verb, time.monotonic())
            self.acquisition_state.set_state(f"{verb} REQUESTED", None)
            self.start_acquisition_button.setEnabled(False)
        if tag in {"apply_thinned", "apply_burst"}:
            self._last_stage_request = (tag, request)  # re-sent after the dark/BLR flags are switched on (see on_control_response)
        self.control_request.emit(tag, request)

    def poll_control(self, initial: bool = False) -> None:
        if self.lifecycle_request is not None:
            self._show_lifecycle(getattr(self, "last_lifecycle", ""), False, fresh=False)
        if self.control_poll_pending or time.monotonic() < self.next_control_poll_at:
            return
        self.control_poll_pending = True
        self.send_control("initial" if initial else "poll", {"command": "get_state"})

    @QtCore.Slot(str, bool)
    def on_stream_status(self, text: str, good: bool) -> None:
        if self.stream_badge is not None:
            self.stream_badge.set_state(
                "DATA ONLINE" if good else "DATA OFFLINE", good
            )
        self.statusBar().showMessage(text, 5000)

    @QtCore.Slot(str, bool)
    def on_control_status(self, text: str, good: bool) -> None:
        self.control_badge.set_state(
            "CONTROL ONLINE" if good else "CONTROL OFFLINE", good
        )
        if not good:
            self.statusBar().showMessage(text, 5000)

    @QtCore.Slot(str, object, object)
    def on_product(self, topic: str, metadata: dict, arrays: dict) -> None:
        receiver = int(metadata["receiver_id"])
        self.products[receiver] = Product(topic, metadata, arrays, time.time())
        if "cumulative" in arrays and isinstance(metadata.get("accumulation"), dict):
            self.cumulative[receiver] = (metadata["accumulation"], arrays["cumulative"])
        self.dirty_receivers.add(receiver)
        if (
            self.acquisition_running is not False
            and self.stream_badge is not None
        ):
            self.stream_badge.set_state("DATA ONLINE", True)
        if self.receiver.findText(str(receiver)) < 0:
            self.receiver.addItem(str(receiver))

    def render_latest(self) -> None:
        if not self.receiver.currentText():
            return
        receiver = int(self.receiver.currentText())
        if receiver not in self.dirty_receivers:
            return
        self.dirty_receivers.discard(receiver)
        self.refresh_view()

    @staticmethod
    def display_levels(image: np.ndarray) -> tuple[float, float] | None:
        sample = image[::8, ::8]
        finite = sample[np.isfinite(sample)]
        if finite.size == 0:
            return None
        low, high = np.percentile(finite, (1.0, 99.5))
        if low == high:
            high = low + 1.0
        return float(low), float(high)

    @staticmethod
    def column_profile(image: np.ndarray) -> np.ndarray:
        """Mean over the imaging rows per column, float64, NaN/inf-safe: columns without a finite pixel give NaN (not drawn)."""
        rows = imaging_rows(image)
        finite = np.isfinite(rows)
        counts = finite.sum(axis=0)
        total = np.where(finite, rows, 0.0).sum(axis=0, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(counts > 0, total / np.maximum(counts, 1), np.nan)

    def refresh_view(self) -> None:
        """Timed wrapper: a render slower than 0.4 s is reported (status bar + stderr) with its breakdown."""
        t0 = time.perf_counter()
        self._perf = {}
        self._refresh_view()
        total = time.perf_counter() - t0
        if total > 0.4:
            parts = ", ".join(f"{k} {v * 1000:.0f} ms" for k, v in self._perf.items())
            text = f"slow render: tab {self.viewer_tabs.currentIndex()} took {total * 1000:.0f} ms ({parts})"
            print(text, file=sys.stderr, flush=True)
            self.statusBar().showMessage(text, 8000)

    def _refresh_view(self) -> None:
        if not self.receiver.currentText():
            return
        product = self.products.get(int(self.receiver.currentText()))
        if product is None:
            return
        metadata, arrays = product.metadata, product.arrays
        complete = "complete" if metadata["complete"] else "INCOMPLETE"
        self.product_label.setText(
            f"{metadata['processing_stage']}  |  batch {metadata['batch_index']}  |  "
            f"first frame {metadata['first_frame']}  |  {complete}"
        )
        map_name, column_map = self._active_column_map(metadata)
        t_map = time.perf_counter()
        if column_map is not None and metadata.get("assembly_mode") == "fpga_tiles":
            arrays = {
                name: apply_column_map(image, column_map)
                for name, image in arrays.items()
                if name != "cumulative"
            }
        self._perf["column map"] = time.perf_counter() - t_map
        tab = self.viewer_tabs.currentIndex()
        receiver = int(self.receiver.currentText())
        view_key = (receiver, tab)
        auto_range = view_key not in self.rendered_views
        if tab == 0 and "representative" in arrays:
            levels = (
                self.display_levels(arrays["representative"])
                if self.auto_levels.isChecked()
                else None
            )
            self.representative_view.set_image(
                arrays["representative"],
                levels=levels,
                auto_range=auto_range,
            )
        elif tab == 1 and "sum" in arrays:
            levels = (
                self.display_levels(arrays["sum"])
                if self.auto_levels.isChecked()
                else None
            )
            self.sum_view.set_image(
                arrays["sum"], levels=levels, auto_range=auto_range
            )
        elif tab == 2:
            combined = self.combined_cumulative()
            if combined is None:
                self.product_label.setText(
                    "Cumulative: no data yet (receiver must send the cumulative part)"
                )
                return
            image = combined["image"]
            if column_map is not None and metadata.get("assembly_mode") == "fpga_tiles":
                image = apply_column_map(image, column_map)
            since = (
                time.strftime("%H:%M:%S", time.localtime(self.accumulation_started))
                if self.accumulation_started
                else "receiver start/last restart"
            )
            sample = imaging_rows(image)[::8, ::8]  # imaging rows only (not the reference/BLR rows)
            finite = sample[np.isfinite(sample)]
            stats = (
                f"mean {float(finite.mean()):.4g}  max {float(finite.max()):.4g} (imaging rows)"
                if finite.size
                else "no finite pixels"
            )
            self.product_label.setText(
                f"cumulative {metadata['processing_stage']}  |  epoch {combined['epoch']}  |  "
                f"receiver {combined['receivers'][0]}  |  {combined['buckets']} buckets  |  "
                f"{combined['frames']} frames (effective {combined['effective_frames']:.0f})  |  "
                f"{stats}  |  since {since}"
            )
            levels = self.display_levels(image) if self.auto_levels.isChecked() else None
            if self.lock_cum_levels.isChecked():
                if combined["epoch"] not in self.cumulative_levels and levels is not None:
                    self.cumulative_levels = {combined["epoch"]: levels}
                levels = self.cumulative_levels.get(combined["epoch"], levels)
            self.cumulative_view.set_image(image, levels=levels, auto_range=auto_range)
        elif tab == 3:
            profile_source = arrays.get("sum", arrays.get("representative"))
            if profile_source is None:
                return
            t_p = time.perf_counter()
            profile = self.column_profile(profile_source)  # imaging rows only
            self._perf["profile"] = time.perf_counter() - t_p
            t_p = time.perf_counter()
            self.profile_curve.setData(profile, connect="finite")
            self._perf["plot"] = time.perf_counter() - t_p
        elif tab == 4:
            combined = self.combined_cumulative()
            if combined is None:
                self.product_label.setText(
                    "Cumulative profile: no data yet (receiver must send the cumulative part)"
                )
                return
            image = combined["image"]
            if column_map is not None and metadata.get("assembly_mode") == "fpga_tiles":
                image = apply_column_map(image, column_map)
            t_p = time.perf_counter()
            profile = self.column_profile(image)
            self._perf["profile"] = time.perf_counter() - t_p
            t_p = time.perf_counter()
            self.cum_profile_curve.setData(profile, connect="finite")
            self._perf["plot"] = time.perf_counter() - t_p
            self.product_label.setText(
                f"cumulative profile  |  epoch {combined['epoch']}  |  receiver {combined['receivers'][0]}  |  "
                f"{combined['buckets']} buckets  |  {combined['frames']} frames"
            )
        self.rendered_views.add(view_key)

    def save_cumulative(self) -> None:
        """Save the selected receiver's current cumulative image and its imaging-row column profile (.npz, time stamped)."""
        combined = self.combined_cumulative()
        if combined is None:
            self.statusBar().showMessage("Save cumulative: no cumulative data yet", 8000)
            return
        raw = np.asarray(combined["image"])
        product = self.products.get(combined["receivers"][0])
        metadata = product.metadata if product is not None else {}
        map_name, column_map = self._active_column_map(metadata)
        mapped = raw
        if column_map is not None and metadata.get("assembly_mode") == "fpga_tiles":
            mapped = apply_column_map(raw, column_map)
        profile = np.nanmean(imaging_rows(mapped), axis=0)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cumulative_saves")
        os.makedirs(folder, exist_ok=True)
        base = f"cumulative_rx{combined['receivers'][0]}_{stamp}"
        info = dict(
            receiver=combined["receivers"][0],
            epoch=combined["epoch"],
            buckets=combined["buckets"],
            frames=combined["frames"],
            effective_frames=combined["effective_frames"],
            stage=str(metadata.get("processing_stage", "")),
            column_map=map_name,
            saved_local_time=stamp,
        )
        import io

        blobs = {}
        for name, arrays in (
            (base + ".npz", dict(cumulative=mapped, cumulative_unmapped=raw, info=json.dumps(info))),
            (base + "_profile.npz", dict(profile=profile, rows="32..991", info=json.dumps(info))),
        ):
            buffer = io.BytesIO()
            np.savez(buffer, **arrays)
            blobs[name] = buffer.getvalue()
            with open(os.path.join(folder, name), "wb") as handle:
                handle.write(blobs[name])
        remote = self.remote_burst_folder()
        if remote is None:
            self.statusBar().showMessage(f"Saved locally in {folder} (no igx burst folder known)", 15000)
            return
        self.statusBar().showMessage(f"Saved locally in {folder}; copying to {remote[0]}:{remote[1]} ...", 15000)
        threading.Thread(target=self._upload_saves, args=(remote, blobs), daemon=True).start()

    def remote_burst_folder(self):
        """(ssh host, host path) of '<burst folder>/cumulative_saves' on the receiver host, or None.

        The burst folder is the directory of the burst filepath template (container path, normally /data); it is
        mapped to the host through the dark archive mount (host archive_dir <-> container_dir)."""
        o = self.dark_options
        if not (o.get("host") and o.get("archive_dir") and o.get("container_dir")):
            return None
        burst_dir = os.path.dirname(self.burst_path.text().strip()).rstrip("/") or "/data"
        host_parts = o["archive_dir"].rstrip("/").split("/")
        cont_parts = o["container_dir"].rstrip("/").split("/")
        while host_parts and cont_parts and host_parts[-1] == cont_parts[-1]:
            host_parts.pop()
            cont_parts.pop()
        host_mount, cont_mount = "/".join(host_parts), "/".join(cont_parts)
        if not cont_mount or not (burst_dir == cont_mount or burst_dir.startswith(cont_mount + "/")):
            return None
        return o["host"], f"{host_mount}{burst_dir[len(cont_mount):]}/cumulative_saves"

    def _upload_saves(self, remote, blobs: dict) -> None:
        host, folder = remote
        try:
            for name, data in blobs.items():
                target = f"{folder}/{name}"
                run = subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
                     f"mkdir -p {folder} && cat > {target}.part && mv {target}.part {target}"],
                    input=data, capture_output=True, timeout=120,
                )
                if run.returncode != 0:
                    raise RuntimeError(run.stderr.decode(errors="replace").strip()[-200:] or f"exit {run.returncode}")
            message = f"Saved on {host}:{folder} (and locally)"
        except Exception as error:  # pragma: no cover - environment dependent
            message = f"igx copy FAILED ({error}); the local copy is saved"
        self.save_message.emit(message)

    def run_capture_set_clicked(self) -> None:
        state = getattr(self, "last_state", None)
        if not state or not self.acquisition_running:
            QtWidgets.QMessageBox.warning(self, "Capture set", "The receiver must be running (state not read yet).")
            return
        if self.dark_job is not None:
            QtWidgets.QMessageBox.warning(self, "Capture set", "A dark is being taken or loaded; wait until it finishes.")
            return
        try:
            spec = capture_set.parse_spec(self.capture_set_spec.text())
        except capture_set.CaptureSetError as error:
            QtWidgets.QMessageBox.warning(self, "Capture set", str(error))
            return
        problems = capture_set.check_possible(state, spec)
        if problems:
            QtWidgets.QMessageBox.warning(self, "Capture set not possible", "Nothing was taken:\n\n- " + "\n- ".join(problems))
            return
        total = sum(count for _, count in spec)
        answer = QtWidgets.QMessageBox.question(
            self, "Capture set",
            f"Take {total} burst(s): " + ", ".join(f"{stage} x{count}" for stage, count in spec)
            + ".\n\nDark subtraction and BLR are switched on where a stage needs them and stay on afterwards; "
              "the burst writer is left disarmed. Continue?")
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        template = (state.get("burst_writer") or {}).get("filepath_template") or self.burst_path.text().strip()
        self.capture_set_button.setEnabled(False)
        threading.Thread(target=self._run_capture_set, args=(spec, template, self.remote_burst_folder()), daemon=True).start()

    def _run_capture_set(self, spec, template: str, remote) -> None:
        try:
            manifest = capture_set.run_capture_set(
                lambda request: self._control_call(request, 8000), spec, template,
                log=lambda text: self.save_message.emit("Capture set: " + text))
            stamp = time.strftime("%Y%m%d_%H%M%S")
            name = f"capture_set_{stamp}.json"
            folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_sets")
            os.makedirs(folder, exist_ok=True)
            data = capture_set.manifest_json(manifest).encode()
            with open(os.path.join(folder, name), "wb") as handle:
                handle.write(data)
            numbers = ", ".join(f"{e['stage']} {e['burst_numbers'][0]}-{e['burst_numbers'][-1]}" for e in manifest["entries"] if e["burst_numbers"])
            self.save_message.emit(f"Capture set done ({numbers}); manifest {name} saved in {folder}")
            if remote is not None:
                remote_folder = remote[1].rsplit("/", 1)[0] + "/capture_sets"
                self._upload_saves((remote[0], remote_folder), {name: data})
        except Exception as error:  # pragma: no cover - needs a receiver
            self.save_message.emit(f"Capture set FAILED: {error}")
        finally:
            self.capture_set_done.emit()

    def update_mode_badge(self, state: dict) -> None:
        self.mode_badge.setText(acquisition_modes.badge(state))
        name = acquisition_modes.matching_mode(state)
        self.mode_current.setText(acquisition_modes.MODES[name]["label"] if name else "custom (settings do not match a mode)")

    def switch_mode(self) -> None:
        state = getattr(self, "last_state", None)
        if not state or not self.acquisition_running:
            QtWidgets.QMessageBox.warning(self, "Acquisition mode", "The receiver must be running (state not read yet).")
            return
        if self.dark_job is not None:
            QtWidgets.QMessageBox.warning(self, "Acquisition mode", "A dark is being taken or loaded; wait until it finishes.")
            return
        name = self.mode_names[self.mode_combo.currentIndex()]
        plan = acquisition_modes.plan(state, name)
        if plan["noop"]:
            QtWidgets.QMessageBox.information(self, "Acquisition mode", "The receiver is already in this mode.")
            return
        restart = plan["restart_updates"]
        if restart:
            guard = receiver_ops.restart_stage_problems(
                restart, sensor_maps_available=None)
            if guard:
                QtWidgets.QMessageBox.warning(self, "Settings the receiver would refuse", "Nothing was sent:\n\n- " + "\n- ".join(guard))
                return
        text = ("These settings will change:\n\n- " + "\n- ".join(plan["changes"])
                + ("\n\nNOTE:\n- " + "\n- ".join(plan["problems"]) if plan["problems"] else ""))
        if restart:
            text += "\n\nThe receiver will be RESTARTED (about 1 minute without data)."
        answer = QtWidgets.QMessageBox.question(
            self, f"Switch to: {acquisition_modes.MODES[name]['label']}", text)
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self._mode_queue = list(plan["requests"])
        if restart:
            self._mode_queue.append({"command": "stage_restart", "updates": restart, "_restart": True})
        self._mode_next()

    def _mode_next(self) -> None:
        """Send the queued mode requests one after the other (each is sent after the previous one was accepted)."""
        if not self._mode_queue:
            self.statusBar().showMessage("Mode switched", 5000)
            return
        request = dict(self._mode_queue.pop(0))
        if request.pop("_restart", False):
            self.restart_after_stage = True
            self.send_control("stage_and_restart", request)
        else:
            self.send_control("apply_mode", request)

    def runtime_flags_available(self, state: dict | None = None) -> bool:
        """True when the receiver was started with processor.always_float: dark/BLR/dark loading/burst type switch without a restart."""
        state = getattr(self, "last_state", None) if state is None else state
        return bool(((state or {}).get("processor_state") or {}).get("runtime_switchable"))

    def apply_processing(self) -> None:
        self.send_control("apply_processing", {
            "command": "set_runtime",
            "processor": {"subtract_dark_frame": self.proc_dark.isChecked(), "apply_blr_correction": self.proc_blr.isChecked()},
        })

    def update_processing_status(self, state: dict) -> None:
        info = state.get("processor_state") or {}
        available = bool(info.get("runtime_switchable"))
        for widget in (self.proc_dark, self.proc_blr, self.proc_apply):
            widget.setEnabled(available)
        if not available:
            self.proc_status.setText(
                "Fixed at receiver start (processor.always_float is off): change these on the Apply on restart tab (restart needed)."
            )
            return
        dark = info.get("dark_path") or "none (all zeros)"
        age = ""
        if info.get("dark_loaded_unix"):
            age = " (loaded " + time.strftime("%H:%M:%S", time.localtime(info["dark_loaded_unix"])) + ")"
        warning = info.get("dark_remap_warning")
        self.proc_status.setText(
            f"dark subtraction {'ON' if info.get('subtract_dark_frame') else 'off'}, "
            f"BLR {'ON' if info.get('apply_blr_correction') else 'off'}  |  dark: {dark}{age}"
            + (f"\nWARNING: {warning}" if warning else "")
        )

    def apply_thinned(self) -> None:
        request = {
            "command": "set_runtime",
            "thinned_stream": {
                "publishing": self.thin_publish.isChecked(),
                "processing_stage": self.thin_stage.currentText(),
                "topic_prefix": self.thin_topic.text(),
                "total_refresh_hz": self.thin_rate.value(),
                "representative_frame_index": self.thin_rep.value(),
                "include_representative_frame": self.thin_include_rep.isChecked(),
                "include_bucket_sum": self.thin_include_sum.isChecked(),
                "include_cumulative": self.thin_include_cum.isChecked(),
                "threshold": {
                    "zlp": self.thin_zlp_threshold.value(),
                    "core_loss": self.thin_core_threshold.value(),
                },
            },
        }
        self.send_control("apply_thinned", request)

    def restart_accumulation(self) -> None:
        """Ask the receiver to start a new cumulative sum (no receiver restart)."""
        self.cumulative.clear()
        self.accumulation_started = time.time()
        self.rendered_views = {key for key in self.rendered_views if key[1] != 2}
        self.send_control(
            "restart_accumulation",
            {
                "command": "set_runtime",
                "thinned_stream": {"accumulation": {"action": "restart"}},
            },
        )
        self.refresh_view()

    def combined_cumulative(self):
        """Cumulative snapshot of the receiver selected at the top left (that receiver only)."""
        if not self.receiver.currentText():
            return None
        receiver = int(self.receiver.currentText())
        entry = self.cumulative.get(receiver)
        if entry is None:
            return None
        meta, image = entry
        return {
            "image": image,
            "epoch": meta["epoch"],
            "receivers": [receiver],
            "buckets": meta["buckets"],
            "frames": meta["frames"],
            "effective_frames": meta["effective_frames"],
        }

    def burst_payload(self, action: str) -> dict:
        return {
            "command": "set_runtime",
            "burst_writer": {
                "action": action,
                "processing_stage": self.burst_stage.currentText(),
                "filepath_template": self.burst_path.text(),
                "dataset_name": self.burst_dataset.text(),
                "buckets_per_capture": self.burst_buckets.value(),
                "capture_count": self.burst_count.value(),
                "rearm_after_write": self.burst_rearm.isChecked(),
                "strict_complete": self.burst_strict.isChecked(),
                "threshold": {
                    "zlp": self.burst_zlp_threshold.value(),
                    "core_loss": self.burst_core_threshold.value(),
                },
            },
        }

    def apply_burst(self, action: str) -> None:
        self.send_control("apply_burst", self.burst_payload(action))

    def burst_action(self, action: str) -> None:
        self.send_control(
            "burst_action",
            {"command": "set_runtime", "burst_writer": {"action": action}},
        )

    # ---- Take dark ---------------------------------------------------------
    # capturing: one raw bucket per receiver into <archive>/raw  ->  building: the
    # RX host averages the complete frames into <archive>/dark_<stamp>.h5  ->  the
    # user confirms  ->  stage processor.dark_frame_path and restart the RX child.
    BURST_KEYS = (
        "processing_stage",
        "filepath_template",
        "dataset_name",
        "buckets_per_capture",
        "capture_count",
        "rearm_after_write",
        "strict_complete",
        "threshold",
    )

    def take_dark(self) -> None:
        state = getattr(self, "last_state", None)
        if self.dark_job is not None or not state:
            return
        burst = state["burst_writer"]
        if not self.acquisition_running or not burst.get("capability_enabled", True):
            QtWidgets.QMessageBox.warning(
                self, "Take dark", "Acquisition must be running with the burst writer allocated."
            )
            return
        if burst.get("armed") or burst.get("busy"):
            QtWidgets.QMessageBox.warning(
                self, "Take dark", "A burst is armed or being written; wait or disarm it first."
            )
            return
        if self._burst_is_float():
            if not self.board_options:
                QtWidgets.QMessageBox.warning(
                    self, "Take dark",
                    "The receiver's burst output is float (e.g. dark_subtracted), so a raw dark burst is refused. "
                    "Restart the receiver with the burst Processing stage set to raw, then try again.",
                )
                return
            answer = QtWidgets.QMessageBox.question(
                self, "Take dark",
                "The receiver's burst output is FLOAT, so the raw dark bursts would be refused.\n\n"
                "Restart the receiver now with the burst stage set to raw (about 1 minute without data) and then take "
                "the dark?",
            )
            if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                self.dark_after_raw_restart = True
                self._board_job("Restart receiver (raw bursts)", self._sync_receiver_tiles)
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Take dark",
            "Is the camera dark (no beam)?\n\nA dark is only valid while the FPGA boards are "
            "not restarted, resynced or re-aligned between the dark and the data.",
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        container_dir = self.dark_options["container_dir"].rstrip("/")
        burst_stage = "raw"
        tiles_now = (state.get("effective_config", {}).get("stem_rx") or {}).get("expected_tile_ids")
        self.dark_job = {
            "stage": "capturing",
            "context": {"tile_ids": tiles_now if isinstance(tiles_now, list) else None, "master_only": bool(self.master_only),
                        "subtract_dark_frame": bool((state.get("processor_state") or {}).get("subtract_dark_frame")),
                        "apply_blr_correction": bool((state.get("processor_state") or {}).get("apply_blr_correction")),
                        "zlp_gain": zlp_gain.dark_context(state)},
            "burst_stage": burst_stage,
            "stamp": stamp,
            "started": time.monotonic(),
            "baseline": int(burst["stats"]["captures_written"]),
            "receivers": int(state.get("effective_config", {}).get("num_receivers", 2)),
            "saved_burst": {key: burst[key] for key in self.BURST_KEYS if key in burst},
        }
        self.board_restarts_at_dark = self._board_restart_counts()
        self.aligned_since_dark = False
        self._update_dark_warning()
        self.dark_button.setEnabled(False)
        self._dark_status(f"Capturing {burst_stage} bursts ({stamp})")
        self.send_control(
            "dark_arm",
            {
                "command": "set_runtime",
                "burst_writer": {
                    "action": "arm",
                    "processing_stage": burst_stage,
                    "filepath_template": (
                        f"{container_dir}/raw/dark_{stamp}_rx{{receiver}}_{{capture}}_{{stage}}.h5"
                    ),
                    "buckets_per_capture": 1,
                    "capture_count": 1,
                    "rearm_after_write": False,
                    "strict_complete": False,
                },
            },
        )

    def load_archived_dark(self) -> None:
        if self.dark_job is not None:
            return
        o = self.dark_options
        archive = o["archive_dir"].rstrip("/")
        try:
            run = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", o["host"],
                 f"cd {archive} && ls -1t dark_*.h5"],
                capture_output=True, text=True, timeout=30,
            )
            names = run.stdout.split()
        except Exception as error:  # pragma: no cover - environment dependent
            self._dark_status(f"Failed to list the archive: {error}", error=True)
            return
        if not names:
            self._dark_status(f"No darks in {o['host']}:{archive}", error=True)
            return
        name, ok = QtWidgets.QInputDialog.getItem(
            self, "Load archived dark", "Dark (newest first):", names, 0, False
        )
        if not ok:
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Load archived dark",
            f"Restart RX with {name}? (about 1 min without data)\n\nOnly valid if the FPGA "
            "boards were not restarted, resynced or re-aligned since it was taken.",
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        path = f"{o['container_dir'].rstrip('/')}/{name}"
        meta = self._archived_dark_meta(o, archive, name)
        mismatch = receiver_ops.dark_mismatches(meta, getattr(self, "last_state", None) or {})
        if meta is None or mismatch:
            more = QtWidgets.QMessageBox.question(
                self, "Load archived dark",
                ("This dark has no recorded metadata (taken before it was recorded): its tiles, sensor map and ZLP gain are unknown."
                 if meta is None else "WARNING:\n- " + "\n- ".join(mismatch))
                + "\n\nLoad it anyway?")
            if more != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.dark_meta = meta
        self.dark_job = {"stage": "loading", "stamp": name, "container_path": path}
        self.board_restarts_at_dark = self._board_restart_counts()
        self.aligned_since_dark = False
        self._update_dark_warning()
        self.dark_button.setEnabled(False)
        self._dark_status(f"Loading {path}")
        self._send_dark_load(path, self.dark_job)

    @staticmethod
    def _archived_dark_meta(o: dict, archive: str, name: str) -> dict | None:
        """dark_meta of an archived dark from the archive's index.jsonl (None if it has none / cannot be read)."""
        stamp = name[len("dark_"):-len(".h5")] if name.startswith("dark_") and name.endswith(".h5") else name
        try:
            run = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", o["host"],
                 f"grep -h {shlex.quote(chr(34) + 'stamp' + chr(34) + ': ' + chr(34) + stamp + chr(34))} {archive}/index.jsonl | tail -1"],
                capture_output=True, text=True, timeout=30,
            )
            line = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else ""
            return json.loads(line).get("dark_meta") if line else None
        except Exception:  # pragma: no cover - environment dependent
            return None

    def _send_dark_load(self, path: str, job: dict) -> None:
        """Load a dark into the receiver: at runtime (no restart) when the receiver allows it, else stage it for a restart."""
        processor = {"subtract_dark_frame": True, "dark_frame_path": path, "dark_frame_dataset": "/processed"}
        job["runtime"] = self.runtime_flags_available()
        if job["runtime"]:
            self._last_dark_request = {"command": "set_runtime", "processor": processor}
            self.send_control("dark_stage", self._last_dark_request)
        else:
            self.send_control("dark_stage", {"command": "stage_restart", "updates": {"processor": processor}})

    def _dark_status(self, text: str, error: bool = False) -> None:
        self.dark_status.setText(text)
        self.dark_status.setStyleSheet("color:#a13c2f;" if error else "")

    def _dark_finish(self, text: str, error: bool = False) -> None:
        job, self.dark_job = self.dark_job, None
        if job is not None and job["stage"] == "capturing":
            self._dark_restore_burst(job, abort=True)
        self.dark_button.setEnabled(True)
        self._dark_status(text, error)

    def _dark_restore_burst(self, job: dict, abort: bool = False) -> None:
        # Settings are accepted only while the burst writer is idle: abort first.
        if abort:
            self.send_control(
                "dark_abort", {"command": "set_runtime", "burst_writer": {"action": "abort"}}
            )
        self.send_control(
            "dark_restore",
            {"command": "set_runtime", "burst_writer": dict(job["saved_burst"])},
        )

    def _dark_on_state(self, tag: str, state: dict) -> None:
        if "burst_writer" not in state:
            return
        self.last_state = state
        processor = state.get("effective_config", {}).get("processor", {})
        if processor:
            path = processor.get("dark_frame_path") or "none"
            on = processor.get("subtract_dark_frame", False)
            self.dark_active.setText(f"{path} ({'subtracting' if on else 'NOT subtracting'})")
        job = self.dark_job
        if tag == "dark_stage" and job is not None and job["stage"] == "loading" and job.get("runtime"):
            self._dark_finish(f"Loaded {job['container_path']} (no restart); dark subtraction is ON")
            return
        if tag == "dark_stage" and job is not None and job["stage"] == "loading":
            self.send_control("restart", {"command": "restart"})
            self._dark_finish(
                f"Loaded {job['container_path']}; RX restarting (about 1 min)"
            )
            return
        if job is None or job["stage"] != "capturing":
            return
        burst = state["burst_writer"]
        written = int(burst["stats"]["captures_written"]) - job["baseline"]
        if written >= job["receivers"] and not burst.get("armed") and not burst.get("busy"):
            job["stage"] = "building"
            self._dark_restore_burst(job)
            self._dark_status(f"Building dark {job['stamp']} on {self.dark_options['host']}")
            threading.Thread(target=self._run_dark_helper, args=(job,), daemon=True).start()
        elif time.monotonic() - job["started"] > 90:
            self._dark_finish(
                f"Failed: only {written}/{job['receivers']} bursts written in 90 s", error=True
            )

    def _run_dark_helper(self, job: dict) -> None:
        o = self.dark_options
        archive = o["archive_dir"].rstrip("/")
        pattern = f"{archive}/raw/dark_{job['stamp']}_rx*_{job.get('burst_stage', 'raw')}.h5"
        cmd = (
            f"cd {o['repo']} && python3 -m scripts.dark.take_dark_from_bursts"
            f" --bursts {shlex.quote(pattern)}"
            f" --archive-dir {archive} --container-dir {shlex.quote(o['container_dir'])}"
            f" --stamp {job['stamp']} --note {shlex.quote(self.dark_note.text())}"
            f" --context {shlex.quote(json.dumps(job.get('context') or {}))}"
            + ("" if self.dark_keep_raw.isChecked() else " --delete-bursts")
        )
        try:
            run = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", o["host"], cmd],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if "unrecognized arguments: --context" in run.stderr:
                # the dark builder checked out on the receiver host is older than this GUI: build the dark without the metadata
                context_arg = f" --context {shlex.quote(json.dumps(job.get('context') or {}))}"
                run = subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", o["host"], cmd.replace(context_arg, "")],
                    capture_output=True, text=True, timeout=300,
                )
            lines = run.stdout.strip().splitlines()
            result = json.loads(lines[-1]) if lines else {
                "ok": False, "error": run.stderr.strip()[-400:] or "no output"
            }
        except Exception as error:  # pragma: no cover - environment dependent
            result = {"ok": False, "error": str(error)}
        self.dark_result.emit(result)

    @QtCore.Slot(object)
    def on_dark_result(self, result: dict) -> None:
        job = self.dark_job
        if job is None:
            return
        if not result.get("ok"):
            self._dark_finish(f"Failed: {result.get('error')}", error=True)
            return
        summary = (
            f"{result['container_path']}\n"
            f"{result['frames_used']}/{result['frames_in_burst']} complete frames from "
            f"{result['source_burst']}, coverage {result['coverage']:.3f}\n"
            f"noise median {result['noise_median']:.2f}, p99 {result['noise_p99']:.1f}; "
            f"blinkers {result['blinker_pixels']}"
        )
        if "residual_median" in result:
            summary += (
                f"\ncheck vs {result['check_burst']}: residual {result['residual_median']:+.2f}"
                f" +- {result['residual_noise']:.2f}"
            )
        job["container_path"] = result["container_path"]
        job["dark_meta"] = result.get("dark_meta")
        mismatch = receiver_ops.dark_mismatches(job["dark_meta"], getattr(self, "last_state", None) or {})
        runtime = self.runtime_flags_available()
        answer = QtWidgets.QMessageBox.question(
            self,
            "Load new dark?",
            f"Dark {job['stamp']} archived:\n\n{summary}\n\n"
            + ("WARNING:\n- " + "\n- ".join(mismatch) + "\n\n" if mismatch else "")
            + ("Load it into the running receiver now? (no restart)" if runtime
               else "Restart RX now with this dark? (about 1 min without data)"),
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            self._dark_finish(f"Archived, not loaded:\n{summary}")
            return
        job["stage"] = "loading"
        self._dark_status(f"Loading:\n{summary}")
        self.dark_meta = job["dark_meta"]
        self._send_dark_load(result["container_path"], job)

    CAMERA_LABELS = {"camera.power_up": "CAMERA POWER UP", "detector.resync": "ADC RESYNC",
                     "camera.power_down": "CAMERA POWER DOWN", "camera.set_gain": "ZLP GAIN"}

    CAMERA_CONFIRM = {
        "camera.power_up": "Power up the camera head with the DoEELS operating point (start.sh, TEC protection off, "
        "biases, ADC configuration, ADC phase, ZLP gain; about 1 min)?\n\nThe ADCs are left unsynced: run ADC resync next.",
        "detector.resync": "Resync the ADCs (alignment pattern for 30 s, data invalid meanwhile)?\n\nAfterwards: "
        "FPGA boards tab -> Restart both + resync link, Align frames, then Take dark.",
        "camera.power_down": "Retract and power down the camera head (stop.sh)?",
    }

    def camera_operation(self, command: str) -> None:
        answer = QtWidgets.QMessageBox.question(self, "Camera control", self.CAMERA_CONFIRM[command])
        if answer == QtWidgets.QMessageBox.StandardButton.Yes:
            self.send_control("instrument_operation", {"command": command})

    # ---- FPGA boards: every job runs in a worker thread; results come back via board_result.

    def _board_ssh(self, host: str, command: str, stdin: str | None = None, timeout: float = 60):
        # Windows OpenSSH has no connection multiplexing (ControlMaster): only add those options elsewhere.
        mux = [] if sys.platform == "win32" else [
            "-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/cm-stemgui-%C", "-o", "ControlPersist=120",
        ]
        return subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", *mux, host, command],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def _burst_is_float(self) -> bool:
        """True when the receiver was started with a float burst stage: raw bursts (Align frames, Take dark) are then
        refused until the receiver is restarted with the stage set to raw."""
        if self.runtime_flags_available():
            return False  # processor.always_float + burst_writer.any_stage: the stage (and file type) switches at runtime
        burst = (getattr(self, "last_state", None) or {}).get("burst_writer") or {}
        return bool(burst.get("output_float32"))

    def _boards(self) -> tuple[str, ...]:
        """The boards in use: both, or only the master when the slave HTG is unavailable."""
        return ("master",) if self.master_only else BOARDS

    def _board_ops(self, board: str, *ops: str) -> list:
        """Run board_ctl.py ops on one board; raises RuntimeError with the board's error."""
        if board not in self._boards():
            raise RuntimeError(f"{board}: not in use (master-only mode); untick it on the FPGA boards tab first")
        host, ip = self.board_options[board]
        with open(BOARD_CTL_SCRIPT, encoding="utf-8") as f:
            script = f.read()
        run = self._board_ssh(host, f"python3 - {ip} " + " ".join(ops), stdin=script)
        lines = run.stdout.strip().splitlines()
        result = json.loads(lines[-1]) if lines else {
            "ok": False, "error": run.stderr.strip()[-300:] or f"no output from {host}"
        }
        if not result.get("ok"):
            raise RuntimeError(f"{board}: {result.get('error')}")
        return result["results"]

    def _daq_server(self, command: str, wait: int) -> None:
        host = self.board_options["daq_server"]
        if host is None:
            raise RuntimeError(
                "no legacy DAQ server at this site and the instrument service offers no ADC resync "
                "(is the supervisor running the DoEELS service?)"
            )
        shell = f"echo {shlex.quote(command)} | nc -q {wait} localhost 42003"
        if host in ("", "localhost"):
            run = subprocess.run(
                ["bash", "-c", shell], capture_output=True, text=True, timeout=wait + 60
            )
        else:
            run = self._board_ssh(host, shell, timeout=wait + 60)
        if run.returncode != 0:
            raise RuntimeError(f"DAQ server '{command}' failed: {run.stderr.strip()[-200:]}")

    def _board_job(self, title: str, steps) -> None:
        """steps(log) runs in a thread; log(text) appends to the board log.

        title "" = the silent status refresh: it never disables the buttons. A user job requested while a refresh
        runs is queued and starts when the refresh ends; one requested while another user job runs is refused
        with a log line (never silently dropped).
        """
        if not self.board_options:
            return
        if self.board_busy:
            if not title:
                return
            if self.board_busy_title or self.board_pending is not None:
                self.board_log.appendPlainText(
                    f"{time.strftime('%H:%M:%S')}  not started: {title} (busy with {self.board_busy_title or 'a queued job'})"
                )
                return
            self.board_pending = (title, steps)
            self.board_log.appendPlainText(f"{time.strftime('%H:%M:%S')}  queued: {title} (after the status refresh)")
            return
        self.board_busy = True
        self.board_busy_title = title
        if title:
            for button in self.board_buttons:
                button.setEnabled(False)
            self.board_job_badge.set_state(f"{title.upper()} RUNNING", None)
            self.board_job_detail.setText(f"started {time.strftime('%H:%M:%S')}")

        def worker() -> None:
            def log(text: str) -> None:
                self.board_result.emit({"kind": "log", "text": text})

            ok = True
            if title:
                log(f"== {title}")
            try:
                steps(log)
            except Exception as error:  # pragma: no cover - environment dependent
                ok = False
                log(f"FAILED: {error}")
            status = {}
            for board in self._boards():
                try:
                    status[board] = self._board_ops(board, "status")[0]
                except Exception as error:  # pragma: no cover - environment dependent
                    status[board] = None
                    if title:
                        log(f"status {error}")
            self.board_result.emit(
                {"kind": "done", "title": title, "ok": ok, "status": status, "t": time.time()}
            )

        threading.Thread(target=worker, daemon=True).start()

    @QtCore.Slot(object)
    def on_board_result(self, result: dict) -> None:
        if result["kind"] == "log":
            self.board_log.appendPlainText(f"{time.strftime('%H:%M:%S')}  {result['text']}")
            if self.board_busy_title:
                self.board_job_detail.setText(result["text"])
            return
        self.board_busy = False
        self.board_busy_title = ""
        for button in self.board_buttons:
            button.setEnabled(True)
        self._show_board_status(result["status"], result["t"])
        if result["title"]:
            self.board_log.appendPlainText(
                f"{time.strftime('%H:%M:%S')}  {'done' if result['ok'] else 'stopped'}: {result['title']}"
            )
            self.board_job_badge.set_state(
                f"{result['title'].upper()} {'DONE' if result['ok'] else 'FAILED'} {time.strftime('%H:%M')}",
                result["ok"],
            )
            if result["ok"]:
                self.board_job_detail.setText("")
        if result["title"] == "Full bring-up" and self.dark_after_bringup:
            self.dark_after_bringup = False
            if result["ok"]:
                self.board_log.appendPlainText(f"{time.strftime('%H:%M:%S')}  taking the dark as requested")
                QtCore.QTimer.singleShot(5000, self.take_dark)
        if result["title"] == "Restart receiver (raw bursts)" and self.dark_after_raw_restart:
            self.dark_after_raw_restart = False
            if result["ok"]:
                QtCore.QTimer.singleShot(5000, self.take_dark)
        if self.board_pending is not None:
            title, steps = self.board_pending
            self.board_pending = None
            self._board_job(title, steps)

    def board_auto_refresh(self) -> None:
        if self.board_auto.isChecked() and not self.board_busy:
            self.refresh_boards()

    def on_master_only_toggled(self, checked: bool) -> None:
        if self.board_busy and self.board_busy_title:
            self.board_master_only.blockSignals(True)
            self.board_master_only.setChecked(self.master_only)
            self.board_master_only.blockSignals(False)
            self.board_log.appendPlainText(
                f"{time.strftime('%H:%M:%S')}  not changed: wait until '{self.board_busy_title}' has finished"
            )
            return
        self.master_only = bool(checked)
        try:
            QtCore.QSettings("lbl-doeels", "stem_daq_gui").setValue("master_only", self.master_only)
        except Exception:
            pass
        self.board_master_note.setVisible(self.master_only)
        self.board_log.appendPlainText(
            f"{time.strftime('%H:%M:%S')}  boards in use: {', '.join(self._boards())}"
            + ("  (slave skipped everywhere; its outlet stays off; retake the dark and run Sync receiver tiles)" if checked else "")
        )
        self.board_status = {b: s for b, s in self.board_status.items() if b in self._boards()}
        self.refresh_boards()

    def refresh_boards(self) -> None:
        self._board_job("", lambda log: None)

    def _board_restart_counts(self) -> dict[str, int] | None:
        status = self.board_status
        if not all(status.get(board) for board in self._boards()):
            return None
        return {board: status[board]["0x0426"] >> 16 for board in self._boards()}

    def _update_dark_warning(self) -> None:
        now = self._board_restart_counts()
        restarted = (
            self.board_restarts_at_dark is not None
            and now is not None
            and now != self.board_restarts_at_dark
        )
        if restarted and set(now) != set(self.board_restarts_at_dark):
            text = (
                f"The boards in use changed since this dark was taken ({', '.join(self.board_restarts_at_dark)} -> "
                f"{', '.join(now)}): take a new dark (the masked half is not zero in the old one)."
            )
        elif restarted:
            text = (
                "FPGA boards restarted since this dark was taken (restart counter "
                f"{self.board_restarts_at_dark} -> {now}): take a new dark."
            )
        elif self.aligned_since_dark:
            text = "Frame alignment changed since this dark was taken: take a new dark."
        else:
            text = ""
        mismatch = receiver_ops.dark_mismatches(getattr(self, "dark_meta", None), getattr(self, "last_state", None) or {})
        if mismatch:
            text = (text + "\n" if text else "") + "Dark vs current settings: " + "; ".join(mismatch) + " -> take a new dark."
        self.dark_warning.setText(text)
        self.dark_warning.setVisible(bool(text))

    def _show_board_status(self, status: dict, t: float) -> None:
        self.board_status = status
        if self.board_restarts_at_dark is None and self.dark_job is None:
            # Dark loaded before this GUI started: assume it matches the boards as found.
            self.board_restarts_at_dark = self._board_restart_counts()
        for column, board in enumerate(BOARDS):
            regs = status.get(board)
            host, ip = self.board_options[board]
            values = {key: "-" for key, _ in self.BOARD_ROWS}
            bad: set[str] = set()
            if board not in self._boards():
                values["cable"] = "NOT IN USE (master only)"
            elif regs is None:
                values["cable"] = f"NO REPLY ({ip} via {host})"
                bad.add("cable")
                self.board_last_frame.pop(board, None)
            else:
                r = {int(k, 16): v for k, v in regs.items()}
                role = "slave" if r[0x0425] >> 8 & 1 else "master"
                values["cable"] = f"{ip} via {host}"
                if role != board:
                    values["cable"] += f"  (REPORTS {role.upper()})"
                    bad.add("cable")
                frame = r[0x042C]
                values["frame"] = str(frame)
                last = self.board_last_frame.get(board)
                fps = None
                if last and t > last[0]:
                    fps = ((frame - last[1]) % 2**32) / (t - last[0])
                    values["fps"] = f"{fps:,.0f} /s"
                self.board_last_frame[board] = (t, frame)
                mask = r[0x0420]
                # 0x0424 bit 0 is a snapshot (the read engine waits for FIFOs many times per
                # frame), so only the frame counter tells whether readout is stuck.
                if fps is None:
                    values["readout"] = "(rate after next refresh)"
                elif fps >= 100:
                    values["readout"] = "running"
                else:
                    blocking = r[0x0422] & ~mask & ALL_TILES
                    values["readout"] = f"STALLED (waiting for tiles {tile_list(blocking)})"
                    bad.update(("fps", "readout"))
                values["mask"] = f"{tile_list(mask)}  ({mask:#010x})"
                unlocked = ~r[0x0421] & ~mask & ALL_TILES
                values["unlocked"] = tile_list(unlocked)
                if unlocked:
                    bad.add("unlocked")
                align = r[0x0426]
                values["restarts"] = (
                    f"{align >> 16} restarts, align {'ok' if align >> 9 & 1 else 'NOT ok'}"
                    + (", busy" if align >> 8 & 1 else "")
                )
                if not align >> 9 & 1:
                    bad.add("restarts")
                values["coarse"] = str(r[0x0429] & 0x1FFF)
                link = r[0x042A]
                if board == "master":
                    values["link"] = "driving" if link >> 6 & 1 else "NOT driving (link off)"
                    if not link >> 6 & 1:
                        bad.add("link")
                else:
                    in_sync = link >> 3 & 1
                    values["link"] = (
                        ("in sync" if in_sync else "NOT in sync")
                        + ("" if link >> 1 & 1 else ", no signal")
                        + (", mismatch seen" if link >> 4 & 1 else "")
                    )
                    if not in_sync or link >> 4 & 1:
                        bad.add("link")
                count, errors = r[0x042D], r[0x042E] & 0xFFFF
                values["linkcnt"] = f"{count & 0xFFFF} / {count >> 16} / {errors}"
                if count >> 16 or errors:
                    bad.add("linkcnt")
                flags = [r[a] for a in (0x0120, 0x0130, 0x0140, 0x0150)]
                aligned = sum(f >> 1 & 1 for f in flags)
                values["cmac"] = f"{aligned}/4  (watchdog resets {', '.join(str(f >> 16 & 0xFF) for f in flags)})"
                if aligned < 4:
                    bad.add("cmac")
                values["destoffset"] = "on" if r[0x042F] & 1 else "off"
            for row, (key, _) in enumerate(self.BOARD_ROWS):
                item = QtWidgets.QTableWidgetItem(values[key])
                if key in bad:
                    item.setForeground(QtGui.QColor("#a13c2f"))
                self.board_table.setItem(row, column, item)
        self._update_dark_warning()

    def _board_confirm(self, title: str, text: str) -> bool:
        warn = ""
        if self.dark_active.text().endswith("(subtracting)"):
            warn = "\n\nThis invalidates the active dark: take a new dark afterwards."
        answer = QtWidgets.QMessageBox.question(self, title, text + warn)
        return answer == QtWidgets.QMessageBox.StandardButton.Yes

    def _restart_and_link(self, log) -> None:
        for board in self._boards():
            count = self._board_ops(board, "restart")[0]
            log(f"{board}: FIFO restart requested (restarts before: {count})")
        deadline = time.monotonic() + 15
        while any(self._board_ops(b, "read:0x0426")[0] >> 8 & 1 for b in self._boards()):
            if time.monotonic() > deadline:
                raise RuntimeError("restart still busy after 15 s")
            time.sleep(0.5)
        self._board_ops("master", "link:on")
        log("master: frame link on")
        self._link_resync(log)

    def _link_resync(self, log) -> None:
        if "slave" in self._boards():
            self._board_ops("slave", "link:sync")
            log("slave: loaded master frame number")
        time.sleep(1.0)
        for board in self._boards():
            self._board_ops(board, "link:clear")
        log("link counters cleared")

    def board_restart_and_link(self) -> None:
        if self._board_confirm(
            "Restart boards",
            "Restart the deskew FIFOs of both boards and resync the frame link?\n"
            "Data pauses briefly; frame-0 phase and per-tile alignment change.",
        ):
            self._board_job("Restart both + resync link", self._restart_and_link)

    def board_link_resync(self) -> None:
        self._board_job("Resync frame link", self._link_resync)

    def board_link_clear(self) -> None:
        def steps(log) -> None:
            for board in self._boards():
                self._board_ops(board, "link:clear")
            log("link counters cleared")

        self._board_job("Clear link counters", steps)

    def _board_mask_value(self) -> int | None:
        # Pasted text can carry invisible characters (zero-width spaces, non-breaking spaces): keep only the number.
        text = "".join(ch for ch in self.board_mask.text() if ch.isalnum())
        try:
            return int(text, 0) & ALL_TILES
        except ValueError:
            return None

    def _require_mask(self, action: str) -> int | None:
        mask = self._board_mask_value()
        if mask is None:
            QtWidgets.QMessageBox.warning(
                self, action, f"The tile mask '{self.board_mask.text()}' is not a number; enter e.g. 0x03f00000."
            )
        return mask

    def _board_mask_hint(self) -> None:
        mask = self._board_mask_value()
        self.board_mask_tiles.setText("invalid" if mask is None else tile_list(mask))

    def board_apply_mask(self) -> None:
        mask = self._require_mask("Tile mask")
        if mask is None:
            return
        answer = QtWidgets.QMessageBox.question(
            self, "Tile mask", f"Disable tiles {tile_list(mask)} ({mask:#010x}) on {' and '.join(self._boards())}?"
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        def steps(log) -> None:
            for board in self._boards():
                value = self._board_ops(board, f"mask:{mask:#x}")[0]
                log(f"{board}: mask {value:#010x}")

        self._board_job(f"Apply tile mask {mask:#010x}", steps)

    def _sync_receiver_tiles(self, log) -> None:
        """Receiver expected_tile_ids := tiles not masked on the boards (runs in a job thread)."""
        tile_ids.sync_receiver_tiles(
            lambda board: self._board_ops(board, "read:0x0420")[0], self._control_call, log,
            boards=self._boards(),
        )

    def board_sync_receiver(self) -> None:
        if not self._board_confirm(
            "Sync receiver tiles",
            "Read both boards' tile masks, set the receiver's expected tiles to the tiles that are not "
            "masked and RESTART the receiver (acquisition is interrupted for about a minute). "
            "Retake the dark afterwards.",
        ):
            return
        self._board_job("Sync receiver tiles", self._sync_receiver_tiles)

    def _ping_paths(self, log) -> None:
        # board data addresses .16-.19 = master, .20-.23 = slave (master-only: 8 paths per receiver host, not 16)
        indices = range(16, 20) if self.master_only else range(16, 24)
        targets = " ".join(str(i) for i in indices)
        expected = 2 * len(indices)
        failed = []
        for host in self.board_options["receivers"]:
            run = self._board_ssh(
                host,
                "for d in enP5p3s0f0np0 enP5p3s0f1np1; do "
                "s=$(ip -4 -o addr show $d | grep -o '192.168.3.[0-9]*' | head -1); "
                f"for i in {targets}; do (ping -c3 -i0.2 -W1 -I $s 192.168.3.$i >/dev/null 2>&1 "
                "&& echo $s .$i ok || echo $s .$i FAIL) & done; done; wait",
            )
            lines = run.stdout.split("\n")
            failed += [f"{host} {line}" for line in lines if line.endswith("FAIL")]
            answered = sum(line.endswith(" ok") for line in lines)
            log(f"{host}: {answered}/{expected} paths answer")
            if answered < expected and not any(line.endswith("FAIL") for line in lines):
                # no FAIL line but not all ok = the ssh/ping call itself produced nothing: never count that as a pass
                failed.append(f"{host}: only {answered}/{expected} reported (ssh: {run.stderr.strip()[-120:] or 'no output'})")
        if failed:
            raise RuntimeError(
                "paths not answering (boards still booting? retry in a minute): "
                + "; ".join(failed)
            )

    def _power_cycle_boards(self, log, power: dict) -> None:
        """NetBooter off/on of the boards in use, then wait until they answer slow control (= loaded from flash).

        Master only: just the master's outlet is cycled and the slave's outlet is switched OFF and kept off."""
        if self.master_only:
            outlets = power.get("board_outlets", {})
            if not outlets.get("master") or not outlets.get("slave"):
                raise RuntimeError(
                    "master-only power cycle needs power.netbooter.board_outlets {master: N, slave: M} in the site file "
                    "(which NetBooter outlet feeds which board is not recorded); untick the power cycle, or add the mapping"
                )
            netbooter.switch_off(power["host"], [outlets["slave"]], log=log)
            netbooter.power_cycle(power["host"], [outlets["master"]], power["off_seconds"], log=log)
        else:
            netbooter.power_cycle(power["host"], power["outlets"], power["off_seconds"], log=log)
        started = time.monotonic()
        # The FPGAs need a moment before they can answer at all; then require two consecutive good answers per board.
        time.sleep(15.0)
        good = dict.fromkeys(self._boards(), 0)
        last_error = ""
        while min(good.values()) < 2:
            if time.monotonic() - started > power["boot_wait_s"]:
                raise RuntimeError(
                    f"boards did not answer slow control {power['boot_wait_s']:g} s after power on "
                    f"(not answering: {', '.join(b for b in self._boards() if good[b] < 2)}; last error: {last_error[-160:]})"
                )
            for board in self._boards():
                try:
                    self._board_ops(board, "status")
                    good[board] += 1
                except Exception as error:  # boards are still booting
                    good[board] = 0
                    last_error = str(error)
            time.sleep(5.0)
        log(f"{' and '.join(self._boards())} answer slow control {time.monotonic() - started:.0f} s after power on (FPGAs loaded from flash)")
        time.sleep(20.0)  # Arista ports come up and relearn the board MACs before the path ping
        # All 32 receiver/board paths must answer on two consecutive checks (progress counts are logged so the timeline is visible).
        deadline = time.monotonic() + power.get("paths_wait_s", 300.0)
        consecutive = 0
        while consecutive < 2:
            try:
                self._ping_paths(log)
                consecutive += 1
            except RuntimeError as error:
                consecutive = 0
                if time.monotonic() > deadline:
                    raise
                log(f"paths not all up yet ({time.monotonic() - started:.0f} s after power on), retrying")
            time.sleep(10.0)
        log(f"all {16 * len(self._boards())} board data paths answer, {time.monotonic() - started:.0f} s after power on")

    def board_full_bringup(self) -> None:
        mask = self._require_mask("Full bring-up")
        if mask is None:
            return
        power = self.board_options.get("power")
        power_cycle = bool(power) and self.board_bringup_power.isChecked()
        if not self._board_confirm(
            "Full bring-up",
            ("MASTER ONLY: the slave HTG is skipped (no slow control, no ping, no frame-link sync); the bottom half "
             "of the sensor will be empty.\n\n" if self.master_only else "")
            + "Run the post-power-cycle bring-up?\n\nPing all paths, mask all tiles, ADC resync "
            "(instrument service if available, else resync_once on the DAQ server), mask "
            f"{mask:#010x}, restart {'the master' if self.master_only else 'both boards'}, resync the frame link"
            + (" (auto mask: tiles that do not lock get disabled per board)" if self.board_bringup_auto.isChecked() else "")
            + (", sync the receiver's expected tiles (restarts the receiver)" if self.board_bringup_sync.isChecked() else "")
            + (", align frames" if self.board_bringup_align.isChecked() else "")
            + (", then take a dark (asks whether the camera is dark)." if self.board_bringup_dark.isChecked() else ".")
            + (
                f"\n\nFIRST: POWER CYCLE {'THE MASTER (slave outlet is switched off and kept off)' if self.master_only else 'BOTH BOARDS'} (outlets off {power['off_seconds']:g} s, then wait for the FPGAs to load "
                "from flash, up to "
                f"{power['boot_wait_s']:g} s). The data stream stops and JTAG-loaded firmware is lost."
                if power_cycle
                else ""
            ),
        ):
            return

        def steps(log) -> None:
            boards = self._boards()
            masks = {b: mask for b in boards}
            if self.master_only:
                log("MASTER ONLY: the slave is not touched; the bottom half of the frame stays empty")
            if power_cycle:
                self._power_cycle_boards(log, power)
            self._ping_paths(log)
            for board in boards:
                self._board_ops(board, f"mask:{ALL_TILES:#x}")
            log("all tiles masked")
            if not service_resync:
                self._daq_server("thermallimit 0", 3)
                log("DAQ server: thermallimit 0")
            for attempt in range(1, 4):
                if service_resync:
                    log(f"instrument service: ADC resync (try {attempt}, ~35 s)")
                    self._instrument_resync(log)
                else:
                    log(f"DAQ server: resync_once 30 (try {attempt}, ~45 s)")
                    self._daq_server("resync_once 30", 45)
                rx_valid = {b: self._board_ops(b, "read:0x0421")[0] for b in boards}
                unlocked = {b: ~rx_valid[b] & ~mask & ALL_TILES for b in boards}
                if not any(unlocked.values()):
                    log(f"all enabled tiles locked on {' and '.join(boards)}")
                    break
                log("not locked: " + ", ".join(f"{b} {tile_list(v)}" for b, v in unlocked.items() if v))
            else:
                if not auto_mask:
                    raise RuntimeError("enabled tiles still not locked after 3 resyncs (mask left at all tiles)")
                masks.update(tile_ids.discover_masks(mask, rx_valid))
                for board in boards:
                    extra = masks[board] & ~mask & ALL_TILES
                    log(f"{board}: auto-masked tiles {tile_list(extra)} (no JESD lock after 3 resyncs)")
            for board in boards:
                self._board_ops(board, f"mask:{masks[board]:#x}")
            log("mask applied: " + ", ".join(f"{b} {masks[b]:#010x}" for b in boards))
            if auto_mask and any(masks[b] & ~mask & ALL_TILES for b in boards) and not sync:
                log("note: the receiver still expects the old tile list; run 'Sync receiver tiles to FPGA masks'")
            self._restart_and_link(log)
            float_bursts = self._burst_is_float()
            if float_bursts and not sync:
                log("the receiver's burst output is float (needs a restart to give raw bursts): syncing the receiver now")
            if sync or float_bursts:
                self._sync_receiver_tiles(log)  # restarts with burst stage raw
            if not align:
                return
            ctx = context
            if ctx is None and (sync or float_bursts):
                time.sleep(3.0)  # the receiver was restarted: it is running now
                ctx = self._align_context()
            if ctx is None:
                log("alignment skipped: no acquisition running (start it, then press Align frames)")
                return
            time.sleep(3.0)
            if sync or float_bursts:  # the burst settings to restore are those of the restarted receiver
                ctx = self._align_context() or ctx
            log("aligning frames")
            self._align_steps(log, ctx)

        align = self.board_bringup_align.isChecked()
        sync = self.board_bringup_sync.isChecked()
        self.dark_after_bringup = self.board_bringup_dark.isChecked()
        auto_mask = self.board_bringup_auto.isChecked()
        context = self._align_context() if align else None
        instrument = (getattr(self, "last_state", None) or {}).get("instrument", {})
        service_resync = "detector.resync" in instrument.get("capabilities", {}).get("commands", [])
        self._board_job("Full bring-up", steps)

    # ---- Frame alignment: burst -> find_pattern_rows.py --json on the RX host -> plan_alignment -> apply.

    def _control_call(self, request: dict, timeout_ms: int = 5000, endpoint: str | None = None) -> dict:
        """One request on a private REQ socket (worker threads must not share the control worker's)."""
        socket = zmq.Context.instance().socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        try:
            socket.connect(endpoint or self.control_endpoint)
            socket.send_json(request)
            return socket.recv_json()
        finally:
            socket.close()

    def _align_measure(self, log, tag: str, saved_burst: dict, receivers: int) -> dict:
        o = self.dark_options
        archive, container = o["archive_dir"].rstrip("/"), o["container_dir"].rstrip("/")
        writer = self._control_call({"command": "get_state"})["burst_writer"]
        # A freshly restarted receiver may still be finishing/holding a burst: wait for it, then disarm a leftover.
        for attempt in range(25):
            if not (writer.get("armed") or writer.get("busy")):
                break
            if attempt == 15:
                log("burst writer still armed/busy after 30 s: disarming the leftover burst")
                self._control_call({"command": "set_runtime", "burst_writer": {"action": "abort"}})
            elif attempt == 0:
                log("burst writer is armed or busy: waiting for it to finish")
            time.sleep(2)
            writer = self._control_call({"command": "get_state"})["burst_writer"]
        if writer.get("armed") or writer.get("busy"):
            raise RuntimeError("a burst is still armed or being written after waiting and abort; disarm it by hand")
        baseline = int(writer["stats"]["captures_written"])
        armed = self._control_call(self._coordinate_arm({"command": "set_runtime", "burst_writer": {
            "action": "arm",
            "processing_stage": "raw",
            "filepath_template": f"{container}/raw/align_{tag}_rx{{receiver}}_{{capture}}_{{stage}}.h5",
            "buckets_per_capture": 1,
            "capture_count": 1,
            "rearm_after_write": False,
            "strict_complete": False,
        }}))
        if not armed.get("ok"):
            reason = str(armed.get("error", "no reason given"))
            if "requires restart" in reason:
                reason += (" -- the receiver was started with a float burst stage (e.g. dark_subtracted); restart it "
                           "with the burst Processing stage set to raw (Restart tab) before aligning or taking a dark")
            raise RuntimeError(f"the receiver refused the raw burst: {reason}")
        try:
            deadline = time.monotonic() + 90
            while True:
                time.sleep(1.0)
                writer = self._control_call({"command": "get_state"})["burst_writer"]
                written = int(writer["stats"]["captures_written"]) - baseline
                if written >= receivers and not writer.get("armed") and not writer.get("busy"):
                    break
                if time.monotonic() > deadline:
                    self._control_call({"command": "set_runtime", "burst_writer": {"action": "abort"}})
                    raise RuntimeError(f"only {written}/{receivers} bursts written in 90 s")
        finally:
            self._control_call({"command": "set_runtime", "burst_writer": dict(saved_burst)})
        files = f"{archive}/raw/align_{tag}_rx*_raw.h5"
        run = self._board_ssh(
            o["host"],
            # --boards master skips the empty slave half; the copy of the script on the RX host may predate that
            # option, then it is run without it (the slave rows are ignored here anyway)
            f"cd {o['repo']} && f=$(ls {files} | head -1) && e=/tmp/find_rows_err.$$ && "
            f"{{ python3 scripts/align/find_pattern_rows.py --json --boards {','.join(self._boards())} \"$f\" 2>$e || "
            f"{{ grep -q 'unrecognized arguments' $e && python3 scripts/align/find_pattern_rows.py --json \"$f\" || "
            f"{{ cat $e >&2; false; }}; }}; }}; rc=$?; rm -f {files} $e; exit $rc",
            timeout=300,
        )
        lines = run.stdout.strip().splitlines()
        result = json.loads(lines[-1]) if lines and lines[-1].startswith("{") else {
            "ok": False, "error": run.stderr.strip()[-300:] or "no output"
        }
        if not result.get("ok"):
            raise RuntimeError(f"measurement failed: {result.get('error')}")
        log(f"burst: {result['frames']} complete frames, coverage {result['coverage']:.3f}")
        return result["boards"]

    def _align_context(self) -> tuple[dict, int, str] | None:
        """Burst settings to restore, receiver count and a stamp; None if no acquisition is running."""
        state = getattr(self, "last_state", None)
        burst = (state or {}).get("burst_writer", {})
        if not self.acquisition_running or not burst or not burst.get("capability_enabled", True):
            return None
        saved_burst = {key: burst[key] for key in self.BURST_KEYS if key in burst}
        receivers = int(state.get("effective_config", {}).get("num_receivers", 2))
        return saved_burst, receivers, time.strftime("%Y%m%d_%H%M%S")

    def _align_steps(self, log, context: tuple[dict, int, str]) -> None:
        saved_burst, receivers, stamp = context
        for attempt in range(1, 5):
            deskew_now = {
                b: self._board_ops(b, *[f"read:{0x0400 + i:#06x}" for i in range(30)]) for b in self._boards()
            }
            masks = {b: self._board_ops(b, "read:0x0420")[0] for b in self._boards()}
            rows = self._align_measure(log, f"{stamp}_{attempt}", saved_burst, receivers)
            plans = {b: plan_alignment(rows[b], deskew_now[b], masks[b]) for b in self._boards()}
            for b, plan in plans.items():
                if plan["problems"]:
                    raise RuntimeError(f"{b}: " + "; ".join(plan["problems"]))
                offsets = plan["offsets"]
                worst = max(offsets, key=lambda link: abs(offsets[link]))
                log(f"round {attempt} {b}: offsets {min(offsets.values()):+d}..{max(offsets.values()):+d} "
                    f"(worst l{worst} {offsets[worst]:+d}) over {len(offsets)} links")
            if all(plan["aligned"] for plan in plans.values()):
                log("all enabled links at sample 0 +-1" + ("" if attempt > 1 else " (nothing changed)"))
                return
            if attempt == 4:
                raise RuntimeError("not aligned after 4 rounds")
            coarse_any = False
            for b, plan in plans.items():
                changed = [
                    f"write:{0x0400 + i:#06x}:{plan['deskew'][i]}"
                    for i in range(30) if plan["deskew"][i] != deskew_now[b][i]
                ]
                if changed:
                    self._board_ops(b, *changed)
                log(f"{b}: deskew " + " ".join(str(v) for v in plan["deskew"]))
                if plan["coarse"]:
                    self._board_ops(b, f"coarse:{plan['coarse']}")
                    coarse_any = True
                    log(f"{b}: coarse {plan['coarse']} samples")
            self.aligned_since_dark = True
            if coarse_any:
                self._link_resync(log)
            time.sleep(3.0)

    def _instrument_resync(self, log) -> None:
        """ADC resync through the supervisor's instrument service; waits for the operation to finish."""
        reply = self._control_call({"command": "detector.resync"})
        if not reply.get("ok"):
            raise RuntimeError(f"detector.resync refused: {reply.get('error')}")
        deadline = time.monotonic() + 180
        while True:
            time.sleep(1.0)
            operation = self._control_call({"command": "get_state"}).get("instrument", {}).get("operation", {})
            if operation.get("state") != "running":
                break
            if time.monotonic() > deadline:
                raise RuntimeError("ADC resync still running after 180 s")
        if operation.get("state") != "completed":
            # The service's own board check uses the current mask; the bring-up checks its mask below.
            log("instrument service: " + operation_text(operation).replace("\n", " | "))
            if "rx_valid" not in operation.get("error", ""):
                raise RuntimeError("ADC resync failed")
        else:
            log("instrument service: ADC resync completed")

    def board_align(self) -> None:
        context = self._align_context()
        if context is None:
            QtWidgets.QMessageBox.warning(
                self, "Align frames", "Acquisition must be running with the burst writer allocated."
            )
            return
        restart_first = self._burst_is_float()
        if not self._board_confirm(
            "Align frames",
            ("The receiver's burst output is FLOAT, but alignment needs raw bursts. The receiver will first be "
             "restarted with the burst stage set to raw (about 1 minute without data).\n\n" if restart_first else "")
            + "Measure the pattern row of every enabled link and align "
            + ("the master" if self.master_only else "both boards")
            + " to sample 0 (fine deskew per link, coarse per board"
            + ("" if self.master_only else ", slave frame-link resync")
            + "), repeating until aligned.\n\nData is interrupted briefly at every coarse step.",
        ):
            return

        def steps(log) -> None:
            ctx = context
            if restart_first:
                log("burst output is float: restarting the receiver with raw bursts")
                self._sync_receiver_tiles(log)
                time.sleep(3.0)
                ctx = self._align_context()
                if ctx is None:
                    raise RuntimeError("receiver not running after the restart")
            self._align_steps(log, ctx)

        self._board_job("Align frames", steps)

    def board_register(self, write: bool) -> None:
        board = self.board_reg_board.currentText()
        boards = list(self._boards()) if board == "both" else [board]
        if board not in ("both",) and board not in self._boards():
            self.board_log.appendPlainText(f"{time.strftime('%H:%M:%S')}  {board} is not in use (master-only mode)")
            return
        try:
            addr = int(self.board_reg_addr.text().strip(), 0)
            value = int(self.board_reg_value.text().strip(), 0) if write else None
        except ValueError:
            return
        if write:
            answer = QtWidgets.QMessageBox.question(
                self, "Write register", f"Write {value:#010x} to {addr:#06x} on {board}?"
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        def steps(log) -> None:
            for b in boards:
                op = f"write:{addr:#x}:{value:#x}" if write else f"read:{addr:#x}"
                log(f"{b} {addr:#06x} = {self._board_ops(b, op)[0]:#010x}")

        self._board_job(f"{'Write' if write else 'Read'} {addr:#06x} on {board}", steps)

    def stop_acquisition(self) -> None:
        answer = QtWidgets.QMessageBox.question(
            self,
            "Stop acquisition",
            "Stop RX cleanly and release DPDK, NIC, and GPU acquisition resources? "
            "The supervisor and control connection will remain online.",
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Yes:
            self.send_control(
                "stop_acquisition", {"command": "stop_acquisition"}
            )

    def _active_column_map(self, metadata: dict) -> tuple[str, dict | None]:
        """(name, map) used to display a product: the receiver's own remap wins (the GUI selector is then disabled)."""
        remapped = receiver_mapped_column_map((metadata or {}).get("sensor_remap"))
        enabled = remapped is None
        if self.column_map.isEnabled() != enabled:
            self.column_map.setEnabled(enabled)
            self.column_map.setToolTip(
                self._column_map_tooltip if enabled else
                f"The receiver remaps the frames itself ('{metadata['sensor_remap'].get('name')}'): no GUI map is applied.")
        if remapped is not None:
            return f"receiver:{metadata['sensor_remap'].get('name')}", remapped
        name = self.column_map.currentText()
        return name, COLUMN_MAPS.get(name)

    def restart_updates(self) -> dict:
        try:
            source_mask = int(self.restart_source_mask.text(), 0)
        except ValueError as error:
            raise ValueError("Source mask must be an integer such as 0x0f") from error
        updates: dict[str, Any] = {
            "num_receivers": self.restart_receivers.value(),
            "burst_writer": {
                "enabled": self.restart_burst_enabled.isChecked(),
                "processing_stage": self.burst_stage.currentText(),
                "filepath_template": self.burst_path.text(),
                "dataset_name": self.burst_dataset.text(),
                "buckets_per_capture": self.restart_burst_capacity.value(),
                "capture_count": self.burst_count.value(),
                "rearm_after_write": self.burst_rearm.isChecked(),
                "strict_complete": self.burst_strict.isChecked(),
                "threshold": {
                    "zlp": self.burst_zlp_threshold.value(),
                    "core_loss": self.burst_core_threshold.value(),
                },
            },
            "thinned_stream": {
                "enabled": self.restart_thin_enabled.isChecked(),
                "start_publishing": self.thin_publish.isChecked(),
                "endpoint": self.restart_thin_endpoint.text(),
                "queue_depth": self.restart_thin_depth.value(),
                "processing_stage": self.thin_stage.currentText(),
                "topic_prefix": self.thin_topic.text(),
                "total_refresh_hz": self.thin_rate.value(),
                "representative_frame_index": self.thin_rep.value(),
                "include_representative_frame": self.thin_include_rep.isChecked(),
                "include_bucket_sum": self.thin_include_sum.isChecked(),
                "include_cumulative": self.thin_include_cum.isChecked(),
                "threshold": {
                    "zlp": self.thin_zlp_threshold.value(),
                    "core_loss": self.thin_core_threshold.value(),
                },
            },
            "control": {
                "enabled": True,
                "endpoint": self.restart_control_endpoint.text(),
            },
            "processor": {
                "noop": self.restart_noop.isChecked(),
                "subtract_dark_frame": self.restart_dark.isChecked(),
                "dark_frame_path": self.restart_dark_path.text(),
                "dark_frame_dataset": self.restart_dark_dataset.text(),
                "apply_valid_pixel_mask": self.restart_valid.isChecked(),
                "valid_pixel_mask_dataset": self.restart_valid_dataset.text(),
                "apply_blr_correction": self.restart_blr.isChecked(),
                "blr_rows": self.restart_blr_rows.value(),
                "blr_zlp_width": self.restart_blr_zlp.value(),
                "blr_zlp_group_columns": self.restart_blr_zgroup.value(),
                "blr_core_group_columns": self.restart_blr_cgroup.value(),
                "apply_dynamic_half_column_mask": self.restart_dynamic.isChecked(),
                "dynamic_mask_median_window_pixels": self.restart_dynamic_window.value(),
                "dynamic_mask_threshold_ratio": self.restart_dynamic_ratio.value(),
                "dynamic_mask_threshold_offset": self.restart_dynamic_offset.value(),
                "dynamic_mask_excluded_edge_rows": self.restart_dynamic_edge.value(),
                "dynamic_mask_two_sided": self.restart_two_sided.isChecked(),
            },
            "sensor_remap": {"map": self.restart_sensor_map.currentText()},
            "stem_rx": {
                "frames_per_tensor": self.restart_frames.value(),
                "header_size": self.restart_header.value(),
                "payload_size": self.restart_payload.value(),
                "expected_source_mask": source_mask,
                "batch_close_slack_packets": self.restart_slack.value(),
                "gpu_header_extract": self.restart_gpu_headers.isChecked(),
                "hds": self.restart_hds.isChecked(),
                "tile_duplicate_prefix_to_simulate_payload": (
                    self.restart_duplicate.isChecked()
                ),
                "capture_latency": self.restart_latency.isChecked(),
            },
            "writer": {
                "noop": not self.restart_writer.isChecked(),
                "filepath": self.restart_writer_path.text(),
                "dataset_name": self.restart_writer_dataset.text(),
                "num_concurrent": self.restart_writer_concurrent.value(),
            },
        }
        extra = self.restart_override.toPlainText().strip()
        if extra:
            advanced = json.loads(extra)
            if not isinstance(advanced, dict):
                raise ValueError("Advanced override must be a JSON object")
            updates = self.deep_merge(updates, advanced)
        return updates

    @staticmethod
    def deep_merge(target: dict, update: dict) -> dict:
        for key, value in update.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                MainWindow.deep_merge(target[key], value)
            else:
                target[key] = value
        return target

    def stage_restart(self, restart: bool) -> None:
        """Stage only the settings that differ from what the receiver reported when this tab was filled, after showing them."""
        if self.restart_baseline is None:
            QtWidgets.QMessageBox.warning(
                self, "Restart settings not loaded",
                "This tab has not been filled from the receiver yet (it was probably not running when the GUI connected). "
                "Wait until the receiver is running and the tab has refreshed, then try again; nothing was sent.",
            )
            return
        try:
            current = self.restart_updates()
        except (ValueError, json.JSONDecodeError) as error:
            QtWidgets.QMessageBox.warning(self, "Invalid restart settings", str(error))
            return
        # Refuse settings the receiver would reject at start-up (it would exit and the GUI would sit in RESTARTING)
        maps_available = list(((getattr(self, "last_state", None) or {}).get("sensor_remap") or {}).get("available", []))
        problems = receiver_ops.restart_stage_problems(
            current, sensor_maps_available=maps_available)
        if problems:
            QtWidgets.QMessageBox.warning(
                self, "Settings the receiver would refuse",
                "Nothing was sent, because the receiver would not start with these settings:\n\n- " + "\n- ".join(problems),
            )
            return
        changes = receiver_ops.diff_updates(self.restart_baseline, current)
        pending = bool(((getattr(self, "last_state", None) or {}).get("acquisition") or {}).get("restart_pending"))
        if not changes:
            if restart and pending:
                staged = receiver_ops.restart_stage_problems(
                    (getattr(self, "last_state", None) or {}).get("pending_config") or {},
                    sensor_maps_available=maps_available)
                if staged:
                    QtWidgets.QMessageBox.warning(
                        self, "Staged settings the receiver would refuse",
                        "The settings already staged in the receiver are invalid, nothing was sent:\n\n- " + "\n- ".join(staged)
                        + "\n\nCorrect them in this tab (so that they differ from the running receiver) and apply again.",
                    )
                    return
                answer = QtWidgets.QMessageBox.question(
                    self, "Restart acquisition",
                    "No setting changed in this tab, but settings are already staged in the receiver. "
                    "Restart with them (about 1 min without data)?",
                )
                if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                    self.send_control("restart", {"command": "restart"})
                return
            QtWidgets.QMessageBox.information(
                self, "Nothing to stage", "No setting in this tab differs from what the receiver is running."
            )
            return
        answer = QtWidgets.QMessageBox.question(
            self, "Stage these changes?",
            f"{len(changes)} setting(s) differ from the running receiver and will be staged"
            + (" and the receiver restarted" if restart else "")
            + ":\n\n" + receiver_ops.describe_changes(changes)
            + ("\n\nNOTE: the sensor map changes the pixel order the receiver produces. The loaded dark frame is NOT converted: "
               "retake the dark after the restart (and the bursts of the old map are in the old order)."
               if any(path[0] == "sensor_remap" for path, _o, _n in changes) else ""),
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.restart_after_stage = restart
        self.send_control(
            "stage_and_restart" if restart else "stage",
            {"command": "stage_restart", "updates": receiver_ops.nest_changes(changes)},
        )

    @QtCore.Slot(str, object)
    def on_control_response(self, tag: str, response: dict) -> None:
        if tag in {"initial", "poll"}:
            self.control_poll_pending = False
        if tag == "apply_mode" and not response.get("ok"):
            self._mode_queue = []  # a refused step ends the switch; the generic dialog below shows the receiver's reason
        if tag == "dark_stage" and not response.get("ok") and '"force": true' in str(response.get("error", "")) \
                and getattr(self, "_last_dark_request", None):
            answer = QtWidgets.QMessageBox.question(
                self, "Load dark anyway?",
                f"The receiver refused this dark:\n\n{response.get('error')}\n\nLoad it anyway? (Its pixel order will not match the data.)")
            if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                forced = {"command": "set_runtime", "processor": {**self._last_dark_request["processor"], "force": True}}
                self._last_dark_request = forced
                self.send_control("dark_stage", forced)
                return
        if tag.startswith("dark_") and not response.get("ok"):
            self._dark_finish(f"Failed: RX rejected {tag}: {response.get('error')}", error=True)
        if not response.get("ok"):
            if tag in {"start_acquisition", "restart", "stop_acquisition"}:
                self.lifecycle_request = None
                self.acquisition_state.set_state(f"{tag.upper()} REJECTED", False)
            if tag in {"initial", "poll"}:
                # Avoid opening a fresh SSH forwarding channel every second
                # while the DAQ control endpoint is not listening.
                self.next_control_poll_at = time.monotonic() + 5.0
            needed = receiver_ops.flags_needed_for_stage_error(response.get("error", ""))
            last = getattr(self, "_last_stage_request", None)
            if needed and last and last[0] == tag and self.runtime_flags_available():
                names = " and ".join({"subtract_dark_frame": "dark subtraction", "apply_blr_correction": "BLR correction"}[k] for k in needed)
                answer = QtWidgets.QMessageBox.question(
                    self, "Switch on " + names + "?",
                    f"The receiver refused this stage: {response.get('error')}\n\nSwitch on {names} now (no restart) and apply the stage again?",
                )
                if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                    self.send_control("apply_processing", {"command": "set_runtime", "processor": needed})
                    self.send_control(tag, last[1])
                return
            if tag not in {"initial", "poll"}:
                QtWidgets.QMessageBox.warning(
                    self, "DAQ control rejected", response.get("error", "Unknown error")
                )
            return
        if tag in {"initial", "poll"}:
            self.next_control_poll_at = time.monotonic() + 1.0
        self.update_state(response, populate=not self.initialized_from_state or tag != "poll")
        if tag == "apply_mode":
            self._mode_next()
        self._dark_on_state(tag, response)
        if tag == "stage_and_restart" and self.restart_after_stage:
            self.restart_after_stage = False
            answer = QtWidgets.QMessageBox.question(
                self,
                "Restart acquisition",
                "The current RX child will stop cleanly. The persistent supervisor "
                "will then relaunch it with the staged settings. Continue?",
            )
            if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                self.send_control("restart", {"command": "restart"})
        if tag == "restart":
            self.statusBar().showMessage(
                "Restart accepted; the supervisor remains online while RX relaunches",
                8000,
            )
        elif tag == "start_acquisition":
            self.statusBar().showMessage("Acquisition start requested", 5000)
        elif tag == "stop_acquisition":
            self.statusBar().showMessage(
                "Acquisition stopping; supervisor remains online", 5000
            )

    def _show_lifecycle(self, lifecycle: str, running: bool, fresh: bool = True) -> None:
        """Badge with an amber in-between state from the click until the supervisor settles.

        The RX child takes tens of seconds (DPDK, NIC, GPU setup) between "start" and
        "running"; replies that predate the request can still report the old state.
        """
        request = self.lifecycle_request
        if request is None:
            # A transition that was NOT started from the lifecycle buttons (tile sync, board bring-up, a restart from another tab or
            # another client) still gets the amber state and a running clock, measured from when the GUI first saw it.
            if lifecycle in {"starting", "restarting", "stopping"}:
                since = getattr(self, "_transition_since", None)
                if since is None or since[0] != lifecycle:
                    since = (lifecycle, time.monotonic())
                    self._transition_since = since
                self.acquisition_state.set_state(f"{lifecycle.upper()}... {time.monotonic() - since[1]:.0f} s", None)
                return
            self._transition_since = None
            self.acquisition_state.set_state(lifecycle.upper(), running)
            return
        self._transition_since = None
        verb, sent = request
        elapsed = time.monotonic() - sent
        if not fresh:  # 1 s tick while polls are slow: only advance the clock
            if lifecycle in {"starting", "restarting", "stopping"}:
                self.acquisition_state.set_state(f"{lifecycle.upper()}... {elapsed:.0f} s", None)
            else:
                self.acquisition_state.set_state(f"{verb} REQUESTED... {elapsed:.0f} s", None)
            return
        settled = {"STOP": {"stopped", "error"}}.get(verb, {"running", "error"})
        if verb == "RESTART" and lifecycle == "running" and elapsed < 5:
            settled = set()  # the old child may still answer for a moment
        if lifecycle in settled and (elapsed > 1.5 or lifecycle != "error"):
            self.lifecycle_request = None
            self.acquisition_state.set_state(
                lifecycle.upper() + (f" after {elapsed:.0f} s" if lifecycle == "error" else ""),
                running,
            )
        elif elapsed > 300:
            self.lifecycle_request = None
            self.acquisition_state.set_state(f"{lifecycle.upper()} (no change after 5 min)", False)
        elif lifecycle in {"starting", "restarting", "stopping"}:
            self.acquisition_state.set_state(f"{lifecycle.upper()}... {elapsed:.0f} s", None)
        else:
            self.acquisition_state.set_state(f"{verb} REQUESTED... {elapsed:.0f} s", None)

    def update_state(self, state: dict, populate: bool) -> None:
        self._update_instrument(state.get("instrument", {}))
        self._seen_failure_id, restart_failure_text = receiver_ops.restart_guard_notice(
            (state.get("supervisor") or {}).get("restart_guard"), getattr(self, "_seen_failure_id", None))
        if restart_failure_text:
            self.statusBar().showMessage("Restart failed: " + restart_failure_text.split("\n")[0], 30000)
            QtWidgets.QMessageBox.warning(self, "Receiver restart failed", restart_failure_text)
        burst, thinned = state["burst_writer"], state["thinned_stream"]
        acquisition = state["acquisition"]
        running = bool(
            state.get("supervisor", {}).get(
                "acquisition_running", acquisition.get("running", False)
            )
        )
        lifecycle = state.get("supervisor", {}).get(
            "state", "running" if running else "stopped"
        )
        supervised = "supervisor" in state
        self.supervised = supervised
        was_running = self.acquisition_running
        self.acquisition_running = running
        self.last_lifecycle = lifecycle
        self._show_lifecycle(lifecycle, running)
        self.start_acquisition_button.setEnabled(
            supervised and lifecycle in {"stopped", "error"} and self.lifecycle_request is None
        )
        self.stop_acquisition_button.setEnabled(
            supervised and lifecycle in {"starting", "running"}
        )
        lifecycle_tooltip = (
            "Start/Stop requires stem_daqiri_supervisor rather than a direct "
            "stem_daqiri_rx invocation."
            if not supervised
            else ""
        )
        self.start_acquisition_button.setToolTip(lifecycle_tooltip)
        self.stop_acquisition_button.setToolTip(lifecycle_tooltip)
        self.thin_apply.setEnabled(running)
        for button in self.restart_setting_buttons:
            button.setEnabled(running)
            button.setToolTip(
                "Restart settings are staged by the RX process; start acquisition first."
                if not running
                else ""
            )
        self.restart_control_endpoint.setEnabled(not supervised)
        self.restart_control_endpoint.setToolTip(
            "The persistent supervisor owns the public control endpoint; change it "
            "in the startup YAML or STEM_DAQIRI_SUPERVISOR_ENDPOINT."
            if supervised
            else ""
        )
        if not running and self.stream_badge is not None:
            self.stream_badge.set_state("DATA IDLE", False)
        elif was_running is False and self.stream_badge is not None:
            self.stream_badge.set_state("DATA WAITING", False)
        burst_available = bool(burst["capability_enabled"])
        if not burst_available:
            burst_label, burst_good = "NOT ALLOCATED", False
            self.burst_state.setToolTip(
                "Enable 'Allocate burst writer' under Apply on restart, then restart acquisition."
            )
        elif burst["busy"]:
            burst_label, burst_good = "CAPTURING / WRITING", False
            self.burst_state.setToolTip("A burst capture or asynchronous file write is active.")
        elif burst["armed"]:
            burst_label, burst_good = "ARMED / WAITING", True
            self.burst_state.setToolTip("Waiting for the next eligible bucket sequence.")
        else:
            burst_label, burst_good = "IDLE", True
            self.burst_state.setToolTip("Burst capability is allocated but not armed.")
        self.burst_state.set_state(burst_label, burst_good)
        self.update_processing_status(state)
        self.update_mode_badge(state)
        self._sync_sensor_map_items(state)
        self._update_dark_warning()
        for button in self.burst_live_buttons:
            button.setEnabled(burst_available and running)
            if not running:
                button.setToolTip("Start acquisition before using live burst controls.")
            elif not burst_available:
                button.setToolTip(
                    "Burst buffers are not allocated. Enable them under Apply on restart."
                )
        summary = {
            "instrument": state.get("instrument", {}),
            "supervisor": state.get("supervisor", {}),
            "acquisition": acquisition,
            "burst_writer": {
                key: burst[key]
                for key in ["capability_enabled", "armed", "busy", "capacity_buckets", "stats"]
            },
            "thinned_stream": {
                key: thinned[key]
                for key in ["capability_enabled", "publishing", "endpoint", "stats"]
            },
        }
        self.status_text.setPlainText(json.dumps(summary, indent=2))
        if running and not was_running:
            populate = True  # the settings may have been only partly known while the receiver was stopped: reload at start
        if not populate:
            return
        try:
            self._populate_controls(state, burst, thinned)
        except (KeyError, TypeError, ValueError) as error:
            # Do NOT mark the tab as loaded: the next poll retries (a half-filled tab once staged refresh 0.0 Hz and friends).
            self.statusBar().showMessage(f"Receiver settings not loaded yet ({error!r}); retrying", 5000)
            return
        self.initialized_from_state = True
        try:
            self.restart_baseline = self.restart_updates()
        except (ValueError, json.JSONDecodeError):
            self.restart_baseline = None

    def _populate_controls(self, state: dict, burst: dict, thinned: dict) -> None:
        ps = state.get("processor_state") or {}
        self.proc_dark.setChecked(bool(ps.get("subtract_dark_frame", False)))
        self.proc_blr.setChecked(bool(ps.get("apply_blr_correction", False)))
        self._set_combo(self.thin_stage, thinned["processing_stage"])
        self.thin_publish.setChecked(thinned["publishing"])
        self.thin_rate.setValue(thinned["total_refresh_hz"])
        self.thin_rep.setValue(thinned["representative_frame_index"])
        self.thin_include_rep.setChecked(thinned["include_representative_frame"])
        self.thin_include_sum.setChecked(thinned["include_bucket_sum"])
        self.thin_include_cum.setChecked(thinned.get("include_cumulative", True))
        self.thin_topic.setText(thinned["topic_prefix"])
        self.thin_zlp_threshold.setValue(thinned["threshold"]["zlp"])
        self.thin_core_threshold.setValue(thinned["threshold"]["core_loss"])
        self._set_combo(self.burst_stage, burst["processing_stage"])
        self.burst_path.setText(burst["filepath_template"])
        self.burst_dataset.setText(burst["dataset_name"])
        self.burst_buckets.setMaximum(max(1, burst["capacity_buckets"]))
        self.burst_buckets.setValue(burst["buckets_per_capture"])
        self.burst_count.setValue(burst["capture_count"])
        self.burst_rearm.setChecked(burst["rearm_after_write"])
        self.burst_strict.setChecked(burst["strict_complete"])
        self.burst_zlp_threshold.setValue(burst["threshold"]["zlp"])
        self.burst_core_threshold.setValue(burst["threshold"]["core_loss"])
        self.populate_restart(state["pending_config"], state)

    @staticmethod
    def _set_combo(widget: QtWidgets.QComboBox, value: str) -> None:
        index = widget.findText(value)
        if index >= 0:
            widget.setCurrentIndex(index)

    def _sync_sensor_map_items(self, state: dict) -> None:
        """Keep the Sensor map dropdown equal to none + the maps the receiver reports (they appear once the receiver runs)."""
        available = [n for n in ((state.get("sensor_remap") or {}).get("available") or []) if n != "none"]
        names = ["none"] + available
        current = self.restart_sensor_map.currentText() or "none"
        items = [self.restart_sensor_map.itemText(i) for i in range(self.restart_sensor_map.count())]
        if current not in names:
            names.append(current)  # a staged choice the receiver does not list: shown, and refused when applying
        if items == names:
            return
        self.restart_sensor_map.blockSignals(True)
        self.restart_sensor_map.clear()
        self.restart_sensor_map.addItems(names)
        self.restart_sensor_map.setCurrentText(current)
        self.restart_sensor_map.blockSignals(False)

    def populate_restart(self, root: dict, state: dict | None = None) -> None:
        burst = root.get("burst_writer", {})
        thin = root.get("thinned_stream", {})
        processor = root.get("processor", {})
        receiver = root.get("stem_rx", {})
        writer = root.get("writer", {})
        control = root.get("control", {})
        self.restart_burst_enabled.setChecked(bool(burst.get("enabled", False)))
        self.restart_burst_capacity.setValue(int(burst.get("buckets_per_capture", 1)))
        self.restart_thin_enabled.setChecked(bool(thin.get("enabled", False)))
        self.restart_thin_endpoint.setText(thin.get("endpoint", "tcp://*:5556"))
        self.restart_thin_depth.setValue(int(thin.get("queue_depth", 2)))
        self.restart_control_endpoint.setText(
            control.get("endpoint", "tcp://*:5557")
        )
        remap_state = ((state if state is not None else getattr(self, "last_state", None)) or {}).get("sensor_remap") or {}
        wanted_map = str((root.get("sensor_remap") or {}).get("map", "none"))
        names = ["none"] + [n for n in remap_state.get("available", []) if n != "none"]
        if wanted_map not in names:
            names.append(wanted_map)
        self.restart_sensor_map.blockSignals(True)
        self.restart_sensor_map.clear()
        self.restart_sensor_map.addItems(names)
        self.restart_sensor_map.setCurrentText(wanted_map)
        self.restart_sensor_map.blockSignals(False)
        self.restart_noop.setChecked(bool(processor.get("noop", True)))
        self.restart_dark.setChecked(bool(processor.get("subtract_dark_frame", False)))
        self.restart_dark_path.setText(processor.get("dark_frame_path", ""))
        self.restart_dark_dataset.setText(
            processor.get("dark_frame_dataset", "/processed")
        )
        self.restart_valid.setChecked(
            bool(processor.get("apply_valid_pixel_mask", False))
        )
        self.restart_valid_dataset.setText(
            processor.get("valid_pixel_mask_dataset", "/valid_pixel_mask")
        )
        self.restart_blr.setChecked(bool(processor.get("apply_blr_correction", False)))
        self.restart_blr_rows.setValue(int(processor.get("blr_rows", 30)))
        self.restart_blr_zlp.setValue(int(processor.get("blr_zlp_width", 768)))
        self.restart_blr_zgroup.setValue(
            int(processor.get("blr_zlp_group_columns", 4))
        )
        self.restart_blr_cgroup.setValue(
            int(processor.get("blr_core_group_columns", 16))
        )
        self.restart_dynamic.setChecked(
            bool(processor.get("apply_dynamic_half_column_mask", False))
        )
        self.restart_dynamic_window.setValue(
            int(processor.get("dynamic_mask_median_window_pixels", 31))
        )
        self.restart_dynamic_ratio.setValue(
            float(processor.get("dynamic_mask_threshold_ratio", 1.0))
        )
        self.restart_dynamic_offset.setValue(
            float(processor.get("dynamic_mask_threshold_offset", 500.0))
        )
        self.restart_dynamic_edge.setValue(
            int(processor.get("dynamic_mask_excluded_edge_rows", 32))
        )
        self.restart_two_sided.setChecked(
            bool(processor.get("dynamic_mask_two_sided", True))
        )
        self.restart_receivers.setValue(int(root.get("num_receivers", 1)))
        self.restart_frames.setValue(int(receiver.get("frames_per_tensor", 128)))
        self.restart_source_mask.setText(
            f"0x{int(receiver.get('expected_source_mask', 255)):02x}"
        )
        self.restart_header.setValue(int(receiver.get("header_size", 42)))
        self.restart_payload.setValue(int(receiver.get("payload_size", 7680)))
        self.restart_slack.setValue(
            int(receiver.get("batch_close_slack_packets", 512))
        )
        self.restart_gpu_headers.setChecked(
            bool(receiver.get("gpu_header_extract", False))
        )
        self.restart_hds.setChecked(bool(receiver.get("hds", False)))
        self.restart_duplicate.setChecked(
            bool(receiver.get("tile_duplicate_prefix_to_simulate_payload", True))
        )
        self.restart_latency.setChecked(bool(receiver.get("capture_latency", False)))
        self.restart_writer.setChecked(not bool(writer.get("noop", True)))
        self.restart_writer_path.setText(
            writer.get("filepath", "/data/stem_continuous.h5")
        )
        self.restart_writer_dataset.setText(
            writer.get("dataset_name", "/processed")
        )
        self.restart_writer_concurrent.setValue(
            int(writer.get("num_concurrent", 3))
        )

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.poll_timer.stop()
        if self.render_timer is not None:
            self.render_timer.stop()
        if self.stream_worker is not None and self.stream_thread is not None:
            QtCore.QMetaObject.invokeMethod(
                self.stream_worker,
                "stop",
                QtCore.Qt.ConnectionType.BlockingQueuedConnection,
            )
            self.stream_thread.quit()
            self.stream_thread.wait(1500)
        QtCore.QMetaObject.invokeMethod(
            self.control_worker,
            "stop",
            QtCore.Qt.ConnectionType.BlockingQueuedConnection,
        )
        self.control_thread.quit()
        self.control_thread.wait(1500)
        event.accept()


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--site")
    site = doeels_site.load(pre.parse_known_args()[0].site)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site",
        help="site description (site/*.json): hosts, endpoints, board cabling; default $DOEELS_SITE or "
        "site/lbl_bench.json. The options below override single values.",
    )
    parser.add_argument(
        "--stream-endpoint",
        default=site.endpoint("stream"),
        help="thinned SUB endpoint, usually an SSH-forwarded local port",
    )
    parser.add_argument(
        "--control-endpoint",
        default=site.endpoint("control"),
        help="control REQ endpoint, usually an SSH-forwarded local port",
    )
    parser.add_argument("--topic", default="stem/", help="subscription prefix")
    parser.add_argument(
        "--max-render-hz",
        type=float,
        default=5.0,
        help="maximum Qt redraw rate; products are still received newest-only",
    )
    parser.add_argument(
        "--controls-only",
        action="store_true",
        help=(
            "show a compact control console without connecting to the thinned "
            "data stream"
        ),
    )
    parser.add_argument(
        "--dark-host", default=site.dark_options()["host"], help="SSH host of the RX for Take dark"
    )
    parser.add_argument(
        "--dark-repo",
        default=site.dark_options()["repo"],
        help="checkout on the RX host holding scripts/dark/take_dark_from_bursts.py",
    )
    parser.add_argument(
        "--dark-archive-dir",
        default=site.dark_options()["archive_dir"],
        help="dark archive on the RX host (must be the container's --dark-container-dir)",
    )
    parser.add_argument(
        "--dark-container-dir",
        default=site.dark_options()["container_dir"],
        help="the dark archive as mounted inside the RX container",
    )
    parser.add_argument(
        "--board-master",
        default="{}:{}".format(*site.board("master")),
        help="SSH host on the master board's 1G slow-control cable, and the board IP",
    )
    parser.add_argument(
        "--board-slave",
        default="{}:{}".format(*site.board("slave")),
        help="SSH host on the slave board's 1G slow-control cable, and the board IP",
    )
    parser.add_argument(
        "--daq-server-host",
        default=site.daq_server_host(),
        help="host running the camera DAQ server stem4d_server (port 42003) for ADC resync "
        "and thermallimit when the instrument service has no ADC resync; localhost = this machine, else reached "
        "over SSH; null in the site file = no legacy server",
    )
    parser.add_argument(
        "--no-power-cycle", action="store_true",
        help="hide the NetBooter power-cycle option of Full bring-up even if the site file has power.netbooter",
    )
    parser.add_argument(
        "--master-only", action="store_true", default="slave" not in site.boards_in_use,
        help="slave HTG unavailable: start with the 'Master only' box ticked (default from the site file's "
        "boards_in_use; the box is remembered between runs)",
    )
    parser.add_argument(
        "--no-board-control", action="store_true", help="disable the FPGA boards tab"
    )
    parser.add_argument(
        "--aux-control-endpoint", action="append", default=list(site.data.get("aux_control_endpoints", [])),
        metavar="ENDPOINT",
        help="control endpoint of another receiver host (e.g. tcp://192.168.111.11:5557, repeatable; site file key "
        "aux_control_endpoints): burst arms are sent to it too with a common first {capture} number",
    )
    args = parser.parse_args()
    args.receivers = [site.ssh(key) for key in site.receivers] or [site.ssh(key) for key in site.hosts]
    args.power = None if args.no_power_cycle else site.power()
    if args.max_render_hz <= 0:
        parser.error("--max-render-hz must be greater than zero")
    return args


def main() -> None:
    args = parse_args()
    AUX_CONTROL_ENDPOINTS[:] = args.aux_control_endpoint
    pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("STEM DAQ Console")
    window = MainWindow(
        args.stream_endpoint,
        args.control_endpoint,
        args.topic,
        args.max_render_hz,
        args.controls_only,
        {
            "host": args.dark_host,
            "repo": args.dark_repo,
            "archive_dir": args.dark_archive_dir,
            "container_dir": args.dark_container_dir,
        },
        None
        if args.no_board_control
        else {
            "master": tuple(args.board_master.split(":", 1)),
            "slave": tuple(args.board_slave.split(":", 1)),
            "daq_server": args.daq_server_host,
            "receivers": args.receivers,
            "power": args.power,
            "master_only": args.master_only,
        },
    )
    window.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
