"""DigitalMicrograph persistent-tag bridge for STEM DAQ controls.

The modeless DM-script palette writes typed settings and a monotonically
increasing request sequence into DigitalMicrograph persistent tags. The Python
image loop consumes each request, translates it to the DAQIRI JSON protocol,
and publishes the response and a compact status snapshot back to the tags.
"""

import json
import os
import sys
import time

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # code run inside DM without a module file
    _HERE = os.getcwd()
_SCRIPTS = os.path.normpath(os.path.join(_HERE, "..", "..", "scripts"))
if os.path.isdir(_SCRIPTS) and _SCRIPTS not in sys.path:
    sys.path.append(_SCRIPTS)
import zlp_gain  # noqa: E402  (ZLP gain words, shared with the Qt GUI)
from stem_instrument_protocol import (
    BIAS_CHANNELS, TEMPERATURE_CHANNELS, instrument_view, link_text, measurement_text,
)


TAG_ROOT = "STEM DAQ"
REQUEST_SEQUENCE = TAG_ROOT + ":Control:Request:Sequence"
REQUEST_COMMAND = TAG_ROOT + ":Control:Request:Command"
RESPONSE_SEQUENCE = TAG_ROOT + ":Control:Response:Sequence"
RESPONSE_JSON = TAG_ROOT + ":Control:Response:JSON"
STATE_SEQUENCE = TAG_ROOT + ":State:Sequence"
STATE_JSON = TAG_ROOT + ":State:JSON"
ENGINE_ONLINE = TAG_ROOT + ":State:EngineOnline"
ENGINE_HEARTBEAT = TAG_ROOT + ":State:EngineHeartbeat"
VIEWER_STOP_REQUESTED = TAG_ROOT + ":Viewer:StopRequested"

VISUALIZATION_ROOT = TAG_ROOT + ":Control:Visualization"
BURST_ROOT = TAG_ROOT + ":Control:Burst"
CAMERA_ROOT = TAG_ROOT + ":Control:Camera"
SCAN_ROOT = TAG_ROOT + ":Control:Scan"
OPS_ROOT = TAG_ROOT + ":Control:Ops"
OPS_STATE_ROOT = TAG_ROOT + ":State:Ops"
MODE_ROOT = TAG_ROOT + ":Control:Mode"
MODE_STATE_ROOT = TAG_ROOT + ":State:Mode"
DARK_STATE_ROOT = TAG_ROOT + ":State:Dark"
BURST_STATE_ROOT = TAG_ROOT + ":State:BurstCounter"  # NOT State:Burst: that is the Status tab text line (a DM tag cannot be both)
DEFAULT_CAPTURE_SPEC = "raw:3,dark_subtracted:3,dark_blr:3,corrected:3,thresholded:3"  # the Qt GUI's default

STAGES = (
    "raw",
    "dark_subtracted",
    "dark_blr",
    "corrected",
    "thresholded",
)


class DMPersistentTagStore(object):
    """Scalar-only adapter around DigitalMicrograph's persistent TagGroup."""

    def __init__(self, dm_module):
        self._dm = dm_module

    def get_long(self, path, default=0):
        success, value = self._dm.GetPersistentTagGroup().GetTagAsLong(path)
        return int(value) if success else int(default)

    def get_float(self, path, default=0.0):
        success, value = self._dm.GetPersistentTagGroup().GetTagAsDouble(path)
        return float(value) if success else float(default)

    def get_bool(self, path, default=False):
        success, value = self._dm.GetPersistentTagGroup().GetTagAsBoolean(path)
        return bool(value) if success else bool(default)

    def get_string(self, path, default=""):
        success, value = self._dm.GetPersistentTagGroup().GetTagAsString(path)
        return str(value) if success else str(default)

    def set_long(self, path, value):
        self._dm.GetPersistentTagGroup().SetTagAsLong(path, int(value))

    def set_float(self, path, value):
        self._dm.GetPersistentTagGroup().SetTagAsDouble(path, float(value))

    def set_bool(self, path, value):
        self._dm.GetPersistentTagGroup().SetTagAsBoolean(path, bool(value))

    def set_string(self, path, value):
        self._dm.GetPersistentTagGroup().SetTagAsString(path, str(value))


def _field(root, name):
    return root + ":" + name


def _stage(value, field_name):
    value = str(value).strip()
    if value not in STAGES:
        raise ValueError(
            "{} must be one of {} (received {!r})".format(
                field_name, ", ".join(STAGES), value
            )
        )
    return value


def build_request(command, tags):
    """Build one control-protocol request from typed palette settings."""

    if command in ("start_acquisition", "stop_acquisition", "get_state"):
        return {"command": command}

    # Acquisition modes: handled in this process by stem_dm_modes.ModeController (same plan as the Qt GUI).
    if command in ("mode_preview", "mode_apply"):
        return {"command": "dm." + command, "index": tags.get_long(_field(MODE_ROOT, "Index"), 0)}

    # Orchestrated operations: served by stem_ops_sidecar.py, not by the receiver supervisor.
    if command == "ops_refresh":
        return {"command": "ops.status"}
    if command == "ops_plan_masks":
        return {"command": "ops.plan_masks"}
    if command == "ops_sync_tiles":
        return {"command": "ops.sync_tiles"}
    if command == "ops_abort":
        return {"command": "ops.abort"}
    if command == "ops_set_stage":
        return {"command": "ops.set_stage", "stage": _stage(tags.get_string(_field(OPS_ROOT, "Stage"), "dark_subtracted"), "ops stage")}
    if command == "ops_apply_dark":
        value = tags.get_string(_field(OPS_ROOT, "DarkPath"), "").strip()
        if value and not value.startswith("/"):  # a bare archive name: the sidecar copies it to every receiver host first
            return {"command": "ops.apply_dark", "name": value}
        return {"command": "ops.apply_dark", "path": value}
    if command == "ops_take_dark":
        return {"command": "ops.take_dark", "note": tags.get_string(_field(OPS_ROOT, "DarkNote"), ""),
                "keep_raw": tags.get_bool(_field(OPS_ROOT, "DarkKeepRaw"), False)}
    if command == "ops_load_new_dark":  # the dark the last Take dark archived
        return {"command": "ops.load_dark", "name": tags.get_string(_field(OPS_STATE_ROOT, "DarkResultName"), "").strip()}
    if command == "ops_load_archived_dark":
        return {"command": "ops.load_dark", "name": tags.get_string(_field(OPS_ROOT, "ArchivedDark"), "").strip()}
    if command == "ops_latest_dark":
        return {"command": "ops.latest_dark"}
    if command == "ops_capture_set":
        return {"command": "ops.capture_set", "spec": tags.get_string(_field(OPS_ROOT, "CaptureSpec"), DEFAULT_CAPTURE_SPEC).strip()}
    if command == "ops_bringup":
        return {"command": "ops.bringup", "mask": tags.get_string(_field(OPS_ROOT, "Mask"), "0x03f00000").strip()}

    instrument_actions = {
        "refresh_instrument": "instrument.get_state",
        "camera_read_temperature": "camera.read_temperature",
        "camera_read_biases": "camera.read_biases",
        "camera_power_up": "camera.power_up",
        "camera_power_down": "camera.power_down",
        "camera_insert": "camera.insert",
        "camera_retract": "camera.retract",
        "detector_read_links": "detector.read_link_status",
        "detector_resync": "detector.resync",
        "detector_auto_align": "detector.auto_align",
        "start_scan": "scan.start",
        "stop_scan": "scan.stop",
        "abort_scan": "scan.abort",
    }
    if command == "camera_set_gain":  # palette: GainPreset 0 HIGH, 1 LOW, 2 custom (GainWords); the service re-checks
        if tags.get_bool(_field(CAMERA_ROOT, "ReadOnly"), False):
            raise ValueError("This instrument backend supports reads only")
        preset = ("high", "low", "custom")[min(max(tags.get_long(_field(CAMERA_ROOT, "GainPreset"), 0), 0), 2)]
        try:
            words = zlp_gain.words_for(preset, tags.get_string(_field(CAMERA_ROOT, "GainWords"), ""))
        except ValueError as error:
            raise ValueError("ZLP gain not sent: " + str(error)) from None
        return zlp_gain.request(words)

    if command in instrument_actions:
        if tags.get_bool(_field(CAMERA_ROOT, "ReadOnly"), False) and command not in (
            "refresh_instrument", "camera_read_temperature", "camera_read_biases", "detector_read_links"
        ):
            raise ValueError("This instrument backend supports reads only")
        return {"command": instrument_actions[command]}

    if command == "configure_scan":
        if tags.get_bool(_field(CAMERA_ROOT, "ReadOnly"), False):
            raise ValueError("Scan configuration is unavailable in read-only mode")
        return {
            "command": "scan.configure",
            "scan": {
                "pause_count": tags.get_long(
                    _field(SCAN_ROOT, "PauseCount"), 200
                ),
                "read_count": tags.get_long(_field(SCAN_ROOT, "ReadCount"), 1),
                "positions_x": tags.get_long(
                    _field(SCAN_ROOT, "PositionsX"), 1
                ),
                "rows": tags.get_long(_field(SCAN_ROOT, "Rows"), 1),
                "flyback": tags.get_long(_field(SCAN_ROOT, "Flyback"), 100),
                "flush_memory": tags.get_bool(
                    _field(SCAN_ROOT, "FlushMemory"), True
                ),
            },
        }

    if command == "apply_visualization":
        return {
            "command": "set_runtime",
            "thinned_stream": {
                "publishing": tags.get_bool(
                    _field(VISUALIZATION_ROOT, "Publishing"), True
                ),
                "processing_stage": _stage(
                    tags.get_string(
                        _field(VISUALIZATION_ROOT, "ProcessingStage"),
                        "corrected",
                    ),
                    "visualization processing stage",
                ),
                "total_refresh_hz": tags.get_float(
                    _field(VISUALIZATION_ROOT, "RefreshHz"), 1.0
                ),
                "representative_frame_index": tags.get_long(
                    _field(VISUALIZATION_ROOT, "RepresentativeFrame"), 64
                ),
                "include_representative_frame": tags.get_bool(
                    _field(VISUALIZATION_ROOT, "IncludeRepresentative"), True
                ),
                "include_bucket_sum": tags.get_bool(
                    _field(VISUALIZATION_ROOT, "IncludeSum"), True
                ),
                "include_cumulative": tags.get_bool(
                    _field(VISUALIZATION_ROOT, "IncludeCumulative"), True
                ),
                "threshold": {
                    "zlp": tags.get_float(
                        _field(VISUALIZATION_ROOT, "ZLPThreshold"), 0.0
                    ),
                    "core_loss": tags.get_float(
                        _field(VISUALIZATION_ROOT, "CoreLossThreshold"), 0.0
                    ),
                },
            },
        }

    if command == "restart_accumulation":  # new cumulative sum in the receiver (no receiver restart)
        return {"command": "set_runtime", "thinned_stream": {"accumulation": {"action": "restart"}}}

    if command in ("configure_burst", "arm_burst"):
        action = "arm" if command == "arm_burst" else ""
        return {
            "command": "set_runtime",
            "burst_writer": {
                "action": action,
                "processing_stage": _stage(
                    tags.get_string(
                        _field(BURST_ROOT, "ProcessingStage"), "corrected"
                    ),
                    "burst processing stage",
                ),
                "filepath_template": tags.get_string(
                    _field(BURST_ROOT, "FilepathTemplate"),
                    "/data/stem_burst_rx{receiver}_{capture}_{stage}.h5",
                ),
                "dataset_name": tags.get_string(
                    _field(BURST_ROOT, "DatasetName"), "/frames"
                ),
                "buckets_per_capture": tags.get_long(
                    _field(BURST_ROOT, "BucketsPerCapture"), 1
                ),
                "capture_count": tags.get_long(
                    _field(BURST_ROOT, "CaptureCount"), 1
                ),
                "rearm_after_write": tags.get_bool(
                    _field(BURST_ROOT, "RearmAfterWrite"), True
                ),
                "strict_complete": tags.get_bool(
                    _field(BURST_ROOT, "StrictComplete"), False
                ),
                "threshold": {
                    "zlp": tags.get_float(
                        _field(BURST_ROOT, "ZLPThreshold"), 0.0
                    ),
                    "core_loss": tags.get_float(
                        _field(BURST_ROOT, "CoreLossThreshold"), 0.0
                    ),
                },
            },
        }

    if command in ("disarm_burst", "abort_burst"):
        action = "disarm" if command == "disarm_burst" else "abort"
        return {
            "command": "set_runtime",
            "burst_writer": {"action": action},
        }

    raise ValueError("unknown DM control command {!r}".format(command))


def initialize_defaults(tags):
    """Populate palette fields only when they have not been set previously."""

    defaults = (
        ("bool", _field(VISUALIZATION_ROOT, "Publishing"), True),
        ("string", _field(VISUALIZATION_ROOT, "ProcessingStage"), "corrected"),
        ("float", _field(VISUALIZATION_ROOT, "RefreshHz"), 1.0),
        ("long", _field(VISUALIZATION_ROOT, "RepresentativeFrame"), 64),
        ("bool", _field(VISUALIZATION_ROOT, "IncludeRepresentative"), True),
        ("bool", _field(VISUALIZATION_ROOT, "IncludeSum"), True),
        ("bool", _field(VISUALIZATION_ROOT, "IncludeCumulative"), True),
        ("float", _field(VISUALIZATION_ROOT, "ZLPThreshold"), 0.0),
        ("float", _field(VISUALIZATION_ROOT, "CoreLossThreshold"), 0.0),
        ("string", _field(BURST_ROOT, "ProcessingStage"), "corrected"),
        (
            "string",
            _field(BURST_ROOT, "FilepathTemplate"),
            "/data/stem_burst_rx{receiver}_{capture}_{stage}.h5",
        ),
        ("string", _field(BURST_ROOT, "DatasetName"), "/frames"),
        ("long", _field(BURST_ROOT, "BucketsPerCapture"), 1),
        ("long", _field(BURST_ROOT, "CaptureCount"), 1),
        ("bool", _field(BURST_ROOT, "RearmAfterWrite"), True),
        ("bool", _field(BURST_ROOT, "StrictComplete"), False),
        ("float", _field(BURST_ROOT, "ZLPThreshold"), 0.0),
        ("float", _field(BURST_ROOT, "CoreLossThreshold"), 0.0),
        ("string", _field(OPS_ROOT, "Stage"), "dark_subtracted"),
        ("string", _field(OPS_ROOT, "DarkPath"), "/data/darks/"),
        ("string", _field(OPS_ROOT, "Mask"), "0x03f00000"),
        ("string", _field(OPS_ROOT, "DarkNote"), ""),
        ("string", _field(OPS_ROOT, "ArchivedDark"), ""),
        ("string", _field(OPS_ROOT, "CaptureSpec"), DEFAULT_CAPTURE_SPEC),
        ("long", _field(SCAN_ROOT, "PauseCount"), 200),
        ("long", _field(SCAN_ROOT, "ReadCount"), 1),
        ("long", _field(SCAN_ROOT, "PositionsX"), 1),
        ("long", _field(SCAN_ROOT, "Rows"), 1),
        ("long", _field(SCAN_ROOT, "Flyback"), 100),
        ("bool", _field(SCAN_ROOT, "FlushMemory"), True),
    )
    getters = {
        "bool": tags.get_bool,
        "string": tags.get_string,
        "float": tags.get_float,
        "long": tags.get_long,
    }
    setters = {
        "bool": tags.set_bool,
        "string": tags.set_string,
        "float": tags.set_float,
        "long": tags.set_long,
    }
    # A Take dark result belongs to the session that took it: never offer a stale one after a viewer restart.
    for name in ("DarkResultName", "DarkResultSummary", "DarkLoadText", "CaptureSetResult"):
        tags.set_string(_field(OPS_STATE_ROOT, name), "")
    for value_type, path, default in defaults:
        # Scalar Py_TagGroup access has no generic existence query. Strings use
        # a private sentinel; numeric defaults are harmless to refresh because
        # the palette writes them back before queuing an apply command.
        if value_type == "string":
            current = getters[value_type](path, "__STEM_DAQ_MISSING__")
            if current == "__STEM_DAQ_MISSING__":
                setters[value_type](path, default)
        else:
            current = getters[value_type](path, default)
            setters[value_type](path, current)


def publish_dark_state(tags, state):
    """Loaded dark as the receiver reports it (Dark tab)."""
    proc = state.get("processor_state") or {}
    eff = (state.get("effective_config") or {}).get("processor", {}) or {}
    path = proc.get("dark_path") or eff.get("dark_frame_path") or ""
    on = bool(proc.get("subtract_dark_frame", eff.get("subtract_dark_frame", False)))
    loaded = proc.get("dark_loaded_unix")
    tags.set_string(_field(DARK_STATE_ROOT, "Path"), path or "none (all zeros)")
    tags.set_string(_field(DARK_STATE_ROOT, "Subtracting"), "ON" if on else "off")
    tags.set_string(_field(DARK_STATE_ROOT, "LoadedAt"),
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(loaded)) if loaded and loaded > 1 else "at receiver start")
    tags.set_string(_field(DARK_STATE_ROOT, "ReceiverWarning"), str(proc.get("dark_remap_warning") or ""))


def publish_burst_counter(tags, state):
    """The receiver's monotonic {capture} counter (Burst tab): the number the next capture will get."""
    burst = state.get("burst_writer") or {}
    number = burst.get("next_capture_number")
    stats = burst.get("stats") or {}
    if number is None:
        text = "not reported by this receiver"
    else:
        text = "{} ({}; {} files written since start)".format(
            number, "ARMED" if burst.get("armed") else ("writing" if burst.get("busy") else "idle"),
            stats.get("captures_written", 0))
    tags.set_string(_field(BURST_STATE_ROOT, "NextNumber"), text)


def coordinate_arm(request, main_state, aux_clients, note=lambda text: None):
    """Burst arm on several receiver hosts (the Qt GUI's _coordinate_arm): every host gets the same first {capture} number.

    base = max(next_capture_number of the main host, of every reachable aux host); the arm (with capture_index_base) is
    sent to the aux hosts here (best effort, failures only noted) and the returned request goes to the main host.
    A host never goes below its own counter. No aux hosts or not an arm: request unchanged."""
    burst = request.get("burst_writer") if request.get("command") == "set_runtime" else None
    if not burst or burst.get("action") != "arm" or not aux_clients:
        return request
    base = int(((main_state or {}).get("burst_writer") or {}).get("next_capture_number", 0) or 0)
    reachable = []
    for client in aux_clients:
        try:
            state = client.request({"command": "get_state"})
            base = max(base, int((state.get("burst_writer") or {}).get("next_capture_number", 0) or 0))
            reachable.append(client)
        except Exception as error:  # an aux host that is down must not block the main host
            note("burst numbering: aux host {} not reachable ({})".format(getattr(client, "endpoint", "?"), error))
    coordinated = dict(request, burst_writer=dict(burst, capture_index_base=base))
    for client in reachable:
        try:
            reply = client.request(coordinated)
            if not reply.get("ok", True):
                raise RuntimeError(reply.get("error", "refused"))
        except Exception as error:
            note("burst arm on aux host {} failed: {}".format(getattr(client, "endpoint", "?"), error))
    return coordinated


def compact_status(state):
    """Extract stable, human-readable palette status fields from DAQ state."""

    supervisor = state.get("supervisor", {})
    acquisition = state.get("acquisition", {})
    running = bool(
        supervisor.get("acquisition_running", acquisition.get("running", False))
    )
    lifecycle = supervisor.get("state", "running" if running else "stopped")

    thinned = state.get("thinned_stream", {})
    if not thinned.get("capability_enabled", False):
        visualization = "not allocated"
    elif thinned.get("publishing", False):
        visualization = "{} at {:.3g} Hz".format(
            thinned.get("processing_stage", "unknown"),
            float(thinned.get("total_refresh_hz", 0.0)),
        )
    else:
        visualization = "publishing disabled"

    burst = state.get("burst_writer", {})
    if not burst.get("capability_enabled", False):
        burst_status = "not allocated"
    elif burst.get("busy", False):
        burst_status = "capturing / writing"
    elif burst.get("armed", False):
        burst_status = "armed / waiting"
    else:
        burst_status = "idle"

    instrument = state.get("instrument", {})
    if not instrument.get("enabled", False):
        instrument_status = "disabled"
    elif not instrument.get("service_online", False):
        instrument_status = "offline"
    else:
        operation = instrument.get("operation", {})
        if operation.get("state") == "running":
            instrument_status = "{}: {}".format(
                operation.get("name", "operation"),
                operation.get("step", "running"),
            )
        else:
            camera = instrument.get("camera", {})
            instrument_status = "{} / {}".format(
                camera.get("power_state", "unknown"),
                camera.get("insertion_state", "unknown"),
            )

    return {
        "control": "online" if state.get("ok", False) else "error",
        "acquisition": str(lifecycle),
        "visualization": visualization,
        "burst": burst_status,
        "instrument": instrument_status,
        "message": str(
            state.get("supervisor_message", state.get("message", ""))
        ),
    }


class PersistentTagMailbox(object):
    def __init__(self, tags):
        self.tags = tags
        self.last_request_sequence = tags.get_long(REQUEST_SEQUENCE, 0)
        self.state_sequence = tags.get_long(STATE_SEQUENCE, 0)

    def next_request(self):
        sequence = self.tags.get_long(REQUEST_SEQUENCE, 0)
        if sequence <= self.last_request_sequence:
            return None
        self.last_request_sequence = sequence
        command = self.tags.get_string(REQUEST_COMMAND, "")
        return sequence, build_request(command, self.tags)

    def publish_response(self, sequence, response):
        self.tags.set_string(RESPONSE_JSON, json.dumps(response, sort_keys=True))
        self.tags.set_long(RESPONSE_SEQUENCE, sequence)

    def publish_state(self, state):
        status = compact_status(state)
        thinned = state.get("thinned_stream", {})
        burst = state.get("burst_writer", {})
        instrument = state.get("instrument", {})
        camera = instrument.get("camera", {})
        detector = instrument.get("detector", {})
        operation = instrument.get("operation", {})
        scan = instrument.get("scan", {})
        visualization_fields = (
            ("bool", "Publishing", thinned.get("publishing")),
            ("string", "ProcessingStage", thinned.get("processing_stage")),
            ("float", "RefreshHz", thinned.get("total_refresh_hz")),
            ("long", "RepresentativeFrame", thinned.get("representative_frame_index")),
            (
                "bool",
                "IncludeRepresentative",
                thinned.get("include_representative_frame"),
            ),
            ("bool", "IncludeSum", thinned.get("include_bucket_sum")),
            ("bool", "IncludeCumulative", thinned.get("include_cumulative")),
        )
        burst_fields = (
            ("string", "ProcessingStage", burst.get("processing_stage")),
            ("string", "FilepathTemplate", burst.get("filepath_template")),
            ("string", "DatasetName", burst.get("dataset_name")),
            ("long", "BucketsPerCapture", burst.get("buckets_per_capture")),
            ("long", "CaptureCount", burst.get("capture_count")),
            ("bool", "RearmAfterWrite", burst.get("rearm_after_write")),
            ("bool", "StrictComplete", burst.get("strict_complete")),
        )
        setters = {
            "bool": self.tags.set_bool,
            "string": self.tags.set_string,
            "float": self.tags.set_float,
            "long": self.tags.set_long,
        }
        for value_type, name, value in visualization_fields:
            if value is not None:
                setters[value_type](_field(VISUALIZATION_ROOT, name), value)
        for value_type, name, value in burst_fields:
            if value is not None:
                setters[value_type](_field(BURST_ROOT, name), value)
        for root, threshold in (
            (VISUALIZATION_ROOT, thinned.get("threshold", {})),
            (BURST_ROOT, burst.get("threshold", {})),
        ):
            if "zlp" in threshold:
                self.tags.set_float(_field(root, "ZLPThreshold"), threshold["zlp"])
            if "core_loss" in threshold:
                self.tags.set_float(
                    _field(root, "CoreLossThreshold"), threshold["core_loss"]
                )
        instrument_fields = (
            ("bool", CAMERA_ROOT, "ServiceOnline", instrument.get("service_online")),
            ("string", CAMERA_ROOT, "Mode", instrument.get("mode")),
            ("string", CAMERA_ROOT, "PowerState", camera.get("power_state")),
            (
                "string",
                CAMERA_ROOT,
                "InsertionState",
                camera.get("insertion_state"),
            ),
            ("float", CAMERA_ROOT, "TemperatureC", camera.get("temperature_c")),
            (
                "float",
                CAMERA_ROOT,
                "TargetTemperatureC",
                camera.get("target_temperature_c"),
            ),
            (
                "bool",
                CAMERA_ROOT,
                "DetectorSynchronized",
                detector.get("synchronized"),
            ),
            ("bool", CAMERA_ROOT, "DetectorAligned", detector.get("aligned")),
            (
                "string",
                CAMERA_ROOT,
                "DetectorLinks",
                ", ".join(str(item) for item in detector.get("links", [])),
            ),
            ("string", CAMERA_ROOT, "OperationName", operation.get("name")),
            ("string", CAMERA_ROOT, "OperationState", operation.get("state")),
            ("string", CAMERA_ROOT, "OperationStep", operation.get("step")),
            ("string", CAMERA_ROOT, "OperationError", operation.get("error")),
            (
                "long",
                CAMERA_ROOT,
                "OperationCompletedSteps",
                operation.get("completed_steps"),
            ),
            (
                "long",
                CAMERA_ROOT,
                "OperationTotalSteps",
                operation.get("total_steps"),
            ),
            ("string", SCAN_ROOT, "State", scan.get("state")),
            ("long", SCAN_ROOT, "ScanNumber", scan.get("scan_number")),
            ("long", SCAN_ROOT, "ExpectedFrames", scan.get("expected_frames")),
            ("long", SCAN_ROOT, "ReceivedFrames", scan.get("received_frames")),
            ("long", SCAN_ROOT, "PauseCount", scan.get("pause_count")),
            ("long", SCAN_ROOT, "ReadCount", scan.get("read_count")),
            ("long", SCAN_ROOT, "PositionsX", scan.get("positions_x")),
            ("long", SCAN_ROOT, "Rows", scan.get("rows")),
            ("long", SCAN_ROOT, "Flyback", scan.get("flyback")),
            ("bool", SCAN_ROOT, "FlushMemory", scan.get("flush_memory")),
        )
        for value_type, root, name, value in instrument_fields:
            if value is not None:
                setters[value_type](_field(root, name), value)
        view = instrument_view(instrument)
        self.tags.set_bool(_field(CAMERA_ROOT, "ReadOnly"), view["read_only"])
        self.tags.set_string(_field(CAMERA_ROOT, "MaximumTemperature"), view["maximum_temperature"])
        self.tags.set_string(_field(CAMERA_ROOT, "TargetTemperatureText"), view["target_temperature"])
        self.tags.set_string(_field(CAMERA_ROOT, "AlignmentText"), view["aligned"])
        self.tags.set_string(_field(CAMERA_ROOT, "TemperatureReadStatus"), view["temperature_status"])
        self.tags.set_string(_field(CAMERA_ROOT, "BiasReadStatus"), view["bias_status"])
        self.tags.set_string(_field(CAMERA_ROOT, "LinkReadStatus"), view["link_status"])
        self.tags.set_string(_field(CAMERA_ROOT, "TemperatureWarning"), view["temperature_warning"])
        self.tags.set_string(_field(CAMERA_ROOT, "SynchronizationText"), view["synchronized"])
        self.tags.set_string(_field(CAMERA_ROOT, "ZlpGainText"), zlp_gain.status_text(instrument))
        self.tags.set_bool(_field(CAMERA_ROOT, "ZlpGainAvailable"), zlp_gain.available(instrument))
        for name in TEMPERATURE_CHANNELS:
            self.tags.set_string(_field(CAMERA_ROOT, "Temperature:" + name),
                                 measurement_text(view["temperatures"].get(name)))
        for name in BIAS_CHANNELS:
            self.tags.set_string(_field(CAMERA_ROOT, "Bias:" + name),
                                 measurement_text(view["biases"].get(name)))
        modules = {str(item["module_id"]): item for item in view["links"]}
        for module_id in range(8):
            module = modules.get(str(module_id))
            self.tags.set_string(_field(CAMERA_ROOT, "Link:" + str(module_id)),
                                 link_text(module) if module else "not read")
        self.state_sequence += 1
        self.tags.set_string(STATE_JSON, json.dumps(state, sort_keys=True))
        for name, value in status.items():
            self.tags.set_string(_field(TAG_ROOT + ":State", name.title()), value)
        publish_dark_state(self.tags, state)
        publish_burst_counter(self.tags, state)
        self.tags.set_long(STATE_SEQUENCE, self.state_sequence)

    def publish_ops(self, response):
        """Show an ops-sidecar reply in the palette tags (summary lines, operation progress, plan text)."""
        tags = self.tags
        if not response.get("ok"):
            tags.set_string(_field(OPS_STATE_ROOT, "Message"), "ERROR: " + str(response.get("error", "failed")))
            return
        if "receivers" in response:
            lines = []
            for name, rx in sorted(response["receivers"].items()):
                if not rx.get("online"):
                    lines.append("{}: OFFLINE ({})".format(name, rx.get("error", "")))
                else:
                    lines.append("{}: {} stage={} dark={} tiles={}".format(
                        name, rx.get("lifecycle"), rx.get("stage"), "on" if rx.get("dark") else "off", rx.get("tiles")))
            tags.set_string(_field(OPS_STATE_ROOT, "Receivers"), " | ".join(lines))
            mismatch, unknown = [], []
            for name, rx in sorted(response["receivers"].items()):
                if not rx.get("online"):
                    continue
                if not rx.get("dark_meta_known"):
                    unknown.append(name)
                mismatch += ["{}: {}".format(name, m) for m in rx.get("dark_mismatch", [])]
            tags.set_string(_field(OPS_STATE_ROOT, "DarkMismatch"),
                            "; ".join(mismatch) + (" -> take a new dark" if mismatch else "") if mismatch else
                            ("dark metadata unknown on {} (no dark host / no record)".format(", ".join(unknown)) if unknown
                             else "none: the dark matches the current settings"))
            runtime = all(rx.get("runtime_switchable") for rx in response["receivers"].values() if rx.get("online"))
            result = (response.get("operation") or {}).get("result") or {}
            if result.get("name") and (response.get("operation") or {}).get("name") == "take_dark":
                tags.set_string(_field(OPS_STATE_ROOT, "DarkResultName"), result["name"])
                tags.set_string(_field(OPS_STATE_ROOT, "DarkResultSummary"), result.get("summary", "").replace("\n", " | "))
                tags.set_string(_field(OPS_STATE_ROOT, "DarkLoadText"),
                                "Dark {} archived:\n\n{}\n\n".format(result.get("stamp", ""), result.get("summary", ""))
                                + ("WARNING:\n- " + "\n- ".join(result.get("mismatch", [])) + "\n\n" if result.get("mismatch") else "")
                                + ("Load it into the running receiver(s) now? (no restart)" if runtime
                                   else "Restart the receiver(s) now with this dark? (about 1 min without data)"))
            operation = response.get("operation") or {}
            if operation.get("name") == "capture_set":
                result = operation.get("result") or {}
                if operation.get("state") == "done" and result:
                    text = "Done: {}; manifest {} saved in {}; {}".format(
                        result.get("numbers", ""), result.get("manifest", ""), os.path.dirname(result.get("local_path", "")),
                        result.get("uploaded", ""))
                    if result.get("warnings"):
                        text += " | WARNING: " + "; ".join(result["warnings"])
                elif operation.get("state") == "failed":
                    text = "FAILED: {} (bursts already taken stay on disk)".format(operation.get("error", ""))
                else:
                    text = "{}: {}".format(operation.get("state", ""), operation.get("step", ""))
                tags.set_string(_field(OPS_STATE_ROOT, "CaptureSetResult"), text)
            tags.set_string(_field(OPS_STATE_ROOT, "ArchivedLoadText"),
                            "Load this archived dark on every receiver?\n\n"
                            + ("(no restart)" if runtime else "The receivers RESTART one after the other (about 1 min each).")
                            + "\n\nOnly valid if the FPGA boards were not restarted, resynced or re-aligned since it was taken.")
            operation = response.get("operation", {})
            tags.set_string(_field(OPS_STATE_ROOT, "OperationName"), str(operation.get("name", "")))
            tags.set_string(_field(OPS_STATE_ROOT, "OperationState"), str(operation.get("state", "idle")))
            tags.set_string(_field(OPS_STATE_ROOT, "OperationStep"), str(operation.get("step", "")))
            tags.set_string(_field(OPS_STATE_ROOT, "OperationError"), str(operation.get("error", "")))
            tags.set_string(_field(OPS_STATE_ROOT, "Log"), "\n".join(operation.get("log", [])))
            tags.set_bool(_field(OPS_STATE_ROOT, "WriteAllowed"), bool(response.get("allow_write")))
            # Message keeps the reply to the last command (e.g. why a capture set was refused) until the next command
        elif "name" in response and "started" not in response:  # ops.latest_dark
            tags.set_string(_field(OPS_STATE_ROOT, "NewestDark"), str(response["name"]))
            tags.set_long(_field(OPS_STATE_ROOT, "NewestDarkSequence"), tags.get_long(_field(OPS_STATE_ROOT, "NewestDarkSequence"), 0) + 1)
            tags.set_string(_field(OPS_STATE_ROOT, "Message"), "newest archived dark: {}".format(response["name"]))
        elif "automatic" in response:
            tags.set_string(_field(OPS_STATE_ROOT, "Plan"), "now master {} slave {}; automatic mask would be master {} slave {} ({} tiles expected)".format(
                response["current"]["master"], response["current"]["slave"], response["automatic"]["master"],
                response["automatic"]["slave"], response["expected_tiles"]))
        else:
            tags.set_string(_field(OPS_STATE_ROOT, "Message"), str(response.get("started") or response.get("message") or "ok"))

    def publish_error(self, message):
        self.state_sequence += 1
        self.tags.set_string(_field(TAG_ROOT + ":State", "Control"), "offline")
        self.tags.set_string(_field(TAG_ROOT + ":State", "Message"), str(message))
        self.tags.set_long(STATE_SEQUENCE, self.state_sequence)

    def set_engine_online(self, online):
        self.tags.set_bool(ENGINE_ONLINE, online)
        self.tags.set_float(ENGINE_HEARTBEAT, time.time())


class ZmqControlClient(object):
    def __init__(self, zmq_module, endpoint, receive_timeout_ms=1500):
        self._zmq = zmq_module
        self.endpoint = endpoint
        self.receive_timeout_ms = int(receive_timeout_ms)

    def request(self, request):
        socket = self._zmq.Context.instance().socket(self._zmq.REQ)
        socket.setsockopt(self._zmq.LINGER, 0)
        socket.setsockopt(self._zmq.SNDTIMEO, 1000)
        socket.setsockopt(self._zmq.RCVTIMEO, self.receive_timeout_ms)
        try:
            socket.connect(self.endpoint)
            socket.send_json(request)
            return socket.recv_json()
        finally:
            socket.close()


class DMControlBridge(object):
    """Service palette commands and periodic state polls from the image loop."""

    def __init__(self, mailbox, client, state_poll_seconds=1.0, ops_client=None, ops_poll_seconds=2.0, modes=None,
                 aux_clients=()):
        self.mailbox = mailbox
        self.aux_clients = list(aux_clients)  # other receiver hosts' supervisors: burst arms get one shared {capture} number
        self.last_state = None
        self.modes = modes  # stem_dm_modes.ModeController or None (palette Mode tab then reports that it is unavailable)
        self.client = client
        self.state_poll_seconds = float(state_poll_seconds)
        self.next_state_poll = 0.0
        self.ops_client = ops_client
        self.ops_poll_seconds = float(ops_poll_seconds)
        self.next_ops_poll = 0.0

    def _ops_request(self, request):
        if self.ops_client is None:
            return {"ok": False, "error": "no ops sidecar configured (ENABLE_OPS in the viewer, and stem_ops_sidecar.py running)"}
        try:
            return self.ops_client.request(request)
        except Exception as error:
            return {"ok": False, "error": "ops sidecar unreachable: {}".format(error)}

    def _publish_state(self, state):
        self.last_state = state
        self.mailbox.publish_state(state)
        if self.modes is not None:
            from stem_dm_modes import publish_mode_state
            publish_mode_state(self.mailbox.tags, state)

    def _mode_request(self, sequence, request):
        if self.modes is None:
            error = "acquisition modes unavailable (stem_dm_modes / scripts/acquisition_modes.py not importable)"
            tags = self.mailbox.tags
            tags.set_string(_field(MODE_STATE_ROOT, "Message"), error)
            tags.set_string(_field(MODE_STATE_ROOT, "PlanText"), error)
            tags.set_bool(_field(MODE_STATE_ROOT, "PlanOK"), False)
            tags.set_long(_field(MODE_STATE_ROOT, "PlanSequence"), sequence)
            return {"ok": False, "error": error}
        if request["command"] == "dm.mode_preview":
            return self.modes.preview(sequence, int(request["index"]))
        return self.modes.apply(int(request["index"]))  # the state poll right after this shows the new mode

    def _note_gain_result(self, response):
        """Camera tab line under the ZLP gain status: the last Apply result. It stays until the next Apply (the Status
        tab Message line is overwritten by the next state poll, so a refusal there was never seen)."""
        if self.mailbox.tags.get_string(REQUEST_COMMAND, "") != "camera_set_gain":
            return
        text = ("Apply: sent at " + time.strftime("%H:%M:%S")) if response.get("ok") else \
            ("Apply REFUSED at {}: {}".format(time.strftime("%H:%M:%S"), response.get("error", "failed")))
        self.mailbox.tags.set_string(_field(CAMERA_ROOT, "ZlpGainMessage"), text)

    def tick(self, now=None):
        now = time.monotonic() if now is None else float(now)
        try:
            pending = self.mailbox.next_request()
        except Exception as error:
            response = {"ok": False, "error": str(error)}
            sequence = self.mailbox.last_request_sequence
            self.mailbox.publish_response(sequence, response)
            self.mailbox.publish_error(response["error"])
            self._note_gain_result(response)
            self.next_state_poll = now + self.state_poll_seconds
            return response
        if pending is not None:
            sequence, request = pending
            if str(request.get("command", "")).startswith("dm.mode_"):
                response = self._mode_request(sequence, request)
                self.mailbox.publish_response(sequence, response)
                self.next_state_poll = now + 0.2
                return response
            if str(request.get("command", "")).startswith("ops."):
                response = self._ops_request(request)
                self.mailbox.publish_response(sequence, response)
                self.mailbox.publish_ops(response)
                self.next_ops_poll = now + 0.5
                return response
            notes = []
            try:
                request = coordinate_arm(request, self.last_state, self.aux_clients, notes.append)
                response = self.client.request(request)
            except Exception as error:
                response = {"ok": False, "error": str(error)}
            self.mailbox.publish_response(sequence, response)
            self._note_gain_result(response)
            if response.get("ok"):
                self._publish_state(response)
            else:
                self.mailbox.publish_error(
                    response.get("error", "control rejected")
                )
            if notes:  # aux-host problems of a coordinated arm: the main host was armed anyway
                self.mailbox.tags.set_string(_field(TAG_ROOT + ":State", "Message"), "; ".join(notes))
            self.next_state_poll = now + self.state_poll_seconds
            return response

        if self.ops_client is not None and now >= self.next_ops_poll:
            self.next_ops_poll = now + self.ops_poll_seconds
            self.mailbox.publish_ops(self._ops_request({"command": "ops.status"}))
        if now < self.next_state_poll:
            return None
        try:
            response = self.client.request({"command": "get_state"})
        except Exception as error:
            response = {"ok": False, "error": str(error)}
            self.mailbox.publish_error(response["error"])
            self.next_state_poll = now + max(5.0, self.state_poll_seconds)
        else:
            self.next_state_poll = now + self.state_poll_seconds
            if response.get("ok"):
                self._publish_state(response)
            else:
                self.mailbox.publish_error(
                    response.get("error", "control rejected")
                )
        return response


def launch_control_palette(dm_module):
    """Launch the bundled modeless DM-script palette from embedded Python."""

    palette_path = os.path.join(os.path.dirname(__file__), "stem_dm_controls.s")
    with open(palette_path, "r") as stream:
        source = stream.read()
    dm_module.ExecuteScriptString(source)
