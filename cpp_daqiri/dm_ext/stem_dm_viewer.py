"""Display the live STEM thinned stream inside Gatan DigitalMicrograph.

Open this file in DigitalMicrograph's Python editor, edit the configuration
constants below, enable "Execute in background", and execute it. Stop a
background script with Ctrl+Shift+Q.
"""

import os
import sys
import time

import numpy as np


# Use the forwarded endpoint here (normally localhost) or the directly
# reachable IGX management address. This viewer only needs the PUB endpoint.
STREAM_ENDPOINT = "tcp://127.0.0.1:15556"
# Extension: more receivers (e.g. the second IGX forwarded to another local port). The first entry is STREAM_ENDPOINT.
EXTRA_STREAM_ENDPOINTS = ("tcp://127.0.0.1:15566",)
# Extension: map used ONLY when the receiver does not remap the frames itself (the thinned metadata `sensor_remap` is
# absent/disabled, e.g. the mock DAQ or a receiver started with map "none"): "10c" (LBNL), "10c-site1-H5" (site) or "off".
# When the receiver reports its own remap, no map is applied here (it would map the frames twice).
COLUMN_MAP = "off"
# Extension: orchestration sidecar (stem_ops_sidecar.py on this machine). Set ENABLE_OPS False for Josh's original behaviour.
ENABLE_OPS = True
OPS_ENDPOINT = "tcp://127.0.0.1:15600"
TOPIC_PREFIX = "stem/"

# Phase-one DAQ control integration. The Python loop owns the REQ socket and
# services modeless palette commands between image polls.
ENABLE_CONTROL = True
CONTROL_ENDPOINT = "tcp://127.0.0.1:15557"
# Other receiver hosts' supervisor control endpoints (e.g. igx-daq when igx-daq2 is CONTROL_ENDPOINT): every burst arm from the
# palette gives all hosts the same first {capture} number (as the Qt GUI's --aux-control-endpoint). Empty = one host.
AUX_CONTROL_ENDPOINTS = []
CONTROL_STATE_POLL_SECONDS = 1.0
AUTO_LAUNCH_CONTROL_PALETTE = True

# DM updates can be more expensive than receipt. The socket is always drained
# to the newest product so reducing this limit does not backpressure the DAQ.
MAX_DISPLAY_HZ = 2.0
DISPLAY_PRODUCTS = ("representative", "sum", "cumulative")
# Column profiles shown as native 1D DM images (spectra), same numbers as the Qt GUI's profile tabs (mean over imaging rows
# 32..991 per column, NaN-safe): "profile" from the 128-frame sum (single frame if no sum), "cumulative_profile" from the
# cumulative image. Remove an entry to hide that spectrum.
PROFILE_PRODUCTS = ("profile", "cumulative_profile")
RECEIVE_TIMEOUT_MS = 250
STATUS_EVERY_PRODUCTS = 10

# Zero runs until Ctrl+Shift+Q. Set a small positive value for initial tests.
MAX_DISPLAYED_PRODUCTS = 0


def _add_module_directory():
    try:
        directory = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        directory = os.getcwd()
    if directory not in sys.path:
        sys.path.insert(0, directory)


_add_module_directory()
try:
    from stem_stream_protocol import decode_product  # noqa: E402
    from stem_column_map import apply_column_map, column_profile, effective_map, select_map  # noqa: E402
    from stem_dm_control import (  # noqa: E402
        DMControlBridge,
        DMPersistentTagStore,
        PersistentTagMailbox,
        VIEWER_STOP_REQUESTED,
        ZmqControlClient,
        initialize_defaults,
        launch_control_palette,
    )
except ImportError as error:
    raise ImportError(
        "Cannot import the STEM stream/control modules. Run "
        "install_dm_module_path.py with the GMS Python environment, then "
        "restart DigitalMicrograph."
    ) from error

try:  # acquisition modes reuse the Qt GUI's scripts/acquisition_modes.py; the viewer still runs without them
    import stem_dm_modes  # noqa: E402
    MODES_IMPORT_ERROR = None
except Exception as error:  # pragma: no cover - only when the repo's scripts/ folder is missing
    stem_dm_modes = None
    MODES_IMPORT_ERROR = error


IMAGE_KEY_TAG = "STEM DAQ Viewer:Key"          # in each image's own tags: which window it is (e.g. "rx0 sum")
IMAGE_ID_ROOT = "STEM DAQ:Viewer:ImageID"       # persistent tags: key -> DM image ID, to find the window again


def _reusable_image(dm_module, key, shape):
    """The still-open image this viewer made for `key` in an earlier run, or None.

    Reused only when the remembered ID still names an image whose own key tag matches and whose size is the same
    (IDs restart with DM, so the key tag guards against picking up an unrelated image). Any DM API problem -> None
    (a new window, as before)."""
    try:
        found, image_id = dm_module.GetPersistentTagGroup().GetTagAsLong(IMAGE_ID_ROOT + ":" + key)
        if not found:
            return None
        image = dm_module.FindImageByID(int(image_id))
        if image is None or (hasattr(image, "IsValid") and not image.IsValid()):
            return None
        found, tagged = image.GetTagGroup().GetTagAsString(IMAGE_KEY_TAG)
        if not found or tagged != key:
            return None
        if tuple(image.GetNumArray().shape) != tuple(shape):
            return None
        return image
    except Exception:  # noqa: BLE001 - older DM Python API or closed window: just make a new one
        return None


def _remember_image(dm_module, key, image):
    try:
        image.GetTagGroup().SetTagAsString(IMAGE_KEY_TAG, key)
        dm_module.GetPersistentTagGroup().SetTagAsLong(IMAGE_ID_ROOT + ":" + key, int(image.GetID()))
    except Exception:  # noqa: BLE001 - without it the next run simply opens new windows
        pass


class DMImageWindow(object):
    """One persistent DigitalMicrograph image and its mapped NumPy storage."""

    def __init__(self, dm_module, title, array, key=None):
        image = _reusable_image(dm_module, key, array.shape) if key else None
        self.reused = image is not None
        if image is None:
            # Decoded ZeroMQ arrays are views over immutable message bytes. DM's
            # CreateImage requires an owning NumPy array, not merely a contiguous
            # view, so an explicit copy is required at window creation.
            initial = np.array(array, dtype=np.float32, order="C", copy=True)
            image = dm_module.CreateImage(initial)
            if image is None:
                raise RuntimeError("DigitalMicrograph CreateImage returned no image")
            if key:
                _remember_image(dm_module, key, image)
        self._image = image
        self._image.SetName(title)
        if not self.reused:  # a reused image is already on screen; ShowImage could open a second window of it
            self._image.ShowImage()
        self._array = self._image.GetNumArray()
        self._title = title
        if self.reused:
            self.update(title, array)

    @property
    def shape(self):
        return self._array.shape

    def update(self, title, array):
        if array.shape != self._array.shape:
            raise ValueError(
                "image shape changed from {} to {}".format(
                    self._array.shape, array.shape
                )
            )
        if title != self._title:
            self._image.SetName(title)
            self._title = title
        # The DM array maps image memory. Replace values in place rather than
        # rebinding the variable, then explicitly refresh the image display.
        np.copyto(self._array, array, casting="unsafe")
        self._image.UpdateImage()

    def release(self):
        """Release Python references without closing the displayed DM image."""
        self._array = None
        image = self._image
        self._image = None
        del image


class DigitalMicrographViewer(object):
    PROFILE_SOURCES = {"profile": ("sum", "representative"), "cumulative_profile": ("cumulative",)}

    def __init__(self, dm_module, display_products=DISPLAY_PRODUCTS, column_map=None, profile_products=PROFILE_PRODUCTS):
        self._dm = dm_module
        self._column_map = column_map
        self._display_products = tuple(display_products)
        self._profile_products = tuple(profile_products)
        self._windows = {}
        self.last_map_label = "off"

    @staticmethod
    def _title(metadata, product_name, source=None):
        receiver = int(metadata.get("receiver_id", -1))
        stage = metadata.get("processing_stage", "unknown")
        accumulation = metadata.get("accumulation") if isinstance(metadata.get("accumulation"), dict) else {}
        cumulative = "Cumulative ({} frames, epoch {})".format(accumulation.get("frames", "?"), accumulation.get("epoch", "?"))
        labels = {"representative": "Single frame", "sum": "128-frame sum", "cumulative": cumulative}
        if product_name == "profile":
            label = "Column profile ({})".format(labels.get(source, source).lower())
        elif product_name == "cumulative_profile":
            label = "Column profile ({})".format(cumulative.lower())
        else:
            label = labels.get(product_name, product_name)
        return "STEM RX{} - {} - {}".format(receiver, stage, label)

    def _show(self, key, title, array):
        window = self._windows.get(key)
        if window is not None and window.shape != array.shape:
            # The map changed (receiver restarted with another map, or GUI map toggled): a DM image cannot change size,
            # so keep the old image on screen and open a new one.
            window.release()
            window = None
        if window is None:
            receiver, product = key
            window = DMImageWindow(self._dm, title, array, key="rx{} {}".format(receiver, product))
            if window.reused:
                print("STEM DM viewer: reusing the open window '{}'".format(title))
            self._windows[key] = window
        else:
            window.update(title, array)

    def display(self, metadata, arrays):
        receiver = int(metadata.get("receiver_id", -1))
        label, column_map = effective_map(metadata, self._column_map)
        mapped = {}

        def mapped_array(name):
            if name not in mapped:
                array = arrays[name]
                mapped[name] = apply_column_map(array, column_map) if column_map is not None else array
            return mapped[name]

        updated = 0
        for product_name in self._display_products:
            if product_name not in arrays:
                continue
            self._show((receiver, product_name), self._title(metadata, product_name), mapped_array(product_name))
            updated += 1
        for profile_name in self._profile_products:
            source = next((name for name in self.PROFILE_SOURCES.get(profile_name, ()) if name in arrays), None)
            if source is None:
                continue
            profile = column_profile(mapped_array(source)).astype(np.float32)
            self._show((receiver, profile_name), self._title(metadata, profile_name, source), profile)
            updated += 1
        if updated:
            self.last_map_label = label
        return updated

    def release(self):
        for window in self._windows.values():
            window.release()
        self._windows.clear()


def _receive_newest(socket, zmq_module):
    newest = socket.recv_multipart()
    while True:
        try:
            newest = socket.recv_multipart(zmq_module.NOBLOCK)
        except zmq_module.Again:
            return newest


def run(dm_module):
    try:
        import zmq
    except ImportError as error:
        raise RuntimeError(
            "pyzmq is not installed in the DigitalMicrograph Python environment"
        ) from error

    context = zmq.Context.instance()
    subscriber = context.socket(zmq.SUB)
    subscriber.setsockopt(zmq.SUBSCRIBE, TOPIC_PREFIX.encode("utf-8"))
    subscriber.setsockopt(zmq.RCVHWM, 2)
    subscriber.setsockopt(zmq.LINGER, 0)
    subscriber.setsockopt(zmq.RCVTIMEO, RECEIVE_TIMEOUT_MS)
    subscriber.connect(STREAM_ENDPOINT)
    for extra in EXTRA_STREAM_ENDPOINTS:  # one SUB socket may connect to several publishers; receiver_id keeps windows apart
        subscriber.connect(extra)

    control_bridge = None
    control_mailbox = None
    control_tags = None
    if ENABLE_CONTROL:
        control_tags = DMPersistentTagStore(dm_module)
        initialize_defaults(control_tags)
        control_tags.set_bool(VIEWER_STOP_REQUESTED, False)
        control_mailbox = PersistentTagMailbox(control_tags)
        control_client = ZmqControlClient(zmq, CONTROL_ENDPOINT)
        ops_client = ZmqControlClient(zmq, OPS_ENDPOINT, receive_timeout_ms=1500) if ENABLE_OPS else None
        modes = None
        if stem_dm_modes is not None:
            stem_dm_modes.publish_mode_table(control_tags)
            modes = stem_dm_modes.ModeController(control_tags, control_client)
        else:
            print("Acquisition modes unavailable: {}".format(MODES_IMPORT_ERROR))
        control_bridge = DMControlBridge(
            control_mailbox,
            control_client,
            state_poll_seconds=CONTROL_STATE_POLL_SECONDS,
            ops_client=ops_client,
            modes=modes,
            aux_clients=[ZmqControlClient(zmq, endpoint) for endpoint in AUX_CONTROL_ENDPOINTS],
        )
        control_mailbox.set_engine_online(True)
        # Fetch initial values before constructing the palette so fields match
        # the currently effective DAQ configuration where possible.
        control_bridge.tick()
        if AUTO_LAUNCH_CONTROL_PALETTE:
            try:
                launch_control_palette(dm_module)
            except Exception as error:
                print(
                    "Could not auto-launch STEM DAQ controls: {}. Open and "
                    "execute stem_dm_controls.s manually.".format(error)
                )

    viewer = DigitalMicrographViewer(dm_module, column_map=select_map(COLUMN_MAP))
    displayed = 0
    last_display = 0.0
    minimum_interval = 0.0 if MAX_DISPLAY_HZ <= 0 else 1.0 / MAX_DISPLAY_HZ
    print(
        "STEM DM viewer connected to {}; subscribed to {!r}".format(
            STREAM_ENDPOINT, TOPIC_PREFIX
        )
    )

    try:
        while MAX_DISPLAYED_PRODUCTS <= 0 or displayed < MAX_DISPLAYED_PRODUCTS:
            if (
                control_mailbox is not None
                and control_tags.get_bool(VIEWER_STOP_REQUESTED, False)
            ):
                print("STEM DM viewer stop requested from control palette")
                break
            if control_bridge is not None:
                control_bridge.tick()
            try:
                parts = _receive_newest(subscriber, zmq)
            except zmq.Again:
                continue

            now = time.monotonic()
            if now - last_display < minimum_interval:
                continue
            topic, metadata, arrays = decode_product(parts)
            if viewer.display(metadata, arrays) == 0:
                continue
            displayed += 1
            last_display = now
            if STATUS_EVERY_PRODUCTS > 0 and displayed % STATUS_EVERY_PRODUCTS == 0:
                print(
                    "Displayed {} products; latest {} batch {} ({})".format(
                        displayed,
                        topic,
                        metadata.get("batch_index", "?"),
                        "complete" if metadata.get("complete") else "incomplete",
                    )
                )
    except KeyboardInterrupt:
        print("STEM DM viewer interrupted after {} products".format(displayed))
    finally:
        subscriber.close()
        if control_mailbox is not None:
            control_mailbox.set_engine_online(False)
            control_tags.set_bool(VIEWER_STOP_REQUESTED, False)
        viewer.release()
        print("STEM DM viewer stopped")


if __name__ == "__main__":
    try:
        import DigitalMicrograph as DM
    except ImportError as error:
        raise SystemExit(
            "Run this script inside DigitalMicrograph; DigitalMicrograph could not be imported"
        ) from error
    run(DM)
