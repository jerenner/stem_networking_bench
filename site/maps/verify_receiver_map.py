"""Check sensor_column_map_10c-site1_receiver.json against the GUI map '10c-site1' on a random 1024x3840 frame.
usage: python3 verify_receiver_map.py [path/to/gui/sensor_column_map.json]"""
import json, sys, os
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
gui_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "cpp_daqiri", "gui", "sensor_column_map.json")
gui = json.load(open(gui_path))["10c-site1"]
rcv = json.load(open(os.path.join(here, "sensor_column_map_10c-site1_receiver.json")))

def gui_apply(image):  # same logic as stem_daq_gui.apply_column_map for this map
    image = image.copy()
    image[:, :192] = image[:, :768].reshape(1024, 4, 192).mean(axis=1)
    out = image[:, np.array(gui["columns"])]
    cols = np.array(gui["row_ops"]["V"])
    out[:, cols] = out[::-1, cols]
    return out

def rcv_apply(image):
    out = image[:, np.array(rcv["columns"])]
    cols = np.array(rcv["row_ops"]["V"])
    out[:, cols] = out[::-1, cols]
    return out

rng = np.random.default_rng(1)
frame = rng.integers(-2048, 2048, size=(1024, 3840)).astype(np.float64)
g, r = gui_apply(frame), rcv_apply(frame)
assert sorted(rcv["columns"]) == list(range(3840))
zlp = r[:, :768].reshape(1024, 4, 192).mean(axis=1)
assert np.array_equal(zlp, g[:, :192]), "ZLP mismatch"
assert np.array_equal(r[:, 768:], g[:, 192:]), "CORE mismatch"
print("OK: receiver map reproduces the GUI 10c-site1 frame (ZLP after 4-pass mean, CORE exact)")
