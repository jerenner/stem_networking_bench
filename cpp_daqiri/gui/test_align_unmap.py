"""Frame alignment measurement on a burst taken under the receiver's sensor remap must equal the measurement of the same data in
native order (the link blocks of find_pattern_rows.py assume native columns). Needs numpy + h5py; skipped without them."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

try:
    import h5py
    import numpy as np
except ImportError:  # pragma: no cover
    h5py = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "align"))
sys.path.insert(0, os.path.join(ROOT, "cpp_daqiri", "scripts"))
TABLES = os.path.join(ROOT, "cpp_daqiri", "configs", "sensor_remaps.json")


@unittest.skipIf(h5py is None, "numpy/h5py not installed")
class AlignUnmapTest(unittest.TestCase):
    def test_unmap_inverts_the_receiver_remap(self):
        import find_pattern_rows as fpr
        import make_receiver_remap as mrr
        maps = json.load(open(TABLES))["maps"]
        for name in ("10c-site1-H5", "10c"):
            col = np.array(maps[name]["col"])
            vflip = np.zeros(3840, dtype=bool)
            vflip[maps[name]["vflip"]] = True
            native = np.random.RandomState(5).randint(-2000, 2000, size=(1024, 3840)).astype(np.float32)
            mapped = mrr.apply_remap(native, col.astype(np.uint16), vflip)
            self.assertTrue(np.array_equal(fpr.unmap_to_native(mapped, col, np.flatnonzero(vflip)), native), name)

    def test_measurement_is_identical_for_native_and_remapped_bursts(self):
        import make_receiver_remap as mrr
        maps = json.load(open(TABLES))["maps"]
        entry = maps["10c-site1-H5"]
        col = np.array(entry["col"])
        vflip = np.zeros(3840, dtype=bool)
        vflip[entry["vflip"]] = True
        rng = np.random.RandomState(9)
        frames = (rng.randn(3, 1024, 3840) * 5 + 100).astype(np.int16)           # any complete frames: the point is native == unmapped
        mapped = np.stack([mrr.apply_remap(f, col.astype(np.uint16), vflip) for f in frames])
        info = json.dumps({"name": "10c-site1-H5", "enabled": True, "hash": entry["hash"]})
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "darks", "raw"))
            for kind, data, attr in (("native", frames, None), ("mapped", mapped, info)):
                with h5py.File(os.path.join(tmp, "darks", "raw", f"{kind}.h5"), "w") as f:
                    ds = f.create_dataset("frames", data=data)
                    ds.attrs["flip_top_imaging_rows"] = 1
                    ds.attrs["flip_bottom_reference_rows"] = 1
                    ds.attrs["detector_row_layout_version"] = 2
                    if attr:
                        ds.attrs["sensor_remap"] = attr
            with open(os.path.join(tmp, "darks", "sensor_remaps.json"), "w") as handle:
                json.dump({"maps": {"10c-site1-H5": entry}}, handle)
            out = {}
            for kind in ("native", "mapped"):
                run = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "align", "find_pattern_rows.py"), "--json",
                                      "--boards", "master", os.path.join(tmp, "darks", "raw", f"{kind}.h5")],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr[-500:])
                result = json.loads(run.stdout.strip().splitlines()[-1])
                result.pop("burst")
                out[kind] = result
            self.assertEqual(out["native"], out["mapped"])
            self.assertTrue(out["native"]["boards"]["master"])  # links were found in both

    def test_hash_mismatch_is_refused(self):
        import find_pattern_rows as fpr
        with tempfile.TemporaryDirectory() as tmp:
            info = json.dumps({"name": "10c-site1-H5", "enabled": True, "hash": "0000000000000000"})
            with self.assertRaises(ValueError):
                fpr.load_sensor_remap(info, os.path.join(tmp, "b.h5"), TABLES)

    def test_not_remapped_burst_is_left_alone(self):
        import find_pattern_rows as fpr
        self.assertIsNone(fpr.load_sensor_remap(None, "x.h5"))
        self.assertIsNone(fpr.load_sensor_remap(json.dumps({"name": "none", "enabled": False}), "x.h5"))


if __name__ == "__main__":
    unittest.main()
