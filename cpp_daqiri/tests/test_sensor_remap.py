#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sensor remap tables: equal to the GUI map, keep the BLR groups, C++ host helper == NumPy (no GPU/GUI libs needed)."""
import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_receiver_remap as mrr  # noqa: E402

GUI = ROOT / "gui" / "stem_daq_gui.py"
NAMES = ["10c-site1-H5", "10c"]


def load_gui_maps():
    """Extract _load_column_maps/apply_column_map from the GUI source (the GUI needs Qt; these functions do not)."""
    tree = ast.parse(GUI.read_text())
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_load_column_maps", "apply_column_map"}]
    for node in wanted:  # old interpreters cannot evaluate dict[str, dict]; annotations are irrelevant here
        node.returns = None
        for arg in node.args.args:
            arg.annotation = None
    module = ast.Module(body=wanted, type_ignores=[])
    namespace = {"np": np, "json": json, "os": os, "__file__": str(GUI)}
    exec(compile(module, str(GUI), "exec"), namespace)
    return namespace["_load_column_maps"](), namespace["apply_column_map"]


class SensorRemapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maps, apply_gui = load_gui_maps()
        cls.apply_gui = staticmethod(apply_gui)
        with open(mrr.DEFAULT_MAP_FILE) as handle:
            cls.data = json.load(handle)
        rng = np.random.default_rng(7)
        cls.native = rng.integers(-2048, 2048, size=(1024, 3840)).astype(np.float32)

    def test_equals_gui_map(self):
        for name in NAMES:
            col, vflip = mrr.build_remap(self.data[name])
            rx = mrr.apply_remap(self.native, col, vflip)
            gui = self.apply_gui(self.native, self.maps[name])
            self.assertEqual(gui.shape, (1024, 3264))
            self.assertTrue(np.array_equal(rx[:, 768:], gui[:, 192:]), name)  # core: exact
            zlp = rx[:, :768].reshape(1024, 4, 192).mean(axis=1)             # GUI sums the passes for display
            np.testing.assert_allclose(zlp, gui[:, :192], rtol=0, atol=1e-4, err_msg=name)

    def test_blr_groups_survive(self):
        for name in NAMES:
            col, _ = mrr.build_remap(self.data[name])
            for start, width, end in [(768, 16, 3840), (0, 4, 768)]:
                for dest in range(start, end, width):
                    src = [int(n) for n in np.flatnonzero((col >= dest) & (col < dest + width))]
                    # BLR averages a group, so only the SET of columns matters (the ZLP map reverses
                    # some groups internally): one aligned native group maps onto one aligned sensor group.
                    self.assertEqual(src, list(range(src[0], src[0] + width)), (name, dest))
                    self.assertEqual(src[0] % width, 0, (name, dest))

    def test_reference_rows_stay_symmetric(self):
        col, vflip = mrr.build_remap(self.data["10c-site1-H5"])
        frame = np.zeros((1024, 3840), dtype=np.float32)
        frame[:32] = 1  # top reference rows
        frame[992:] = 2
        out = mrr.apply_remap(frame, col, vflip)
        self.assertTrue(set(np.unique(out[:32])) <= {1.0, 2.0})  # flipped columns swap sides, nothing leaks into imaging
        self.assertTrue(np.all(out[32:992] == 0))

    def test_cpp_helper_matches_numpy(self):
        col, vflip = mrr.build_remap(self.data["10c-site1-H5"])
        program = r'''
#include <cstdio>
#include <cstdint>
#include <vector>
#include "stem_sensor_remap.h"
int main(int argc, char** argv) {
  if (argc < 5) return 9;
  stem::SensorRemap r; r.name = "t"; r.col.resize(3840); r.vflip.resize(3840);
  FILE* in = std::fopen(argv[1], "rb");
  if (std::fread(r.col.data(), 2, 3840, in) != 3840 || std::fread(r.vflip.data(), 1, 3840, in) != 3840) return 2;
  std::fclose(in);
  r.validate();
  if (argv[4][0] == 'b') {  // negative case: swap two columns of different core groups -> must be rejected
    std::swap(r.col[800], r.col[900]);
    try { r.validate(); return 5; } catch (const std::exception&) { std::puts("REJECTED"); return 0; }
  }
  std::printf("%016llx\n", (unsigned long long)stem::SensorRemap::compute_hash(r.col, r.vflip));
  std::vector<int16_t> a(1024 * 3840), b(a.size());
  in = std::fopen(argv[2], "rb");
  if (std::fread(a.data(), 2, a.size(), in) != a.size()) return 3;
  std::fclose(in);
  r.apply_to_frame(a.data(), b.data());
  FILE* out = std::fopen(argv[3], "wb"); std::fwrite(b.data(), 2, b.size(), out); std::fclose(out);
  return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "t.cpp").write_text(program)
            (tmp / "tables.bin").write_bytes(col.astype("<u2").tobytes() + vflip.tobytes())
            frame = np.random.default_rng(3).integers(-2048, 2048, size=(1024, 3840)).astype("<i2")
            frame.tofile(tmp / "in.bin")
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "common"),
                            str(tmp / "t.cpp"), "-o", str(tmp / "t")], check=True)
            result = subprocess.run([str(tmp / "t"), str(tmp / "tables.bin"), str(tmp / "in.bin"), str(tmp / "out.bin"), "good"],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout.strip(), f"{mrr.fnv1a64(col, vflip):016x}")
            out = np.fromfile(tmp / "out.bin", dtype="<i2").reshape(1024, 3840)
            self.assertTrue(np.array_equal(out, mrr.apply_remap(frame, col, vflip)))
            bad = subprocess.run([str(tmp / "t"), str(tmp / "tables.bin"), str(tmp / "in.bin"), str(tmp / "out2.bin"), "bad"],
                                 check=True, capture_output=True, text=True)
            self.assertEqual(bad.stdout.strip(), "REJECTED")

    def test_generated_file_is_current(self):
        path = ROOT / "configs" / "sensor_remaps.json"
        self.assertEqual(json.loads(path.read_text()), mrr.build_file(NAMES), "regenerate with scripts/make_receiver_remap.py")


if __name__ == "__main__":
    unittest.main()
