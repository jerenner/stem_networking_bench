#!/usr/bin/env python3
"""Hardware-free tests for scripts/dark/apply_dark.py (archive lookup, copy with md5 check, tiles from masks)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "scripts", "dark"))

import apply_dark as ad  # noqa: E402
import doeels_site  # noqa: E402


def site():
    return doeels_site.load(os.path.join(REPO, "site", "lbl_bench.json"))


def done(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class ApplyDarkScriptTest(unittest.TestCase):
    def test_newest_dark_uses_the_archive_of_the_dark_host(self):
        calls = []

        def fake(s, key, cmd, **kw):
            calls.append((key, cmd))
            return done("dark_20261102_184835.h5\n")
        self.assertEqual(ad.newest_dark(site(), fake), "dark_20261102_184835.h5")
        self.assertEqual(calls[0][0], "rx")
        self.assertIn("ls -1t dark_*.h5", calls[0][1])
        self.assertIn("~/jrenner/stem_daqiri_run/bursts/darks", calls[0][1])

    def test_no_dark_in_the_archive_is_an_error(self):
        with self.assertRaises(RuntimeError):
            ad.newest_dark(site(), lambda *a, **k: done(""))

    def test_copy_to_the_dark_host_itself_does_nothing(self):
        calls = []
        ad.copy_dark(site(), "dark_x.h5", "rx", lambda *a, **k: calls.append(a) or done())
        self.assertEqual(calls, [])

    def test_copy_to_aux_compares_md5(self):
        def fake(s, key, cmd, **kw):
            if cmd.startswith("scp"):
                self.assertIn("igx-daq:", cmd)
                return done()
            return done("86f3a2dfdbb35da468d534efd2213c6d\n")
        lines = []
        ad.copy_dark(site(), "dark_x.h5", "aux", fake, log=lines.append)
        self.assertIn("md5 86f3a2df", lines[0])

    def test_md5_mismatch_is_an_error(self):
        sums = iter(["aaaa\n", "bbbb\n"])

        def fake(s, key, cmd, **kw):
            return done() if cmd.startswith("scp") else done(next(sums))
        with self.assertRaises(RuntimeError) as caught:
            ad.copy_dark(site(), "dark_x.h5", "aux", fake)
        self.assertIn("md5 differs", str(caught.exception))

    def test_failed_scp_is_an_error(self):
        with self.assertRaises(RuntimeError):
            ad.copy_dark(site(), "dark_x.h5", "aux", lambda *a, **k: done("", 1, "Permission denied"))

    def test_tiles_from_masks(self):
        ids = ad.tiles_from_masks(site(), lambda s, b, *ops: [0x03F00000])
        self.assertEqual(len(ids), 48)
        self.assertNotIn(20, ids)
        self.assertNotIn(148, ids)

    def test_cancelled_run_changes_nothing(self):
        import io
        from unittest import mock
        with mock.patch("builtins.input", return_value="n"), mock.patch.object(ad, "newest_dark", return_value="dark_x.h5"), \
                mock.patch.object(ad, "copy_dark") as copy, mock.patch("sys.stdout", new_callable=io.StringIO):
            rc = ad.main(["--site", os.path.join(REPO, "site", "lbl_bench.json")])
        self.assertEqual(rc, 1)
        copy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
