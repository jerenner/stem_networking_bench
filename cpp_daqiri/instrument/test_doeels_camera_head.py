#!/usr/bin/env python3
"""Hardware-free tests of the DoEELS camera-head sequences (doeels_camera_head.py)."""

import unittest

import doeels_camera_head as d

# The 46 lines the legacy server sent (+ card 5 offset and the 2026-12-08 offsets) for `powerupcamera_nosync` on 2026-10-30 11:07 (from its log).
LEGACY_POWER_UP = (
    ["start.sh", "dsh tec stop", "dsh tec shutdown disable", "dsh sensormon off"]
    + ["dsh sensor dac " + b for b in (
        "avdd 2.5", "vddp 1.8", "vddr 1.8", "vguard 0", "biasn 0.40", "biasp 0.20", "n3buf 4.0",
        "osbuf 0.40", "dvdd18 2.5", "dvdd33 3.3", "dvdd2 2.5", "lvdsbias 0.1")]
    + ["dsh bias adc volts", "dsh sensor phase sync 0"]
    + [f"dsh adc offs {c} {v} 1.150 1.150" for c in (1, 2, 3, 4) for v in range(1, 7)]  # card 4 was 1.200 (legacy) until 12-08
    + ["dsh adc offs 5 all 1.300 1.300"]  # card 5 (ZLP pinned at -2048 without it), user 2026-12-08
    + ["sensor_adc_config.sh", "dsh adc phase all all -9000.0",
       "dsh adc write all all 0x04 0x0000", "dsh adc write all all 0x02 0x0000"]
)
LEGACY_RESYNC = ["dsh adc write all all 0x04 0x0000", "dsh adc write all all 0x02 0x0000",
                 "dsh adc write all all 0x4D 0x0008", "dsh adc write all all 0x4D 0x0000"]


class Recorder:
    def __init__(self, replies=None):
        self.lines, self.replies = [], replies or {}

    def __call__(self, line):
        self.lines.append(line)
        return self.replies.get(line, (0, "done\n"))


def run(steps, runner, stop=lambda: False):
    pauses = []
    results = d.run_plan(steps, runner, log=lambda text: None, sleep=pauses.append, stop=stop)
    return results, pauses


class PlanTest(unittest.TestCase):
    def test_power_up_matches_legacy_server_plus_zlp_gain(self):
        # the legacy server sent no gain; the legacy setup_doeels_script.sh did (`dsh gain 0 0 0 0 0 0`, active line)
        lines = [s.line for s in d.plan_power_up(d.Settings())]
        self.assertEqual(lines[:-1], LEGACY_POWER_UP)
        self.assertEqual(lines[-1], "dsh gain 0 0 0 0 0 0")
        self.assertLess(lines.index("sensor_adc_config.sh"), lines.index("dsh gain 0 0 0 0 0 0"))

    def test_zlp_gain_settings_and_lines(self):
        low = [s.line for s in d.plan_power_up(d.Settings(zlp_gain_words=[0xFFFFFFFF] * 6))]  # YAML gives a list
        self.assertEqual(low[-1], "dsh gain " + " ".join(["0xFFFFFFFF"] * 6))
        mixed = d.plan_set_gain([0, 0, 0xFFFFFFFF, 1, 0, 0x10])
        self.assertEqual([s.line for s in mixed], ["dsh gain 0 0 0xFFFFFFFF 0x00000001 0 0x00000010"])
        self.assertTrue(mixed[0].name.startswith("ZLP gain custom"))
        self.assertEqual(d.zlp_gain_label(d.ZLP_GAIN_HIGH), "HIGH (all 0)")
        self.assertEqual(d.zlp_gain_label(d.ZLP_GAIN_LOW), "LOW (all 0xFFFFFFFF)")

    def test_zlp_gain_words_are_checked(self):
        for bad in ([0] * 5, [0] * 7, [-1, 0, 0, 0, 0, 0], [0x100000000, 0, 0, 0, 0, 0], ["0", 0, 0, 0, 0, 0],
                    [True, 0, 0, 0, 0, 0], [0.0, 0, 0, 0, 0, 0], None, "000000"):
            with self.assertRaises(ValueError):
                d.plan_set_gain(bad)
            with self.assertRaises(ValueError):
                d.plan_power_up(d.Settings(zlp_gain_words=bad))

    def test_resync_matches_legacy_server_including_waits(self):
        steps = d.plan_adc_resync(d.Settings())
        self.assertEqual([s.line for s in steps], LEGACY_RESYNC)
        self.assertEqual([s.pause_s for s in steps], [0, 1.0, 30.0, 0])
        self.assertTrue(all(s.fatal for s in steps))

    def test_power_down_retracts_then_stops(self):
        self.assertEqual([s.line for s in d.plan_power_down()], ["dsh mib retract nowait", "stop.sh"])

    def test_tec_protection_off_comes_before_the_biases(self):
        lines = [s.line for s in d.plan_power_up(d.Settings())]
        self.assertLess(lines.index("dsh sensormon off"), lines.index("dsh sensor dac avdd 2.5"))
        no_tec = [s.line for s in d.plan_power_up(d.Settings(disable_tec_protection=False))]
        self.assertNotIn("dsh tec shutdown disable", no_tec)

    def test_settings_are_range_checked(self):
        for bad in (dict(sampling_phase=9500), dict(adc_offset_card=(1, 1, 1)),
                    dict(adc_offset_card=(1, 1, 1, 1)), dict(adc_offset_card=(1, 1, 1, 1, 3)), dict(align_wait_s=0),
                    dict(biases=(("avdd", "9"),)), dict(biases=(("avdd", "2.5; reboot"),))):
            with self.assertRaises(ValueError):
                d.plan_power_up(d.Settings(**bad))


class RunTest(unittest.TestCase):
    def test_all_steps_run_with_pauses(self):
        rec = Recorder()
        results, pauses = run(d.plan_adc_resync(d.Settings()), rec)
        self.assertEqual(rec.lines, LEGACY_RESYNC)
        self.assertTrue(all(r.ok for r in results))
        self.assertEqual(pauses, [1.0, 30.0])

    def test_fatal_failure_stops_the_sequence(self):
        rec = Recorder({"dsh adc write all all 0x02 0x0000": (0, "Error: write failed\n")})
        results, pauses = run(d.plan_adc_resync(d.Settings()), rec)
        self.assertEqual(len(rec.lines), 2)
        self.assertFalse(results[-1].ok)
        self.assertEqual(pauses, [])  # no pause after a failed step

    def test_non_fatal_failure_is_reported_and_sequence_continues(self):
        rec = Recorder({"dsh sensor dac biasn 0.40": (1, "")})
        results, _ = run(d.plan_power_up(d.Settings()), rec)
        self.assertEqual(len(results), len(LEGACY_POWER_UP) + 1)  # + the ZLP gain line
        self.assertEqual([r.name for r in results if not r.ok], ["bias biasn 0.40"])

    def test_ssh_failure_always_stops(self):
        rec = Recorder({"dsh tec stop": (255, "ssh: connect to host ... timed out")})
        results, _ = run(d.plan_power_up(d.Settings()), rec)
        self.assertEqual(len(rec.lines), 2)
        self.assertIn("SSH failed", results[-1].detail)

    def test_known_adc_phase_readback_error_is_accepted(self):
        reply = ("Error: update board 2, register 858(-2)\nError: update board 2, register 860(-2)\n"
                 "Error: soft reset 255(-2)\n")  # the real reply of 2026-10-30
        rec = Recorder({"dsh adc phase all all -9000.0": (0, reply)})
        results, _ = run(d.plan_power_up(d.Settings()), rec)
        self.assertTrue(all(r.ok for r in results))
        other = Recorder({"dsh adc phase all all -9000.0": (0, "Error: no such board 7\n")})
        results, _ = run(d.plan_power_up(d.Settings()), other)
        self.assertEqual([r.name for r in results if not r.ok], ["ADC phase -9000.0 ps"])

    def test_scripts_are_not_judged_on_output(self):
        rec = Recorder({"start.sh": (0, "Error: failed to read reg 5 on ADC brd 2\n")})
        results, _ = run(d.plan_power_up(d.Settings()), rec)
        self.assertTrue(results[0].ok)

    def test_stop_request_ends_before_the_next_step(self):
        rec = Recorder()
        results, _ = run(d.plan_adc_resync(d.Settings()), rec, stop=lambda: len(rec.lines) >= 2)
        self.assertEqual(len(results), 2)


if __name__ == "__main__":
    unittest.main()
