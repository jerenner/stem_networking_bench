"""Runtime dark/BLR flags in the mock receiver (same rules as stem_rx_main.cpp apply_runtime); no Qt needed."""
import unittest

from mock_stem_daq import handle, initial_state


class RuntimeFlagsMockTest(unittest.TestCase):
    def setUp(self):
        self.state = initial_state("tcp://*:5556", "tcp://*:5557")

    def call(self, **request):
        return handle(self.state, {"command": "set_runtime", **request})

    def test_refused_without_always_float(self):
        with self.assertRaises(ValueError):
            self.call(processor={"apply_blr_correction": True})

    def test_switch_flags_load_dark_and_select_dark_blr(self):
        self.state["processor_state"] = {"always_float": True, "runtime_switchable": True, "subtract_dark_frame": False,
                                          "apply_blr_correction": False, "dark_loaded": False, "dark_path": "", "dark_loaded_unix": 0}
        with self.assertRaises(ValueError):  # dark_blr needs both flags
            self.call(thinned_stream={"processing_stage": "dark_blr"})
        self.call(processor={"subtract_dark_frame": True, "apply_blr_correction": True, "dark_frame_path": "/data/darks/d.h5"})
        ps = self.state["processor_state"]
        self.assertTrue(ps["subtract_dark_frame"] and ps["apply_blr_correction"] and ps["dark_loaded"])
        self.assertEqual(self.state["effective_config"]["processor"]["dark_frame_path"], "/data/darks/d.h5")
        self.call(thinned_stream={"processing_stage": "dark_blr"})
        self.assertEqual(self.state["thinned_stream"]["processing_stage"], "dark_blr")
        with self.assertRaises(ValueError):  # cannot drop BLR while the live view needs it
            self.call(processor={"apply_blr_correction": False})
        self.assertTrue(self.state["processor_state"]["apply_blr_correction"])  # refused: nothing changed


if __name__ == "__main__":
    unittest.main()
