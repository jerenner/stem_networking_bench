"""The start-up default column map named in sensor_column_map.json must exist and be a valid map (no GUI needed)."""
import json
import os
import unittest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sensor_column_map.json")


class DefaultMapTest(unittest.TestCase):
    def setUp(self):
        with open(PATH) as handle:
            self.data = json.load(handle)

    def test_default_exists_and_is_visible(self):
        name = self.data["default_map"]
        self.assertIn(name, self.data)
        self.assertNotIn(name, self.data.get("hidden_in_gui", []))

    def test_default_is_a_valid_permutation_with_row_flips(self):
        entry = self.data[self.data["default_map"]]
        columns = entry["columns"]
        self.assertEqual(len(columns), 3264)
        self.assertEqual(sorted(columns[192:]), sorted(self.data["10c"]["columns"][192:]))   # same CORE set as the plain 10c map
        self.assertTrue(entry.get("zlp_sum_passes"))
        self.assertTrue(all(0 <= v < 3264 for v in entry["row_ops"]["V"]))
        self.assertEqual(sorted(columns[:192]), list(range(192)))                              # ZLP block: indices of the averaged block

    def test_default_is_h5(self):
        self.assertEqual(self.data["default_map"], "10c-site1-H5")


if __name__ == "__main__":
    unittest.main()
