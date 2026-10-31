import unittest
import numpy as np
import pandas as pd
from model.workload_generator import (
    generate_multivariate,
    generate_multivariate_records,
    to_dataframe,
    generate_from_real_data,
    PATTERN,
)


class TestWorkloadGenerator(unittest.TestCase):
    def test_generate_multivariate(self):
        steps = 60
        mv = generate_multivariate(pattern=PATTERN, steps=steps, seed=42)
        self.assertEqual(mv.shape, (steps, 4))
        self.assertTrue(np.all(mv >= 0))
        self.assertTrue(np.all(mv <= 100))

        with self.assertRaises(ValueError):
            generate_multivariate(pattern="unknown", steps=steps)

    def test_generate_multivariate_records(self):
        steps = 40
        records = generate_multivariate_records(pattern=PATTERN, steps=steps, seed=42)
        self.assertEqual(len(records), steps)
        first = records[0]
        self.assertIn("timestamp", first)
        self.assertIn("cpu_usage", first)
        self.assertIn("memory_usage", first)
        self.assertIn("network_io", first)
        self.assertIn("disk_io", first)
        self.assertIn("workload", first)
        self.assertEqual(first["timestamp"], 0)

    def test_to_dataframe(self):
        arr = np.array([[10.5, 12.0, 15.0, 8.0], [20.0, 22.0, 25.0, 18.0]])
        dataframe = to_dataframe(arr, pattern_name=PATTERN)
        self.assertIsInstance(dataframe, pd.DataFrame)
        self.assertListEqual(
            list(dataframe.columns),
            ["time_step", "cpu_usage", "memory_usage", "network_io", "disk_io", "pattern"],
        )
        self.assertEqual(len(dataframe), 2)

    def test_generate_from_real_data(self):
        bitbrains_data = generate_from_real_data(steps=50, start_offset=0)
        self.assertEqual(bitbrains_data.shape, (50, 4))
        self.assertTrue(np.all(bitbrains_data >= 0))
        self.assertTrue(np.all(bitbrains_data <= 100))

    def test_segment_slices_stay_inside_segment(self):
        from data.bitbrains_loader import load
        from model.data_split import split_bounds
        full = load()
        lo, hi = split_bounds(len(full))["test"]
        sl = generate_multivariate(pattern=PATTERN, steps=100, seed=10**6, segment="test")
        np.testing.assert_allclose(sl, full[hi - 100:hi])   # offset clipped to the segment end

    def test_test_slice_with_context(self):
        from data.bitbrains_loader import load
        from model.config import CONTEXT_SIZE
        from model.data_split import split_bounds
        from model.workload_generator import test_slice_with_context
        full = load()
        lo, _ = split_bounds(len(full))["test"]
        arr, warm = test_slice_with_context(steps=50, offset=0)
        self.assertEqual(warm, CONTEXT_SIZE)
        np.testing.assert_allclose(arr[warm:], full[lo:lo + 50])


if __name__ == "__main__":
    unittest.main()
