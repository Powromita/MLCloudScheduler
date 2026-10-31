import unittest
import numpy as np
from data.bitbrains_loader import load as load_bitbrains_trace


class TestTraceLoaders(unittest.TestCase):
    def test_load_bitbrains_trace(self):
        data = load_bitbrains_trace()
        self.assertEqual(data.ndim, 2)
        self.assertEqual(data.shape[1], 4)
        self.assertTrue(np.all(data >= 0))
        self.assertTrue(np.all(data <= 100))


if __name__ == "__main__":
    unittest.main()
