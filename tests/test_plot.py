from HDRAnalyzer import max_decimate, minmax_decimate
import unittest

import numpy as np


class TestMinmaxDecimate(unittest.TestCase):
    def test_single_sample_spikes_survive_decimation(self):
        t = np.arange(150_000, dtype=float)
        y = np.zeros_like(t)
        y[77_777] = 1.0
        y[123] = -1.0

        x, (decimated,) = minmax_decimate(t, [y], 2000)

        self.assertEqual(len(x), 4000)
        self.assertEqual(len(decimated), 4000)
        self.assertEqual(decimated.max(), 1.0)
        self.assertEqual(decimated.min(), -1.0)


class TestMaxDecimate(unittest.TestCase):
    def test_single_sample_spike_survives_decimation(self):
        t = np.arange(150_000, dtype=float)
        y = np.zeros_like(t)
        y[77_777] = 1.0

        x, (decimated,) = max_decimate(t, [y], 2000)

        self.assertEqual(len(x), 2000)
        self.assertEqual(len(decimated), 2000)
        self.assertEqual(decimated.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
