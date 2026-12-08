from plot import max_decimate, minmax_decimate, plot_from_csv
import unittest
from unittest.mock import mock_open, patch

import matplotlib.pyplot as plt
import numpy as np


class TestPlotFromCsv(unittest.TestCase):
    def test_chart_uses_one_based_frame_numbers(self):
        csv = "time,peak,avg,r709,rp3,r2020\n0,200,20,0.8,0.15,0.05\n0.04,100,30,0.7,0.1,0.2\n"
        with patch("plot.open", mock_open(read_data=csv), create=True), \
                patch("plot.plt.savefig"), patch("plot.plt.close", wraps=plt.close) as close:
            plot_from_csv("clip.analysis.csv", 1920, 1080, 150)

        brightness, gamut, _ = close.call_args.args[0].axes
        self.assertEqual(brightness.texts[0].get_text(
        ), "MaxCLL Frame: 1\nMaxFALL Frame: 2")
        self.assertEqual(gamut.texts[0].get_text(),
                         "Max P3 Frame: 1\nMax Rec.2020 Frame: 2")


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
