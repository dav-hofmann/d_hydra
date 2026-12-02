import os
import shutil
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from HDRAnalyzer_V8 import analyze_video

VIDEO = os.path.join(ROOT, "Jolt.mkv")
REFERENCE = os.path.join(ROOT, "tests", "data", "jolt_frame_full_pixel.csv")


@unittest.skipUnless(os.path.isfile(VIDEO), "Jolt.mkv not present")
@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg not installed")
class TestAnalyzeJolt(unittest.TestCase):
    def test_every_frame_full_pixel_matches_reference(self):
        expected = np.genfromtxt(REFERENCE, delimiter=",", skip_header=1)

        actual = np.array(analyze_video(VIDEO, fps_val="0", use_subsample=False))

        self.assertEqual(actual.shape, expected.shape)
        t, peak, avg, ratios = actual[:, 0], actual[:, 1], actual[:, 2], actual[:, 3:]
        e_t, e_peak, e_avg, e_ratios = expected[:, 0], expected[:, 1], expected[:, 2], expected[:, 3:]

        np.testing.assert_allclose(t, e_t, atol=1e-9)
        np.testing.assert_allclose(peak, e_peak, rtol=1e-4)
        np.testing.assert_allclose(avg, e_avg, rtol=1e-4)
        # Tolerates ~800 of 8.3M pixels flipping gamut classification at triangle edges
        np.testing.assert_allclose(ratios, e_ratios, atol=1e-4)
        np.testing.assert_allclose(ratios.sum(axis=1), 1.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
