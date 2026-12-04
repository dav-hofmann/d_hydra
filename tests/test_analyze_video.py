from analyze.analyze_video import analyze_video
from analyze.pq import pq_eotf
import os
import shutil
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")


VIDEO = os.path.join(ROOT, "Jolt.mkv")
REFERENCE = os.path.join(DATA, "jolt.analysis.csv")


class TestAnalyzeJolt(unittest.TestCase):
    def test_every_frame_matches_reference(self):
        self.assertTrue(os.path.isfile(VIDEO), "Jolt.mkv not present")
        self.assertTrue(shutil.which("ffmpeg") and shutil.which(
            "ffprobe"), "FFmpeg not installed")

        expected = np.genfromtxt(REFERENCE, delimiter=",", skip_header=1)

        rows, metadata = analyze_video(VIDEO)
        actual = np.array(rows)

        self.assertEqual(metadata, {
            "Resolution": "3840x2160",
            "Mastering Display": "min: 0.0050 cd/m2, max: 1000 cd/m2 - BT.2020",
        })

        self.assertEqual(actual.shape, expected.shape)
        t, peak, avg, ratios, beyond, dist = actual[:, 0], actual[:, 1], actual[:,
                                                                                2], actual[:, 3:6], actual[:, 6], actual[:, 7]
        e_t, e_peak, e_avg, e_ratios, e_beyond, e_dist = expected[:, 0], expected[:, 1], expected[:,
                                                                                                  2], expected[:, 3:6], expected[:, 6], expected[:, 7]

        np.testing.assert_allclose(t, e_t, atol=1e-9)
        # Jolt.mkv is 24 fps and 24.671s long, so the last frame should end at the end of the video
        self.assertAlmostEqual(t[-1] + 1 / 24, 24.671, delta=0.01)
        np.testing.assert_allclose(peak, e_peak, rtol=1e-4)
        np.testing.assert_allclose(avg, e_avg, rtol=1e-4)
        # Tolerates ~800 of 8.3M pixels flipping gamut classification at triangle edges
        np.testing.assert_allclose(ratios, e_ratios, atol=1e-4)
        np.testing.assert_allclose(ratios.sum(axis=1), 1.0, atol=1e-9)
        np.testing.assert_allclose(beyond, e_beyond, atol=1e-4)
        np.testing.assert_allclose(dist, e_dist, atol=1e-4)


class TestAnalyzeFraming(unittest.TestCase):
    """Two-frame lossless HDR10 clips with a uniform gray (Y=600) picture, generated via
    ffmpeg -f lavfi -i "color=size=WxH:rate=1:duration=2,format=yuv420p10le,geq=lum=...:cb=512:cr=512" -c:v ffv1
    - pad_none.mkv: 64x36 (16:9)
    - pad_needed.mkv: 96x40 (2.4:1), no letterboxes
    - letterbox.mkv: 64x36 with 6 black rows (Y=64) at top and bottom
    """
    GRAY_NITS = pq_eotf((600 - 64) / 876) * 10000

    def assert_frames(self, name, picture_fraction, **kwargs):
        self.assertTrue(shutil.which("ffmpeg") and shutil.which(
            "ffprobe"), "FFmpeg not installed")

        rows = np.array(analyze_video(
            os.path.join(DATA, name), **kwargs)[0])
        peak, avg = rows[:, 1], rows[:, 2]

        self.assertEqual(len(rows), 2)
        np.testing.assert_allclose(peak, self.GRAY_NITS, rtol=1e-3)
        # Letterboxes are exactly black, so they only dilute the average
        np.testing.assert_allclose(avg, peak * picture_fraction, rtol=1e-6)
        np.testing.assert_allclose(rows[:, 3:6], [[1, 0, 0]] * 2, atol=1e-9)

    def test_no_padding_when_16_9(self):
        self.assert_frames("pad_none.mkv", 1)

    def test_pads_to_16_9(self):
        # 96x40 is padded to 96x54
        self.assert_frames("pad_needed.mkv", 40 / 54)

    def test_letterbox_is_kept_by_default(self):
        self.assert_frames("letterbox.mkv", 24 / 36)

    def test_autocrop_removes_letterbox(self):
        self.assert_frames("letterbox.mkv", 1, autocrop=True)

    def test_autocrop_does_not_pad(self):
        self.assert_frames("pad_needed.mkv", 1, autocrop=True)


if __name__ == "__main__":
    unittest.main()
