from analyze.analyze_video import analyze_video
from analyze.cm_analyze import find_cm_analyze
from analyze.pq import pq_eotf
import os
import shutil
import unittest
from unittest.mock import patch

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

        with open(REFERENCE, encoding="utf-8") as reference:
            csv_lines = (
                line for line in reference if not line.startswith("#"))
            next(csv_lines)
            expected = np.loadtxt(csv_lines, delimiter=",")

        rows, metadata = analyze_video(VIDEO, autocrop=True)
        actual = np.array(rows)

        self.assertEqual(metadata, {
            "Resolution": "3840x2160",
            "Crop": "B=274, T=274, R=0, L=0",
            "Mastering Display": "min: 0.0050 cd/m2, max: 1000 cd/m2 - BT.2020",
        })

        self.assertEqual(actual.shape, expected.shape)
        t, peak, avg, ratios, beyond, dist = actual[:, 0], actual[:, 1], actual[:,
                                                                                2], actual[:, 3:6], actual[:, 6], actual[:, 7]
        e_t, e_peak, e_avg, e_ratios, e_beyond, e_dist = expected[:, 0], expected[:, 1], expected[:,
                                                                                                  2], expected[:, 3:6], expected[:, 6], expected[:, 7]

        np.testing.assert_allclose(t, e_t, atol=1e-9)
        # The 24 fps video starts at 1.000s, 0.996s after the container starts.
        np.testing.assert_allclose(t, np.arange(568) / 24, rtol=0, atol=1e-9)
        self.assertAlmostEqual(t[-1] + 1 / 24, 24.671 - 0.996, delta=0.01)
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


class TestAnalyzeSegments(unittest.TestCase):
    """Decoding in parallel segments must match decoding in a single FFmpeg process.
    segments.ts is MPEG-TS (no seek index) with a 1.483333s start time and a keyframe every 1.25s,
    so evenly spaced seek targets land mid-GOP. Generated via
    ffmpeg -f lavfi -i "testsrc2=size=64x36:rate=24:duration=8,format=yuv420p10le" -c:v libx265
    -x265-params keyint=30:min-keyint=30:scenecut=0:bframes=3 -f mpegts
    """
    VIDEO = os.path.join(DATA, "segments.ts")

    def analyze(self, segments, **kwargs):
        with patch("analyze.analyze_video.psutil.cpu_count", return_value=segments):
            return np.array(analyze_video(self.VIDEO, **kwargs)[0])

    def assert_segments_match_single(self, **kwargs):
        self.assertTrue(shutil.which("ffmpeg") and shutil.which(
            "ffprobe"), "FFmpeg not installed")

        single = self.analyze(1, **kwargs)
        segmented = self.analyze(4, **kwargs)

        self.assertEqual(segmented.shape, single.shape)
        np.testing.assert_array_equal(segmented, single)

    def test_every_frame(self):
        self.assert_segments_match_single()

    def test_per_second(self):
        self.assert_segments_match_single(per_second=True)


@unittest.skipUnless(find_cm_analyze(), "cm_analyze not available")
class TestAnalyzeCmAnalyze(unittest.TestCase):
    def test_matches_own_peak_and_avg(self):
        self.assertTrue(shutil.which("ffmpeg") and shutil.which(
            "ffprobe"), "FFmpeg not installed")

        # Padded, so cm_analyze's MaxFALL must be diluted like ours
        path = os.path.join(DATA, "pad_needed.mkv")
        own, own_metadata = analyze_video(path)
        cm, cm_metadata = analyze_video(path, cm_analyze=find_cm_analyze())
        own, cm = np.array(own), np.array(cm)

        self.assertEqual(cm_metadata, {
                         **own_metadata, "Peak/Avg": "cm_analyze -b"})
        np.testing.assert_allclose(cm[:, 1:3], own[:, 1:3], rtol=1e-3)
        np.testing.assert_array_equal(cm[:, [0, *range(3, 8)]],
                                      own[:, [0, *range(3, 8)]])


if __name__ == "__main__":
    unittest.main()
