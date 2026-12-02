from analyze import GAMUT_709, GAMUT_P3, M_2020_to_XYZ, Y_COEFF, analyze_frame, analyze_video, pq_eotf
import os
import shutil
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


VIDEO = os.path.join(ROOT, "Jolt.mkv")
REFERENCE = os.path.join(ROOT, "tests", "data", "jolt.analysis.csv")


def reference_is_in_gamut(xy, vertices):
    a, b, c = vertices
    v0, v1, v2 = c - a, b - a, xy - a
    inv_denom = 1.0 / (np.dot(v0, v0) * np.dot(v1, v1) -
                       np.dot(v0, v1) * np.dot(v0, v1))
    u = (np.dot(v1, v1) * np.sum(v2 * v0, axis=1) -
         np.dot(v0, v1) * np.sum(v2 * v1, axis=1)) * inv_denom
    v = (np.dot(v0, v0) * np.sum(v2 * v1, axis=1) -
         np.dot(v0, v1) * np.sum(v2 * v0, axis=1)) * inv_denom
    return (u >= 0) & (v >= 0) & (u + v <= 1)


def reference_analyze_frame(planes):
    """Original (pre-optimization) per-frame analysis"""
    rgb = np.stack([planes[2], planes[0], planes[1]],
                   axis=-1).astype(np.float32) / 1023.0
    lin_rgb = pq_eotf(rgb)

    nits_map = np.dot(lin_rgb, Y_COEFF) * 10000.0
    total_px = nits_map.size

    bright_lin = lin_rgb[nits_map >= 1.0]
    xyz = bright_lin @ M_2020_to_XYZ.T
    s = np.sum(xyz, axis=1, keepdims=True)
    s[s == 0] = 1e-6
    xy = xyz[:, :2] / s

    in_709 = reference_is_in_gamut(xy, GAMUT_709)
    in_p3 = reference_is_in_gamut(xy, GAMUT_P3)
    c709 = np.sum(in_709) + (total_px - len(bright_lin))
    cp3 = np.sum(in_p3 & ~in_709)
    c2020 = len(bright_lin) - np.sum(in_p3)

    return np.max(nits_map), np.mean(nits_map), c709 / total_px, cp3 / total_px, c2020 / total_px


class TestAnalyzeFrame(unittest.TestCase):
    def test_random_pixels_match_reference_implementation(self):
        rng = np.random.default_rng(0)
        planes = rng.integers(0, 1024, (3, 1000, 1000), dtype=np.uint16)

        peak, avg, *ratios = analyze_frame(planes)
        e_peak, e_avg, *e_ratios = reference_analyze_frame(planes)

        np.testing.assert_allclose(peak, e_peak, rtol=1e-4)
        np.testing.assert_allclose(avg, e_avg, rtol=1e-4)
        # Tolerates ~10 of 1M pixels flipping gamut classification at triangle edges
        np.testing.assert_allclose(ratios, e_ratios, atol=1e-5)
        np.testing.assert_allclose(sum(ratios), 1.0, atol=1e-9)


class TestAnalyzeJolt(unittest.TestCase):
    def test_every_frame_matches_reference(self):
        self.assertTrue(os.path.isfile(VIDEO), "Jolt.mkv not present")
        self.assertTrue(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg not installed")

        expected = np.genfromtxt(REFERENCE, delimiter=",", skip_header=1)

        actual = np.array(analyze_video(VIDEO))

        self.assertEqual(actual.shape, expected.shape)
        t, peak, avg, ratios = actual[:, 0], actual[:,
                                                    1], actual[:, 2], actual[:, 3:]
        e_t, e_peak, e_avg, e_ratios = expected[:,
                                                0], expected[:, 1], expected[:, 2], expected[:, 3:]

        np.testing.assert_allclose(t, e_t, atol=1e-9)
        # Jolt.mkv is 24 fps and 24.671s long, so the last frame should end at the end of the video
        self.assertAlmostEqual(t[-1] + 1 / 24, 24.671, delta=0.01)
        np.testing.assert_allclose(peak, e_peak, rtol=1e-4)
        np.testing.assert_allclose(avg, e_avg, rtol=1e-4)
        # Tolerates ~800 of 8.3M pixels flipping gamut classification at triangle edges
        np.testing.assert_allclose(ratios, e_ratios, atol=1e-4)
        np.testing.assert_allclose(ratios.sum(axis=1), 1.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
