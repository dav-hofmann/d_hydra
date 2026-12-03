from analyze.analyze import M_2020_to_XYZ, analyze_frame, analyze_video
from analyze.gamut import D65, GAMUT_709, GAMUT_P3, GAMUT_2020
from analyze.pq import pq_eotf
from analyze.yuv import Y_COEFF
import os
import shutil
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")


VIDEO = os.path.join(ROOT, "Jolt.mkv")
REFERENCE = os.path.join(DATA, "jolt.analysis.csv")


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


def reference_ray_exit(d, vertices):
    """Scale t at which rays D65 + t * d leave the triangle, by brute-force edge intersection"""
    w = np.array(D65)
    t_exit = np.full(len(d), np.inf)
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        e = b - a
        denom = d[:, 0] * e[1] - d[:, 1] * e[0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = ((a - w)[0] * e[1] - (a - w)[1] * e[0]) / denom
            u = ((a - w)[0] * d[:, 1] - (a - w)[1] * d[:, 0]) / denom
        hit = (t > 0) & (u >= 0) & (u <= 1)
        t_exit = np.where(hit, np.minimum(t_exit, t), t_exit)
    return t_exit


def reference_analyze_frame(planes):
    """Original (pre-optimization) per-frame analysis"""
    rgb = np.stack([planes[2], planes[0], planes[1]],
                   axis=-1).astype(np.float32) / 65535.0
    lin_rgb = pq_eotf(rgb)

    nits_map = np.dot(lin_rgb, Y_COEFF) * 10000.0
    max_rgb_map = np.max(lin_rgb, axis=-1) * 10000.0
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

    d = xy[~in_709] - np.array(D65)
    t709, t2020 = reference_ray_exit(
        d, GAMUT_709), reference_ray_exit(d, GAMUT_2020)
    beyond = np.mean(np.clip((1 - t709) / (t2020 - t709), 0, 1)
                     ) if len(d) else 0.0

    d_all = xy - np.array(D65)
    dist = np.sum(np.minimum(
        1, 1 / reference_ray_exit(d_all, GAMUT_2020))) / total_px

    return np.max(max_rgb_map), np.mean(max_rgb_map), c709 / total_px, cp3 / total_px, c2020 / total_px, beyond, dist


class TestAnalyzeFrame(unittest.TestCase):
    def test_random_pixels_match_reference_implementation(self):
        rng = np.random.default_rng(0)
        planes = rng.integers(0, 65536, (3, 1000, 1000), dtype=np.uint16)

        peak, avg, *ratios, beyond, dist = analyze_frame(planes)
        e_peak, e_avg, *e_ratios, e_beyond, e_dist = reference_analyze_frame(
            planes)

        np.testing.assert_allclose(peak, e_peak, rtol=1e-4)
        np.testing.assert_allclose(avg, e_avg, rtol=1e-4)
        # Tolerates ~10 of 1M pixels flipping gamut classification at triangle edges
        np.testing.assert_allclose(ratios, e_ratios, atol=1e-5)
        np.testing.assert_allclose(sum(ratios), 1.0, atol=1e-9)
        # Looser than the ratios: edge pixels classified differently also change which pixels the mean is taken over
        np.testing.assert_allclose(beyond, e_beyond, atol=1e-4)
        np.testing.assert_allclose(dist, e_dist, atol=1e-4)

    def test_beyond_709_spans_rec709_to_rec2020_boundary(self):
        # Pure Rec.2020 primaries sit on the Rec.2020 boundary
        for c in range(3):
            planes = np.zeros((3, 4, 4), dtype=np.uint16)
            planes[c] = 65535
            *_, beyond, _ = analyze_frame(planes)
            self.assertAlmostEqual(beyond, 1.0, places=4)

        # Pixels inside Rec.709 don't contribute
        *_, beyond, _ = analyze_frame(
            np.full((3, 4, 4), 65535, dtype=np.uint16))
        self.assertEqual(beyond, 0.0)

    def test_d65_dist_spans_gray_to_rec2020_boundary(self):
        # Pure Rec.2020 primaries sit on the Rec.2020 boundary
        for c in range(3):
            planes = np.zeros((3, 4, 4), dtype=np.uint16)
            planes[c] = 65535
            *_, dist = analyze_frame(planes)
            self.assertAlmostEqual(dist, 1.0, places=4)

        # Gray sits at D65
        *_, dist = analyze_frame(np.full((3, 4, 4), 50000, dtype=np.uint16))
        self.assertAlmostEqual(dist, 0.0, places=4)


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
