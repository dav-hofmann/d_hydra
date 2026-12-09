from analyze.analyze_frame import M_2020_to_XYZ, analyze_frame, analyze_yuv
from analyze.gamut import D65, GAMUT_709, GAMUT_P3, GAMUT_2020
from analyze.pq import pq_eotf
from analyze.yuv import Y_COEFF, chroma_taps, yuv_to_rgb
import unittest

import numpy as np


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

    # Peak as brightest 8x8 block average, including partial edge blocks
    max_rgb = np.max(lin_rgb, axis=-1).astype(np.float64) * 10000.0
    height, width = max_rgb.shape
    starts_y, starts_x = np.arange(0, height, 8), np.arange(0, width, 8)
    sums = np.add.reduceat(np.add.reduceat(
        max_rgb, starts_y, axis=0), starts_x, axis=1)
    counts = np.outer(np.diff(starts_y, append=height),
                      np.diff(starts_x, append=width))

    return np.max(sums / counts), np.mean(max_rgb), c709 / total_px, cp3 / total_px, c2020 / total_px, beyond, dist


class TestAnalyzeFrame(unittest.TestCase):
    def test_random_pixels_match_reference_implementation(self):
        rng = np.random.default_rng(0)
        # Not multiples of 8, so there are partial edge blocks
        planes = rng.integers(0, 65536, (3, 997, 1001), dtype=np.uint16)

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


class TestAnalyzeYuv(unittest.TestCase):
    def test_matches_converted_analysis(self):
        rng = np.random.default_rng(0)
        height, width = 101, 203
        y_plane = rng.integers(0, 1024, (height, width), dtype=np.uint16)
        u_plane, v_plane = rng.integers(
            0, 1024, (2, (height + 1) // 2, (width + 1) // 2), dtype=np.uint16)
        taps_y, taps_x = chroma_taps(height, 0.5), chroma_taps(width, 0.0)

        planes = yuv_to_rgb(y_plane, u_plane, v_plane, taps_y, taps_x,
                            np.empty((3, height, width), dtype=np.uint16))
        self.assertEqual(analyze_yuv(y_plane, u_plane, v_plane, taps_y, taps_x),
                         analyze_frame(planes))


if __name__ == "__main__":
    unittest.main()
