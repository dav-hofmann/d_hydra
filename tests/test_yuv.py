from analyze.yuv import Y_COEFF, chroma_taps, yuv_to_rgb
import unittest

import numpy as np


class TestYuvToRgb(unittest.TestCase):
    def test_matches_exact_conversion(self):
        rng = np.random.default_rng(0)
        height, width = 8, 12
        y_plane = rng.integers(64, 941, (height, width)).astype(np.uint16)

        # Uniform chroma, so the result doesn't depend on chroma interpolation
        for u, v in [(512, 512), (300, 700), (960, 64), (64, 960)]:
            u_plane = np.full((height // 2, width // 2), u, dtype=np.uint16)
            v_plane = np.full((height // 2, width // 2), v, dtype=np.uint16)
            out = yuv_to_rgb(y_plane, u_plane, v_plane, chroma_taps(height, 0.5), chroma_taps(width, 0.0),
                             np.empty((3, height, width), dtype=np.uint16))

            kr, kg, kb = Y_COEFF
            luma = (y_plane - 64) / 876
            r = luma + 2 * (1 - kr) * (v - 512) / 896
            b = luma + 2 * (1 - kb) * (u - 512) / 896
            g = (luma - kr * r - kb * b) / kg
            expected = np.clip(np.stack([g, b, r]), 0, 1) * 65535

            np.testing.assert_allclose(out, expected, atol=0.5 + 1e-6)

    def test_interpolates_chroma(self):
        # Decreasing chroma, so differences between neighbors are negative
        u_plane = np.array([[600, 400]], dtype=np.uint16)
        v_plane = np.array([[512, 512]], dtype=np.uint16)
        y_plane = np.full((2, 4), 500, dtype=np.uint16)
        out = yuv_to_rgb(y_plane, u_plane, v_plane, chroma_taps(2, 0.0), chroma_taps(4, 0.0),
                         np.empty((3, 2, 4), dtype=np.uint16))

        kr, kg, kb = Y_COEFF
        cb = (np.array([600, 500, 400, 400]) - 512) / 896
        luma = (500 - 64) / 876
        b = luma + 2 * (1 - kb) * cb
        g = (luma - kr * luma - kb * b) / kg
        np.testing.assert_allclose(out[1, 0], b * 65535, atol=0.5 + 1e-6)
        np.testing.assert_allclose(out[0, 0], g * 65535, atol=0.5 + 1e-6)

    def test_chroma_taps(self):
        # 'left': co-sited horizontally, so odd columns average two neighbors
        i0, i1, w = chroma_taps(4, 0.0)
        np.testing.assert_array_equal(i0, [0, 0, 1, 1])
        np.testing.assert_array_equal(i1, [1, 1, 1, 1])
        np.testing.assert_allclose(w, [0, 0.5, 0, 0.5])

        # Vertically centered: 3:1 weighting, clamped at the edges
        i0, i1, w = chroma_taps(4, 0.5)
        np.testing.assert_array_equal(i0, [0, 0, 0, 1])
        np.testing.assert_array_equal(i1, [0, 1, 1, 1])
        np.testing.assert_allclose(w, [0.75, 0.25, 0.75, 0.25])


if __name__ == "__main__":
    unittest.main()
