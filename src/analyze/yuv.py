import numpy as np
from numba import njit


# Rec.2020 luminance coefficients
Y_COEFF = np.array([0.262700, 0.677998, 0.059302])
KR, KG, KB = Y_COEFF.tolist()

# Chroma sample position relative to the top-left luma sample of its 2x2 block, in luma pixels (x, y)
CHROMA_SITING = {'left': (0.0, 0.5), 'center': (0.5, 0.5), 'topleft': (0.0, 0.0),
                 'top': (0.5, 0.0), 'bottomleft': (0.0, 1.0), 'bottom': (0.5, 1.0)}


def chroma_taps(n, offset):
    """Bilinear chroma sample indices (i0, i1) and weight of i1 for each of n luma positions"""
    pos = (np.arange(n) - offset) / 2
    i0 = np.floor(pos)
    weight = pos - i0
    last = (n + 1) // 2 - 1
    return np.clip(i0, 0, last).astype(np.int64), np.clip(i0 + 1, 0, last).astype(np.int64), weight


@njit(nogil=True, cache=True)
def bilinear(plane, y0, y1, wy, x0, x1, wx):
    # Float conversion first, as differences of unsigned samples would wrap around
    a, b = float(plane[y0, x0]), float(plane[y0, x1])
    c, d = float(plane[y1, x0]), float(plane[y1, x1])
    top = a + wx * (b - a)
    bottom = c + wx * (d - c)
    return top + wy * (bottom - top)


@njit(nogil=True, cache=True)
def yuv_to_rgb_row(y_plane, u_plane, v_plane, y, taps_y, taps_x, out):
    """Convert row y of limited-range 10-bit 4:2:0 BT.2020 NCL planes into 16-bit G, B, R rows of out (3, W)"""
    width = y_plane.shape[1]
    y0s, y1s, wys = taps_y
    x0s, x1s, wxs = taps_x
    y0, y1, wy = y0s[y], y1s[y], wys[y]

    for x in range(width):
        x0, x1, wx = x0s[x], x1s[x], wxs[x]
        luma = (y_plane[y, x] - 64) / 876.0
        cb = (bilinear(u_plane, y0, y1, wy, x0, x1, wx) - 512) / 896.0
        cr = (bilinear(v_plane, y0, y1, wy, x0, x1, wx) - 512) / 896.0

        r = luma + 2 * (1 - KR) * cr
        b = luma + 2 * (1 - KB) * cb
        g = (luma - KR * r - KB * b) / KG

        out[0, x] = int(min(max(g, 0.0), 1.0) * 65535 + 0.5)
        out[1, x] = int(min(max(b, 0.0), 1.0) * 65535 + 0.5)
        out[2, x] = int(min(max(r, 0.0), 1.0) * 65535 + 0.5)


@njit(nogil=True, cache=True)
def yuv_to_rgb(y_plane, u_plane, v_plane, taps_y, taps_x, out):
    """Convert limited-range 10-bit 4:2:0 BT.2020 NCL planes into 16-bit gbrp planes"""
    for y in range(y_plane.shape[0]):
        yuv_to_rgb_row(y_plane, u_plane, v_plane, y, taps_y, taps_x, out[:, y])

    return out
