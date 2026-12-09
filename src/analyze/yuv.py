import numpy as np
from numba import njit


# Rec.2020 luminance coefficients
Y_COEFF = np.array([0.262700, 0.677998, 0.059302])
KR, KG, KB = Y_COEFF.tolist()

# Chroma sample position relative to the top-left luma sample of its 2x2 block, in luma pixels (x, y)
CHROMA_SITING = {'left': (0.0, 0.5), 'center': (0.5, 0.5), 'topleft': (0.0, 0.0),
                 'top': (0.5, 0.0), 'bottomleft': (0.0, 1.0), 'bottom': (0.5, 1.0)}


def spline36(x):
    """Spline36 interpolation kernel, which matches the chroma upsampling of Dolby's cm_analyze most closely"""
    x = abs(x)
    if x < 1:
        return ((13 / 11 * x - 453 / 209) * x - 3 / 209) * x + 1
    if x < 2:
        x -= 1
        return ((-6 / 11 * x + 270 / 209) * x - 156 / 209) * x
    if x < 3:
        x -= 2
        return ((1 / 11 * x - 45 / 209) * x + 26 / 209) * x
    return 0.0


CHROMA_TAPS = 6


def chroma_taps(n, offset):
    """Spline36 chroma sample indices and weights, each of shape (n, CHROMA_TAPS), for each of n luma positions

    Also returns, per position, the index of the co-sited chroma sample, or -1 where filtering is needed
    """
    pos = (np.arange(n) - offset) / 2
    center = np.floor(pos).astype(np.int64)
    first = center - CHROMA_TAPS // 2 + 1
    indices = first[:, None] + np.arange(CHROMA_TAPS)
    weights = np.vectorize(spline36)(indices - pos[:, None])
    weights /= weights.sum(axis=1, keepdims=True)

    # Clamping to the edges repeats the border samples
    last = (n + 1) // 2 - 1
    direct = np.where(pos == center, np.clip(center, 0, last), -1)
    return np.clip(indices, 0, last), weights, direct


@njit(nogil=True, cache=True)
def interpolate(samples, indices, weights):
    acc = 0.0
    for k in range(indices.shape[0]):
        acc += weights[k] * samples[indices[k]]
    return acc


@njit(nogil=True, cache=True)
def yuv_to_rgb_row(y_plane, u_plane, v_plane, y, taps_y, taps_x, out, chroma_row):
    """Convert row y of limited-range 10-bit 4:2:0 BT.2020 NCL planes into 16-bit G, B, R rows of out (3, W)

    chroma_row is scratch space of shape (2, chroma width)
    """
    width = y_plane.shape[1]
    idx_y, w_y, direct_y = taps_y[0][y], taps_y[1][y], taps_y[2][y]
    idx_x, w_x, direct_x = taps_x

    # Vertical pass at chroma width, then horizontal pass per luma pixel.
    # Co-sited positions take their sample directly, which is what the filter yields there.
    if direct_y >= 0:
        for cx in range(chroma_row.shape[1]):
            chroma_row[0, cx] = u_plane[direct_y, cx]
            chroma_row[1, cx] = v_plane[direct_y, cx]
    else:
        for cx in range(chroma_row.shape[1]):
            cu = cv = 0.0
            for k in range(idx_y.shape[0]):
                cu += w_y[k] * u_plane[idx_y[k], cx]
                cv += w_y[k] * v_plane[idx_y[k], cx]
            chroma_row[0, cx] = cu
            chroma_row[1, cx] = cv

    for x in range(width):
        luma = (y_plane[y, x] - 64) / 876.0
        cx = direct_x[x]
        if cx >= 0:
            cb = (chroma_row[0, cx] - 512) / 896.0
            cr = (chroma_row[1, cx] - 512) / 896.0
        else:
            cb = (interpolate(chroma_row[0], idx_x[x], w_x[x]) - 512) / 896.0
            cr = (interpolate(chroma_row[1], idx_x[x], w_x[x]) - 512) / 896.0

        r = luma + 2 * (1 - KR) * cr
        b = luma + 2 * (1 - KB) * cb
        g = (luma - KR * r - KB * b) / KG

        out[0, x] = int(min(max(g, 0.0), 1.0) * 65535 + 0.5)
        out[1, x] = int(min(max(b, 0.0), 1.0) * 65535 + 0.5)
        out[2, x] = int(min(max(r, 0.0), 1.0) * 65535 + 0.5)


@njit(nogil=True, cache=True)
def yuv_to_rgb(y_plane, u_plane, v_plane, taps_y, taps_x, out):
    """Convert limited-range 10-bit 4:2:0 BT.2020 NCL planes into 16-bit gbrp planes"""
    chroma_row = np.empty((2, u_plane.shape[1]))
    for y in range(y_plane.shape[0]):
        yuv_to_rgb_row(y_plane, u_plane, v_plane, y, taps_y,
                       taps_x, out[:, y], chroma_row)

    return out
