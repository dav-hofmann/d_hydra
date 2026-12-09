import numpy as np
from numba import njit

from analyze.gamut import D65, GAMUT_709, GAMUT_P3, GAMUT_2020
from analyze.pq import pq_eotf
from analyze.yuv import Y_COEFF, yuv_to_rgb_row


# --- Core color science constants ---
Y_R, Y_G, Y_B = Y_COEFF.astype(np.float32)
WX, WY = D65


def rgb_to_xyz_matrix(primaries, white=D65):
    """Build the linear RGB to XYZ matrix from xy primaries and white point"""
    xyz = np.array([[x / y, 1.0, (1 - x - y) / y] for x, y in primaries]).T
    w = np.array([white[0] / white[1], 1.0,
                 (1 - white[0] - white[1]) / white[1]])
    return xyz * np.linalg.solve(xyz, w)


M_2020_to_XYZ = rgb_to_xyz_matrix(GAMUT_2020)

# A color lies inside a gamut's xy triangle iff all its components are >= 0 in that RGB space
M_2020_to_709 = np.linalg.inv(rgb_to_xyz_matrix(GAMUT_709)) @ M_2020_to_XYZ
M_2020_to_P3 = np.linalg.inv(rgb_to_xyz_matrix(GAMUT_P3)) @ M_2020_to_XYZ

# Peak brightness is the brightest average over a grid of BLOCK x BLOCK pixels (anchored at the top-left),
# as done by Dolby's cm_analyze, so isolated pixels (e.g. chroma subsampling artifacts) don't dominate
BLOCK = 8

# Nits for every 16-bit PQ code value
PQ_LUT_NITS = (pq_eotf(np.arange(65536) / 65535.0)
               * 10000.0).astype(np.float32)


@njit(nogil=True, cache=True)
def in_gamut(r, g, b, m_from_2020):
    """Check whether a Rec.2020 linear RGB color lies inside the target gamut"""
    for i in range(3):
        if m_from_2020[i, 0] * r + m_from_2020[i, 1] * g + m_from_2020[i, 2] * b < 0:
            return False
    return True


@njit(nogil=True, cache=True)
def ray_exit(dx, dy, tri):
    """Scale t at which the ray D65 + t * (dx, dy) leaves the xy triangle"""
    # D65 lies inside the convex triangle, so the exit is the nearest edge line crossed ahead
    t_min = np.inf
    for i in range(3):
        ax, ay = tri[i, 0], tri[i, 1]
        ex, ey = tri[(i + 1) % 3, 0] - ax, tri[(i + 1) % 3, 1] - ay
        denom = dx * ey - dy * ex
        if denom != 0:
            t = ((ax - WX) * ey - (ay - WY) * ex) / denom
            if 0 < t < t_min:
                t_min = t
    return t_min


@njit(nogil=True, cache=True)
def d65_offset(r, g, b):
    """xy offset of a Rec.2020 linear RGB color from D65"""
    X = M_2020_to_XYZ[0, 0] * r + M_2020_to_XYZ[0, 1] * \
        g + M_2020_to_XYZ[0, 2] * b
    Y = M_2020_to_XYZ[1, 0] * r + M_2020_to_XYZ[1, 1] * \
        g + M_2020_to_XYZ[1, 2] * b
    Z = M_2020_to_XYZ[2, 0] * r + M_2020_to_XYZ[2, 1] * \
        g + M_2020_to_XYZ[2, 2] * b
    s = X + Y + Z

    return X / s - WX, Y / s - WY


@njit(nogil=True, cache=True)
def beyond_709(dx, dy, t2020):
    """Position of a color on its D65 ray between the Rec.709 (0) and Rec.2020 (1) boundaries"""
    # The color itself sits at t = 1
    t709 = ray_exit(dx, dy, GAMUT_709)

    # Clamped because the RGB-based gamut test and the xy geometry can disagree by rounding at the edges
    return min(1.0, max(0.0, (1.0 - t709) / (t2020 - t709)))


# --- Core analysis logic ---
@njit(nogil=True, cache=True)
def analyze_row(g_row, b_row, r_row, blocks, acc):
    """Add one row of 16-bit G, B, R code values to the per-block brightness sums of the current block row,
    and to acc = [peak, nits_sum, beyond_sum, dist_sum, c709, cp3, c2020]"""
    nits_sum = 0.0
    beyond_sum = 0.0
    dist_sum = 0.0
    c709 = cp3 = c2020 = 0

    for x in range(g_row.shape[0]):
        # PQ conversion via lookup table
        g = PQ_LUT_NITS[g_row[x]]
        b = PQ_LUT_NITS[b_row[x]]
        r = PQ_LUT_NITS[r_row[x]]

        # Brightness as max(R, G, B) per CTA-861.3 MaxCLL/MaxFALL
        max_rgb = max(r, g, b)
        blocks[x // BLOCK] += max_rgb
        nits_sum += max_rgb

        # Gamut (pixels below 1 nit luminance count as Rec.709 and at D65)
        nits = Y_R * r + Y_G * g + Y_B * b
        if nits < 1.0:
            c709 += 1
            continue

        # The color itself sits at t = 1, gray has no direction and never exits (t = inf)
        dx, dy = d65_offset(r, g, b)
        t2020 = ray_exit(dx, dy, GAMUT_2020)
        dist_sum += min(1.0, 1.0 / t2020)

        if in_gamut(r, g, b, M_2020_to_709):
            c709 += 1
        else:
            beyond_sum += beyond_709(dx, dy, t2020)
            if in_gamut(r, g, b, M_2020_to_P3):
                cp3 += 1
            else:
                c2020 += 1

    acc[1] += nits_sum
    acc[2] += beyond_sum
    acc[3] += dist_sum
    acc[4] += c709
    acc[5] += cp3
    acc[6] += c2020


@njit(nogil=True, cache=True)
def add_row(g_row, b_row, r_row, y, height, blocks, acc):
    """analyze_row, folding each completed block row into the peak"""
    analyze_row(g_row, b_row, r_row, blocks, acc)

    # Edge blocks may be partial and are averaged over the pixels they have
    if y % BLOCK == BLOCK - 1 or y == height - 1:
        rows = y % BLOCK + 1
        width = g_row.shape[0]
        for i in range(blocks.shape[0]):
            cols = min(BLOCK, width - i * BLOCK)
            acc[0] = max(acc[0], blocks[i] / (rows * cols))
            blocks[i] = 0.0


@njit(nogil=True, cache=True)
def summarize(acc, total_px):
    peak, nits_sum, beyond_sum, dist_sum, c709, cp3, c2020 = acc
    c_out = cp3 + c2020
    beyond = beyond_sum / c_out if c_out else 0.0

    return peak, nits_sum / total_px, c709 / total_px, cp3 / total_px, c2020 / total_px, beyond, dist_sum / total_px


@njit(nogil=True, cache=True)
def analyze_frame(planes):
    """Return (peak, avg, r709, rp3, r2020, beyond709, d65_dist) for 16-bit gbrp planes of shape (3, H, W)

    beyond709 is the mean beyond_709 of all pixels outside Rec.709 (0 if there are none)
    d65_dist is the mean position of all pixels on their D65 ray between D65 (0) and the Rec.2020 boundary (1)
    """
    _, height, width = planes.shape

    blocks = np.zeros((width + BLOCK - 1) // BLOCK)
    acc = np.zeros(7)
    for y in range(height):
        add_row(planes[0, y], planes[1, y],
                planes[2, y], y, height, blocks, acc)

    return summarize(acc, height * width)


@njit(nogil=True, cache=True)
def analyze_yuv(y_plane, u_plane, v_plane, taps_y, taps_x):
    """analyze_frame for limited-range 10-bit 4:2:0 BT.2020 NCL planes"""
    height, width = y_plane.shape

    # Rows are converted into a cache-resident buffer, so full-frame RGB planes are never written out
    row = np.empty((3, width), dtype=np.uint16)
    chroma_row = np.empty((2, u_plane.shape[1]))
    blocks = np.zeros((width + BLOCK - 1) // BLOCK)
    acc = np.zeros(7)
    for y in range(height):
        yuv_to_rgb_row(y_plane, u_plane, v_plane, y,
                       taps_y, taps_x, row, chroma_row)
        add_row(row[0], row[1], row[2], y, height, blocks, acc)

    return summarize(acc, height * width)
