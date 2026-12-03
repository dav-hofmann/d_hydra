import sys
import os
import re
import subprocess
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import numpy as np
import psutil
from numba import njit

from i18n import _
from pq import pq_eotf
from yuv import CHROMA_SITING, Y_COEFF, chroma_taps, yuv_to_rgb


# --- Core color science constants ---
Y_R, Y_G, Y_B = Y_COEFF.astype(np.float32)

# Gamut primaries (CIE xy)
GAMUT_709 = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
GAMUT_P3 = np.array([[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]])
GAMUT_2020 = np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]])
D65 = (0.3127, 0.3290)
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
def analyze_frame(planes):
    """Return (peak, avg, r709, rp3, r2020, beyond709, d65_dist) for 16-bit gbrp planes of shape (3, H, W)

    beyond709 is the mean beyond_709 of all pixels outside Rec.709 (0 if there are none)
    d65_dist is the mean position of all pixels on their D65 ray between D65 (0) and the Rec.2020 boundary (1)
    """
    _, height, width = planes.shape
    total_px = height * width

    peak = np.float32(0.0)
    nits_sum = 0.0
    beyond_sum = 0.0
    dist_sum = 0.0
    c709 = cp3 = c2020 = 0

    for y in range(height):
        for x in range(width):
            # PQ conversion via lookup table (gbrp plane order: G, B, R)
            g = PQ_LUT_NITS[planes[0, y, x]]
            b = PQ_LUT_NITS[planes[1, y, x]]
            r = PQ_LUT_NITS[planes[2, y, x]]

            # Brightness as max(R, G, B) per CTA-861.3 MaxCLL/MaxFALL
            max_rgb = max(r, g, b)
            peak = max(peak, max_rgb)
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

    c_out = cp3 + c2020
    beyond = beyond_sum / c_out if c_out else 0.0

    return float(peak), nits_sum / total_px, c709 / total_px, cp3 / total_px, c2020 / total_px, beyond, dist_sum / total_px


def pick_worker_count(width, height):
    """Number of frames to analyze concurrently, bounded by available RAM and CPU count"""
    RAM_BUDGET_FRACTION = 0.75

    # Each in-flight frame holds its raw 10-bit 4:2:0 buffer and the converted 16-bit RGB planes
    frame_cost = width * height * (3 + 6)
    budget = psutil.virtual_memory().available * RAM_BUDGET_FRACTION

    return max(1, min(os.cpu_count() or 1, int(budget // frame_cost)))


def detect_crop(v_path, width, height, duration, startupinfo, env):
    """Return the active picture area (w, h, x, y) excluding letterboxes, or None if there are none"""
    SAMPLES = 64

    # Each sample seeks to and decodes a single keyframe, so cost doesn't grow with video length.
    # skip=0 because cropdetect ignores the first 2 frames by default.
    # limit is given as a fraction so it scales with bit depth (24/255, ffmpeg's 8-bit default).
    # round=2 keeps the crop aligned to 4:2:0 chroma.
    def sample(t):
        cmd = ['ffmpeg', '-hide_banner', '-ss', str(t), '-skip_frame', 'nokey', '-i', v_path, '-frames:v', '1',
               '-vf', 'cropdetect=limit=0.094:round=2:skip=0', '-an', '-f', 'null', '-']
        stderr = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, startupinfo=startupinfo, env=env).stderr
        return re.findall(r'crop=(-?\d+):(-?\d+):(-?\d+):(-?\d+)', stderr)

    times = [(i + 0.5) * duration / SAMPLES for i in range(SAMPLES)]
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        boxes = [tuple(map(int, m))
                 for matches in pool.map(sample, times) for m in matches]

    # Union of all boxes, so dark scenes can't over-crop (fully black frames report non-positive sizes)
    boxes = [(w, h, x, y) for w, h, x, y in boxes if w > 0 and h > 0]
    if not boxes:
        return None

    x1 = min(x for _, _, x, _ in boxes)
    y1 = min(y for _, _, _, y in boxes)
    x2 = max(x + w for w, _, x, _ in boxes)
    y2 = max(y + h for _, h, _, y in boxes)
    w, h = x2 - x1, y2 - y1
    if (w, h) == (width, height):
        return None

    return w, h, x1, y1


def pad_to_16_9(width, height):
    """Return the centered 16:9 padding (w, h, x, y) for the given size, or None if it already is 16:9"""
    if width * 9 > height * 16:
        w, h = width, -(-width * 9 // 16)
    elif width * 9 < height * 16:
        w, h = -(-height * 16 // 9), height
    else:
        return None

    return w, h, (w - width) // 2, (h - height) // 2


def describe_mastering_display(side_data_list):
    """Describe the mastering display metadata of a frame's side data, or None if there is none"""
    PRIMARIES_TOLERANCE = 0.005
    NAMED_GAMUTS = {"BT.709": GAMUT_709,
                    "Display P3": GAMUT_P3, "BT.2020": GAMUT_2020}
    UNKNOWN = "Color space unknown"

    mdm = next((d for d in side_data_list if d.get('side_data_type')
               == "Mastering display metadata"), None)
    if mdm is None or 'min_luminance' not in mdm:
        return None

    def value(key):
        return float(Fraction(mdm[key]))

    text = "min: {:.4f} cd/m2, max: {:g} cd/m2".format(
        value('min_luminance'), value('max_luminance'))
    if 'red_x' not in mdm:
        return f"{text} - {UNKNOWN}"

    primaries = np.array([[value(f"{c}_x"), value(f"{c}_y")]
                         for c in ("red", "green", "blue")])
    white = np.array([value('white_point_x'), value('white_point_y')])
    name = next((n for n, gamut in NAMED_GAMUTS.items()
                 if np.allclose(primaries, gamut, atol=PRIMARIES_TOLERANCE)
                 and np.allclose(white, D65, atol=PRIMARIES_TOLERANCE)),
                UNKNOWN)

    return f"{text} - {name}"


def analyze_video(v_path, per_second=False, autocrop=False):
    """Return rows of [time, peak, avg, r709, rp3, r2020, beyond709, d65_dist] per sampled frame,
    and a dict of descriptive video metadata"""
    # Hide console window on Windows (STARTUPINFO only exists there)
    startupinfo = None
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    # PyInstaller points LD_LIBRARY_PATH at its bundled libs, which breaks system ffmpeg/ffprobe
    env = None
    if getattr(sys, 'frozen', False) and 'LD_LIBRARY_PATH' in os.environ:
        env = os.environ.copy()
        orig = env.pop('LD_LIBRARY_PATH_ORIG', None)
        if orig is None:
            env.pop('LD_LIBRARY_PATH')
        else:
            env['LD_LIBRARY_PATH'] = orig

    # Get duration, resolution, frame rate, chroma siting and the first frame's HDR metadata
    probe_cmd = ['ffprobe', '-v', '0', '-select_streams', 'v:0', '-read_intervals', '%+#1',
                 '-show_entries', 'stream=width,height,avg_frame_rate,chroma_location:format=duration:frame_side_data',
                 '-of', 'json', v_path]
    probe = json.loads(subprocess.check_output(
        probe_cmd, startupinfo=startupinfo, env=env))
    total_duration = float(probe['format']['duration'])
    stream = probe['streams'][0]
    width, height = stream['width'], stream['height']
    frame_rate = Fraction(stream['avg_frame_rate'])
    # 'left' is the 4:2:0 default when unspecified
    siting_x, siting_y = CHROMA_SITING.get(
        stream.get('chroma_location'), CHROMA_SITING['left'])

    # Letterboxes are either cropped (opt-in) or the frame is padded to 16:9 for the spec's full-frame MaxFALL
    crop = pad = None
    if autocrop:
        crop = detect_crop(v_path, width, height,
                           total_duration, startupinfo, env)
    else:
        pad = pad_to_16_9(width, height)

    metadata = {"Resolution": f"{width}x{height}"}
    if crop:
        crop_w, crop_h, crop_x, crop_y = crop
        metadata["Crop"] = (f"B={height - crop_h - crop_y}, T={crop_y}, "
                            f"R={width - crop_w - crop_x}, L={crop_x}")
    elif autocrop:
        metadata["Crop"] = "none"
    if pad:
        metadata["Padded to 16:9"] = "{}x{}".format(*pad[:2])
    first_frame = next(iter(probe.get('frames', [])), {})
    metadata["Mastering Display"] = describe_mastering_display(
        first_frame.get('side_data_list', [])) or "Color space unknown"

    # Build FFmpeg command
    # Raw YUV is converted to RGB by yuv_to_rgb, as swscale's limited-range conversion reads ~2% low in nits.
    # The conversion always assumes HDR10 (BT.2020 NCL, limited range) in case of missing/incorrect stream tags.
    filters = []
    if per_second:
        filters.append("fps=1")
    if crop:
        filters.append("crop={}:{}:{}:{}".format(*crop))
        width, height = crop[:2]

    cmd = ['ffmpeg', '-hwaccel', 'auto', '-i', v_path, *(['-vf', ','.join(filters)] if filters else []),
           '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1']

    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    luma_px, chroma_px = width * height, chroma_w * chroma_h
    frame_bytes = (luma_px + 2 * chroma_px) * 2
    taps_y = chroma_taps(height, siting_y)
    taps_x = chroma_taps(width, siting_x)

    # Letterboxes are black (0 nits, counted as Rec.709), so they're accounted for without processing them
    picture_fraction = luma_px / (pad[0] * pad[1]) if pad else 1.0

    def analyze(data):
        raw = np.frombuffer(data, dtype=np.uint16)
        planes = yuv_to_rgb(raw[:luma_px].reshape(height, width),
                            raw[luma_px:luma_px +
                                chroma_px].reshape(chroma_h, chroma_w),
                            raw[luma_px +
                                chroma_px:].reshape(chroma_h, chroma_w),
                            taps_y, taps_x, np.empty((3, height, width), dtype=np.uint16))
        peak, avg, r709, rp3, r2020, beyond, dist = analyze_frame(planes)
        return (peak, avg * picture_fraction, 1 - (1 - r709) * picture_fraction,
                rp3 * picture_fraction, r2020 * picture_fraction, beyond, dist * picture_fraction)

    results = []
    t_step = 1.0 if per_second else float(1 / frame_rate)

    max_in_flight = pick_worker_count(width, height)
    print("Threads: " + str(max_in_flight))

    print(_("\n>>> Starting analysis: {}").format(os.path.basename(v_path)))
    print(_("    Mode: native {}x{}").format(width, height))
    if crop:
        print(_("    Cropped letterboxes: {}x{} at ({}, {})").format(*crop))
    if pad:
        print(_("    Padded to 16:9: {}x{}").format(*pad[:2]))
    print("-" * 60)

    def collect(future):
        peak, *rest = future.result()
        time = len(results) * t_step
        results.append([time, peak, *rest])

        # Progress bar
        progress = time / total_duration * 100
        sys.stdout.write(_("\rProgress: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits")
                         .format(progress=progress, time=time, peak=peak))
        sys.stdout.flush()

    # Frames are analyzed in worker threads (the numba kernel releases the GIL) while the next ones are read.
    # In-flight frames are bounded by available RAM because each one holds its buffers.
    pending = deque()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, startupinfo=startupinfo, env=env) as proc, \
            ThreadPoolExecutor(max_workers=max_in_flight) as pool:
        while True:
            data = proc.stdout.read(frame_bytes)
            if not data:
                break

            pending.append(pool.submit(analyze, data))

            if len(pending) >= max_in_flight:
                collect(pending.popleft())

        while pending:
            collect(pending.popleft())

    return results, metadata
