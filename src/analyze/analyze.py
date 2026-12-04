import sys
import os
import subprocess
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import chain
import numpy as np
import psutil
from numba import njit

from analyze.gamut import D65, GAMUT_709, GAMUT_P3, GAMUT_2020
from i18n.i18n import _
from analyze.media import describe_letterboxes, describe_mastering_display, detect_crop, pad_to_16_9, get_subprocess_options
from analyze.pq import pq_eotf
from analyze.yuv import CHROMA_SITING, Y_COEFF, chroma_taps, yuv_to_rgb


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


def analyze_video(v_path, per_second=False, autocrop=False):
    """Return rows of [time, peak, avg, r709, rp3, r2020, beyond709, d65_dist] per sampled frame,
    and a dict of descriptive video metadata"""
    startupinfo, env = get_subprocess_options()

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
        print(_(">>> Detecting possibly necessary crop..."))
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

    def ffmpeg_cmd(input_args=(), output_args=()):
        return ['ffmpeg', '-hide_banner', '-nostats', '-loglevel', 'level+info', '-hwaccel', 'auto', *input_args, '-i', v_path, *(['-vf', ','.join(filters)] if filters else []),
                *output_args, '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1']

    # The video is decoded as segments in parallel, as a single FFmpeg process is the bottleneck.
    # -ss before -i decodes from the preceding keyframe and discards frames up to the target, so segments don't overlap.
    MAX_SEGMENTS = 4
    total_frames = round(total_duration * (1 if per_second else frame_rate))
    segment_count = max(1, min(MAX_SEGMENTS, psutil.cpu_count(
        logical=False) or 1, total_frames))
    bounds = sorted({round(total_frames * i / segment_count)
                    for i in range(segment_count)})

    cmds = []
    for i, start in enumerate(bounds):
        input_args = output_args = ()
        if start:
            # Seeking half a frame early keeps timestamp rounding from dropping the segment's first frame
            start_time = start if per_second else (
                start - Fraction(1, 2)) / frame_rate
            input_args = ['-ss', f"{float(start_time):.6f}"]
        if i + 1 < len(bounds):
            output_args = ['-frames:v', str(bounds[i + 1] - start)]
        cmds.append(ffmpeg_cmd(input_args, output_args))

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

    t_step = 1.0 if per_second else float(1 / frame_rate)

    max_in_flight = pick_worker_count(width, height)
    # print("Number of threads: " + str(max_in_flight))

    print(_(">>> Starting analysis: {}").format(os.path.basename(v_path)))
    if crop or pad:
        print(_("    Native resolution: {}x{}").format(
            stream['width'], stream['height']))
    else:
        print(_("    Processing at native resolution ({}x{})").format(
            stream['width'], stream['height']))
    if crop:
        print(_("    Cropped letterboxes: {}x{} ({} removed)").format(
            *crop[:2], describe_letterboxes(crop, stream['width'], stream['height'])))
    if pad:
        pad_w, pad_h, pad_x, pad_y = pad
        print(_("    Padded to 16:9: {}x{} ({} added)").format(
            pad_w, pad_h, describe_letterboxes((width, height, pad_x, pad_y), pad_w, pad_h)))
    print("-" * 60)

    # In-flight frames are bounded by available RAM because each one holds its buffers.
    # Slots are freed on completion rather than collection, so one segment can't starve the others.
    slots = threading.Semaphore(max_in_flight)
    progress_lock = threading.Lock()
    done_count = 0

    # FFmpeg tags each log line with its level, so only warnings and errors are forwarded.
    # The hwaccel outcome is logged at info level. Lines are deduplicated across segments.
    FORWARDED_LEVELS = ('[warning]', '[error]', '[fatal]', '[panic]')
    HW_FALLBACK_MARKERS = ('Auto hwaccel disabled',
                           'hwaccel initialisation returned error')
    seen_logs = set()
    hw_fallback_logged = False

    def forward_log(stderr):
        nonlocal hw_fallback_logged
        for raw_line in stderr:
            line = raw_line.decode(errors='replace').rstrip()
            is_fallback = any(marker in line for marker in HW_FALLBACK_MARKERS)
            is_forwarded = any(level in line for level in FORWARDED_LEVELS)
            if not (is_fallback or is_forwarded):
                continue

            key = re.sub(r' @ 0x[0-9a-f]+', '', line)
            with progress_lock:
                if key in seen_logs:
                    continue
                seen_logs.add(key)

                if is_forwarded:
                    print(line, file=sys.stderr, flush=True)
                if is_fallback and not hw_fallback_logged:
                    hw_fallback_logged = True
                    print(_("    Falling back to software decoding"), flush=True)

    def on_done(future):
        nonlocal done_count
        slots.release()
        if future.exception():
            return

        # Progress bar
        with progress_lock:
            done_count += 1
            time = done_count * t_step
            progress = min(100.0, time / total_duration * 100)
            sys.stdout.write(_("\rProgress: [{progress:>5.1f}%] | Time: {time:>6.1f}s | Peak: {peak:>5.0f} nits")
                             .format(progress=progress, time=time, peak=future.result()[0]))
            sys.stdout.flush()

    def read_segment(cmd):
        futures = []
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, startupinfo=startupinfo, env=env) as proc:
            # stderr is drained concurrently so a full pipe can't block FFmpeg
            log_thread = threading.Thread(
                target=forward_log, args=(proc.stderr,))
            log_thread.start()

            while data := proc.stdout.read(frame_bytes):
                slots.acquire()
                future = pool.submit(analyze, data)
                future.add_done_callback(on_done)
                futures.append(future)

            log_thread.join()
        return futures

    # Frames are analyzed in worker threads (the numba kernel releases the GIL) while the next ones are read
    with ThreadPoolExecutor(max_workers=max_in_flight) as pool, ThreadPoolExecutor(max_workers=len(cmds)) as readers:
        segments = [f.result()
                    for f in [readers.submit(read_segment, cmd) for cmd in cmds]]

    results = [[i * t_step, *future.result()]
               for i, future in enumerate(chain.from_iterable(segments))]

    return results, metadata
