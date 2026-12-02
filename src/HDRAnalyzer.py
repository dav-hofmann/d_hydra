import sys
import os
import csv
import subprocess
import argparse
import json
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import numpy as np
import psutil
from numba import njit

from i18n import _
from plot import plot_from_csv
from pq import pq_eotf


# --- Core color science constants ---
# Rec.2020 to XYZ conversion matrix
M_2020_to_XYZ = np.array([
    [0.636958, 0.144617, 0.168881],
    [0.262700, 0.677998, 0.059302],
    [0.049461, 0.028665, 1.092973]
])
# Rec.2020 luminance coefficients
Y_COEFF = np.array([0.262700, 0.677998, 0.059302])
Y_R, Y_G, Y_B = Y_COEFF.astype(np.float32)

# Gamut primaries (CIE xy)
GAMUT_709 = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
GAMUT_P3 = np.array([[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]])
D65 = (0.3127, 0.3290)


def rgb_to_xyz_matrix(primaries, white=D65):
    """Build the linear RGB to XYZ matrix from xy primaries and white point"""
    xyz = np.array([[x / y, 1.0, (1 - x - y) / y] for x, y in primaries]).T
    w = np.array([white[0] / white[1], 1.0,
                 (1 - white[0] - white[1]) / white[1]])
    return xyz * np.linalg.solve(xyz, w)


# A color lies inside a gamut's xy triangle iff all its components are >= 0 in that RGB space
M_2020_to_709 = (np.linalg.inv(rgb_to_xyz_matrix(GAMUT_709))
                 @ M_2020_to_XYZ).astype(np.float32)
M_2020_to_P3 = (np.linalg.inv(rgb_to_xyz_matrix(GAMUT_P3))
                @ M_2020_to_XYZ).astype(np.float32)

# Nits for every 10-bit PQ code value
PQ_LUT_NITS = (pq_eotf(np.arange(1024) / 1023.0) * 10000.0).astype(np.float32)


@njit(nogil=True, cache=True)
def in_gamut(r, g, b, m_from_2020):
    """Check whether a Rec.2020 linear RGB color lies inside the target gamut"""
    for i in range(3):
        if m_from_2020[i, 0] * r + m_from_2020[i, 1] * g + m_from_2020[i, 2] * b < 0:
            return False
    return True


# --- CLI ---
def parse_args():
    parser = argparse.ArgumentParser(description=_(
        "Analyze brightness, gamut and APL of HDR (PQ) videos."))
    parser.add_argument("--plot-only", action="store_true",
                        help=_("Treat input as an existing analysis CSV and only generate the chart"))
    parser.add_argument("--per-second", action="store_true",
                        help=_("Sample once per second instead of every frame (faster)"))
    parser.add_argument("input", help=_(
        "HDR video file, or CSV file with --plot-only"))

    args = parser.parse_args()
    if not os.path.isfile(args.input):
        parser.error(_("File not found: {}").format(args.input))
    if not args.plot_only and args.input.lower().endswith('.csv'):
        parser.error(
            _("A CSV file can only be used with --plot-only. Please provide a video file."))
    return args


# --- Core analysis logic ---
@njit(nogil=True, cache=True)
def analyze_frame(planes):
    """Return (peak, avg, r709, rp3, r2020) for 10-bit gbrp planes of shape (3, H, W)"""
    _, height, width = planes.shape
    total_px = height * width

    peak = np.float32(0.0)
    nits_sum = 0.0
    c709 = cp3 = c2020 = 0

    for y in range(height):
        for x in range(width):
            # PQ conversion via lookup table (gbrp plane order: G, B, R)
            g = PQ_LUT_NITS[planes[0, y, x]]
            b = PQ_LUT_NITS[planes[1, y, x]]
            r = PQ_LUT_NITS[planes[2, y, x]]

            # Brightness (full frame, denominator includes black bars)
            nits = Y_R * r + Y_G * g + Y_B * b
            peak = max(peak, nits)
            nits_sum += nits

            # Gamut (pixels below 1 nit count as Rec.709)
            if nits < 1.0 or in_gamut(r, g, b, M_2020_to_709):
                c709 += 1
            elif in_gamut(r, g, b, M_2020_to_P3):
                cp3 += 1
            else:
                c2020 += 1

    return float(peak), nits_sum / total_px, c709 / total_px, cp3 / total_px, c2020 / total_px


def pick_worker_count(width, height):
    """Number of frames to analyze concurrently, bounded by available RAM and CPU count"""
    RAM_BUDGET_FRACTION = 0.75

    # analyze_frame allocates no intermediates, so each in-flight frame only holds its raw buffer
    frame_cost = width * height * 3 * 2
    budget = psutil.virtual_memory().available * RAM_BUDGET_FRACTION

    return max(1, min(os.cpu_count() or 1, int(budget // frame_cost)))


def analyze_video(v_path, per_second=False):
    """Return rows of [time, peak, avg, r709, rp3, r2020] per sampled frame"""
    # Hide console window on Windows (STARTUPINFO only exists there)
    startupinfo = None
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    # Get duration, resolution and frame rate
    probe_cmd = ['ffprobe', '-v', '0', '-select_streams', 'v:0',
                 '-show_entries', 'stream=width,height,avg_frame_rate:format=duration', '-of', 'json', v_path]
    probe = json.loads(subprocess.check_output(
        probe_cmd, startupinfo=startupinfo))
    total_duration = float(probe['format']['duration'])
    stream = probe['streams'][0]
    width, height = stream['width'], stream['height']
    frame_rate = Fraction(stream['avg_frame_rate'])

    # Build FFmpeg command
    # Force HDR10 YUV->RGB conversion in case of missing/incorrect stream tags
    filters = ['scale=in_color_matrix=bt2020:in_range=limited']
    if per_second:
        filters.insert(0, "fps=1")

    cmd = ['ffmpeg', '-hwaccel', 'auto', '-i', v_path, '-vf', ','.join(filters),
           '-pix_fmt', 'gbrp10le', '-f', 'rawvideo', 'pipe:1']

    # 10bit buffer size
    frame_bytes = width * height * 3 * 2

    results = []
    t_step = 1.0 if per_second else float(1 / frame_rate)

    max_in_flight = pick_worker_count(width, height)
    print("Threads: " + str(max_in_flight))

    print(_("\n>>> Starting analysis: {}").format(os.path.basename(v_path)))
    print(_("    Mode: native {}x{}").format(width, height))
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
    # In-flight frames are bounded by available RAM because each one holds its raw buffer.
    pending = deque()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, startupinfo=startupinfo) as proc, \
            ThreadPoolExecutor(max_workers=max_in_flight) as pool:
        while True:
            data = proc.stdout.read(frame_bytes)
            if not data:
                break

            raw = np.frombuffer(data, dtype=np.uint16).reshape(
                (3, height, width))
            pending.append(pool.submit(analyze_frame, raw))

            if len(pending) >= max_in_flight:
                collect(pending.popleft())

        while pending:
            collect(pending.popleft())

    return results


def run_main():
    args = parse_args()

    if args.plot_only:
        plot_from_csv(args.input)
        return

    v_path = args.input

    # --- FFmpeg dependency check ---
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit(_("FFmpeg was not found!\n\n"
                   "This software relies on FFmpeg for video decoding.\n"
                   "Please make sure FFmpeg is installed and its bin directory is added to the PATH environment variable."))

    results = analyze_video(v_path, args.per_second)

    csv_fn = v_path + ".analysis.csv"
    with open(csv_fn, 'w', newline='') as f:
        csv.writer(f).writerows(
            [['Time', 'Peak', 'Avg', 'R709', 'RP3', 'R2020']] + results)

    print(_("\n\nAnalysis complete! CSV saved.\nGenerating chart..."))
    plot_from_csv(csv_fn)


if __name__ == "__main__":
    run_main()
